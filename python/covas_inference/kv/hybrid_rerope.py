from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from covas_inference import _native
from covas_inference.kv.rerope import _hash_chunk_tokens
from covas_inference.kv.sizing import _partial_state_rel_l2, probe_recurrent_decay
from covas_inference.kv.types import (
    CachedMessageEntry,
    CachePruningConfig,
    CacheStorage,
    FinalizeResult,
    KvStateData,
    PrefillResult,
    PruneResult,
    SegmentCacheEvent,
    TaskKvCache,
    load_seq_state,
    move_state_to_ram,
    move_state_to_vram,
    release_state,
    save_seq_state,
    state_ram_bytes,
    state_size_bytes,
    state_storage,
    state_vram_bytes,
)
from covas_inference.prompt.types import CompiledPrompt, PromptSegment, hash_message

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _RecurrentCheckpoint:
    anchor_hash: str
    base_pos_end: int
    state_bytes: KvStateData
    pinned: bool = False
    last_used_seq: int = 0

    @property
    def size_bytes(self) -> int:
        return state_size_bytes(self.state_bytes)

    @property
    def ram_bytes(self) -> int:
        return state_ram_bytes(self.state_bytes)

    @property
    def vram_bytes(self) -> int:
        return state_vram_bytes(self.state_bytes)

    @property
    def storage(self) -> CacheStorage:
        return state_storage(self.state_bytes)

    def move_to_ram(self) -> bool:
        return move_state_to_ram(self.state_bytes)

    def move_to_vram(self, ctx: Any = None, staging_seq_id: int = -1) -> bool:
        return move_state_to_vram(self.state_bytes, ctx, staging_seq_id)

    def release(self) -> None:
        release_state(self.state_bytes)


class HybridReRopeKvCacheManager:
    """Hybrid Attention Re-RoPE + Recurrent Split-Restore KV cache manager.

    Designed for hybrid linear/recurrent + full-attention architectures (such as
    Qwen 3.5 Gated DeltaNet + Full Attention, Mamba-Transformer hybrids, etc.)
    where `ctx.memory_can_shift()` is True for the full-attention layers.

    Strategy:
    - Full-attention layers (`STATE_SEQ_FLAG_ATTN_ONLY`): Per-chunk Re-RoPE cache
      (with `pos=0` attention-sink protection and `max_tokens_per_chunk` chunking).
      Every edited or inserted chunk anywhere in the prompt is freshly evaluated
      and spliced into the attention layers.
    - Recurrent layers (`STATE_SEQ_FLAG_PARTIAL_ONLY`): Bounded set of recurrent
      state checkpoints keyed by anchor segment hash. A model-agnostic runtime
      impulse-response probe determines `replay_window` (`W_replay`), the distance
      over which recurrent state perturbations decay:
        * Pure tail appends reuse the exact prefix checkpoint (zero approximation).
        * Edits at least `W_replay` tokens before the prompt end allow restoring a
          saved recurrent checkpoint past the edit while splicing fresh attention KV.
        * Edits within `W_replay` tokens of the end replay recurrent layers from
          before the edit so short-range recurrent heads remain exact.
    """

    def __init__(
        self,
        ctx: _native.Context,
        pruning: CachePruningConfig | None = None,
        *,
        max_tokens_per_chunk: int = 256,
        storage: CacheStorage = "ram",
        replay_window: int | None = None,
        probe_curve: dict[int, float] | None = None,
        decay_threshold: float = 0.20,
        max_recr_checkpoints_per_task: int = 8,
        wall_clock: Callable[[], float] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        if storage not in ("ram", "vram"):
            raise ValueError(f"storage must be 'ram' or 'vram', got {storage!r}")
        if max_tokens_per_chunk < 0:
            raise ValueError("max_tokens_per_chunk must be >= 0")
        if ctx.n_seq_max < 2:
            raise ValueError("HybridReRopeKvCacheManager requires n_seq_max >= 2")
        if not ctx.memory_can_shift():
            raise RuntimeError("HybridReRopeKvCacheManager requires shiftable attention memory")

        self._ctx = ctx
        self._pruning = pruning or CachePruningConfig()
        self._max_tokens_per_chunk = max_tokens_per_chunk
        self._storage: CacheStorage = storage
        self._configured_replay_window = replay_window
        self._replay_window: int | None = replay_window
        self._decay_threshold = decay_threshold
        self._max_recr_checkpoints_per_task = max(2, max_recr_checkpoints_per_task)
        self._wall_clock = wall_clock or time.time
        self._monotonic_clock = monotonic_clock or time.monotonic

        self._tasks: dict[str, TaskKvCache] = {}
        self._recr_checkpoints: dict[str, dict[str, _RecurrentCheckpoint]] = {}
        self._probe_curve: dict[int, float] = dict(probe_curve) if probe_curve else {}
        self._requests_prepared = 0
        self._total_prompt_tokens = 0
        self._total_cached_tokens = 0
        self._access_seq = 0
        self._insert_order = 0
        self._total_evicted_entries = 0
        self._total_evicted_bytes = 0
        self._prune_count = 0
        self._split_restores = 0
        self._exact_prefix_restores = 0

    @property
    def replay_window(self) -> int:
        if self._replay_window is None:
            self.probe_replay_window()
        return self._replay_window if self._replay_window is not None else 512

    @staticmethod
    def _partial_state_rel_l2(buf_a: bytes, buf_b: bytes) -> float:
        return _partial_state_rel_l2(buf_a, buf_b)

    def probe_replay_window(
        self,
        distances: tuple[int, ...] = (0, 64, 128, 256, 512, 1024),
    ) -> int:
        """Measure empirical recurrent impulse-response decay at runtime to pick `replay_window`."""
        if self._configured_replay_window is not None:
            self._replay_window = self._configured_replay_window
            return self._replay_window

        chosen, curve = probe_recurrent_decay(
            self._ctx,
            distances=distances,
            decay_threshold=self._decay_threshold,
        )
        self._probe_curve = curve
        self._replay_window = chosen
        return chosen

    def _effective_segments(self, prompt: CompiledPrompt) -> list[PromptSegment]:
        if not prompt.segments:
            return [
                PromptSegment(
                    name="prompt",
                    role="mixed",
                    text=prompt.formatted_text,
                    tokens=list(prompt.tokens),
                    content_hash=hash_message("fallback", prompt.formatted_text),
                    cacheable=True,
                )
            ]
        max_tok = self._max_tokens_per_chunk
        if max_tok <= 0:
            return list(prompt.segments)
        out: list[PromptSegment] = []
        for seg in prompt.segments:
            toks = seg.tokens
            if not seg.cacheable or not seg.content_hash or len(toks) <= max_tok:
                out.append(seg)
                continue
            for c_idx, off in enumerate(range(0, len(toks), max_tok)):
                sub = list(toks[off : off + max_tok])
                out.append(
                    PromptSegment(
                        name=f"{seg.name}#chunk{c_idx}",
                        role=seg.role,
                        text="",
                        tokens=sub,
                        content_hash=_hash_chunk_tokens(seg.role, sub),
                        cacheable=True,
                        pinned=seg.pinned,
                    )
                )
        return out

    def _resolve_task_hash(self, prompt: CompiledPrompt) -> str:
        if prompt.task_hash:
            return prompt.task_hash
        for seg in prompt.segments:
            if seg.content_hash:
                return seg.content_hash
        return hash_message("fallback", prompt.formatted_text)

    def _get_or_create_task(
        self, task_hash: str, now_wall: float, now_mono: float
    ) -> TaskKvCache:
        task = self._tasks.get(task_hash)
        if task is None:
            task = TaskKvCache(
                task_hash=task_hash,
                first_inserted_at=now_wall,
                last_used_at=now_wall,
                first_inserted_mono=now_mono,
                last_used_mono=now_mono,
            )
            self._tasks[task_hash] = task
        return task

    def _total_cache_usage(self) -> tuple[int, int]:
        total_entries = sum(len(t.entries) for t in self._tasks.values())
        attn_bytes = sum(t.size_bytes for t in self._tasks.values())
        recr_bytes = sum(
            c.size_bytes for ckpts in self._recr_checkpoints.values() for c in ckpts.values()
        )
        return total_entries, attn_bytes + recr_bytes

    def _pressure(self, total_entries: int, total_bytes: int) -> float:
        p_b = total_bytes / self._pruning.max_bytes if self._pruning.max_bytes > 0 else 0.0
        p_e = total_entries / self._pruning.max_entries if self._pruning.max_entries > 0 else 0.0
        return max(p_b, p_e)

    def _store_recr_checkpoint(
        self,
        task_hash: str,
        anchor_hash: str,
        base_pos_end: int,
        state_bytes: KvStateData,
        *,
        pinned: bool = False,
    ) -> None:
        if not anchor_hash or state_size_bytes(state_bytes) == 0:
            release_state(state_bytes)
            return
        ckpts = self._recr_checkpoints.setdefault(task_hash, {})
        old = ckpts.get(anchor_hash)
        was_pinned = old.pinned if old is not None else False
        if old is not None:
            old.release()
        ckpts[anchor_hash] = _RecurrentCheckpoint(
            anchor_hash=anchor_hash,
            base_pos_end=base_pos_end,
            state_bytes=state_bytes,
            pinned=pinned or was_pinned,
            last_used_seq=self._access_seq,
        )
        # Bound non-pinned recurrent checkpoints per task
        while len(ckpts) > self._max_recr_checkpoints_per_task:
            victims = [c for c in ckpts.values() if not c.pinned and c.anchor_hash != anchor_hash]
            if not victims:
                break
            victim = min(victims, key=lambda c: c.last_used_seq)
            removed_ckpt = ckpts.pop(victim.anchor_hash, None)
            if removed_ckpt is not None:
                removed_ckpt.release()

    def _restore_shifted_recr(
        self,
        seq_id: int,
        staging_seq: int,
        ckpt: _RecurrentCheckpoint,
        target_pos_end: int,
    ) -> None:
        """Restore `PARTIAL_ONLY` recurrent state into `seq_id` aligned to `target_pos_end - 1`
        without touching `seq_id`'s `mem_attn` cells."""
        delta = target_pos_end - ckpt.base_pos_end
        if delta == 0:
            load_seq_state(
                self._ctx,
                seq_id,
                ckpt.state_bytes,
                flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
            )
            return
        # Shift recurrent cell.pos on an otherwise empty staging_seq so mem_attn is untouched.
        self._ctx.kv_seq_rm(staging_seq, -1, -1)
        load_seq_state(
            self._ctx,
            staging_seq,
            ckpt.state_bytes,
            flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
        )
        self._ctx.kv_seq_add(staging_seq, -1, -1, delta)
        shifted_bytes = save_seq_state(
            self._ctx,
            staging_seq,
            flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
            storage=self._storage,
        )
        self._ctx.kv_seq_rm(staging_seq, -1, -1)
        try:
            load_seq_state(
                self._ctx,
                seq_id,
                shifted_bytes,
                flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
            )
        finally:
            release_state(shifted_bytes)

    def _decode_chunked(
        self,
        tokens: list[int],
        start_pos: int,
        seq_id: int,
        output_last_logits: bool,
        cancel_event: threading.Event | None,
        *,
        task_tag: str = "",
        pp_done_before: int = 0,
        pp_total: int = 0,
    ) -> tuple[int, float]:
        if not tokens:
            return 0, 0.0
        step = max(1, int(self._ctx.n_batch))
        n = len(tokens)
        off = 0
        decode_ms = 0.0
        while off < n:
            if cancel_event is not None and cancel_event.is_set():
                return 2, decode_ms
            end = min(n, off + step)
            sub = tokens[off:end]
            t0 = time.perf_counter()
            rc = self._ctx.decode_tokens(
                sub,
                start_pos + off,
                seq_id=seq_id,
                output_last_logits=output_last_logits and (end == n),
            )
            sub_ms = (time.perf_counter() - t0) * 1000.0
            decode_ms += sub_ms
            if rc == 2:
                return 2, decode_ms
            if rc == 1:
                raise RuntimeError("KV cache full during hybrid prompt prefill")
            off = end
            done_now = pp_done_before + off
            if (
                pp_total > step
                and done_now < pp_total
                and logger.isEnabledFor(logging.INFO)
            ):
                pct = (done_now / pp_total * 100.0) if pp_total > 0 else 100.0
                rem = max(0, pp_total - done_now)
                tps = (len(sub) / (sub_ms / 1000.0)) if sub_ms > 0 else 0.0
                logger.info(
                    "[pp task=%s] %d/%d tok (%.1f%%) remaining=%d tok | %.1f tok/s (%.1fms)",
                    task_tag,
                    done_now,
                    pp_total,
                    pct,
                    rem,
                    tps,
                    sub_ms,
                    extra={
                        "covas_event": {
                            "type": "pp_progress",
                            "task_hash": task_tag,
                            "done_tokens": done_now,
                            "total_tokens": pp_total,
                            "remaining_tokens": rem,
                            "pct": round(pct, 1),
                            "tps": round(tps, 1),
                            "batch_ms": round(sub_ms, 2),
                        }
                    },
                )
        return 0, decode_ms

    def prefill(
        self,
        prompt: CompiledPrompt,
        seq_id: int = 0,
        use_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> PrefillResult:
        t_start = time.perf_counter()
        tokens = prompt.tokens
        if not tokens:
            raise ValueError("Prompt must tokenize to at least 1 token")
        n_total = len(tokens)
        if n_total > self._ctx.n_ctx_seq:
            raise ValueError(
                f"Prompt length ({n_total} tokens) exceeds context n_ctx_seq "
                f"({self._ctx.n_ctx_seq})"
            )

        # Ensure runtime replay window has been probed once
        w_replay = self.replay_window

        task_hash = self._resolve_task_hash(prompt)
        task_tag = task_hash[:12] if task_hash else "-"
        segments = self._effective_segments(prompt)
        staging_seq = 1 if seq_id == 0 else 0

        self._ctx.kv_clear(False)

        if not use_cache:
            rc, dec_ms = self._decode_chunked(
                tokens, 0, seq_id, True, cancel_event, task_tag=task_tag, pp_total=n_total
            )
            return PrefillResult(
                seq_id=seq_id,
                prompt_tokens=n_total,
                cached_tokens=0,
                decoded_tokens=0 if rc == 2 else n_total,
                task_hash=task_hash,
                mode="hybrid_rerope",
                cache_enabled=False,
                aborted=rc == 2,
                prefill_decode_ms=dec_ms,
                prefill_total_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        now_wall = self._wall_clock()
        now_mono = self._monotonic_clock()
        self._access_seq += 1
        task_cache = self._get_or_create_task(task_hash, now_wall, now_mono)
        task_cache.request_count += 1
        task_cache.last_used_at = now_wall
        task_cache.last_used_mono = now_mono
        task_ckpts = self._recr_checkpoints.get(task_hash, {})

        # 1. Compute segment positions & attention KV hit status
        seg_infos: list[tuple[int, PromptSegment, int, int, CachedMessageEntry | None]] = []
        pos = 0
        for idx, seg in enumerate(segments):
            sl = len(seg.tokens)
            if sl == 0:
                continue
            ent = (
                task_cache.entries.get(seg.content_hash)
                if (seg.cacheable and seg.content_hash)
                else None
            )
            if ent is not None and (ent.tokens != seg.tokens or (ent.base_pos == 0) != (pos == 0)):
                ent = None
            seg_infos.append((idx, seg, pos, pos + sl, ent))
            pos += sl

        # 2. Pick the best recurrent checkpoint `best_ckpt` at segment index `best_ckpt_idx`
        #    Rule:
        #      - Exact prefix: no miss before `end_pos` (always safe, 0 approximation).
        #      - Split-restore: miss(es) before `end_pos` are allowed iff every miss before
        #        `end_pos` ends at least `w_replay` tokens before `n_total` (so short-range
        #        recurrent heads have decayed it, while full-attention layers get the fresh KV).
        best_ckpt: _RecurrentCheckpoint | None = None
        best_ckpt_info_idx: int = -1
        best_ckpt_end_pos: int = 0
        best_ckpt_is_exact: bool = True

        last_miss_end = -1
        for i, (_idx, seg, _s_pos, e_pos, ent) in enumerate(seg_infos):
            if ent is None:
                last_miss_end = e_pos
                continue
            if e_pos >= n_total:
                # Must leave >= 1 token at the end to compute output logits
                continue
            ckpt = task_ckpts.get(seg.content_hash)
            if ckpt is None:
                continue
            if last_miss_end < 0:
                # Exact prefix checkpoint!
                best_ckpt = ckpt
                best_ckpt_info_idx = i
                best_ckpt_end_pos = e_pos
                best_ckpt_is_exact = True
            elif (n_total - last_miss_end) >= w_replay:
                # Safe split-restore checkpoint past an old edit!
                best_ckpt = ckpt
                best_ckpt_info_idx = i
                best_ckpt_end_pos = e_pos
                best_ckpt_is_exact = False

        # Find pinned root checkpoint (seg 0) so mid-prompt misses can start from seg 0 fast
        root_ckpt: _RecurrentCheckpoint | None = None
        if seg_infos and seg_infos[0][4] is not None:
            r_seg = seg_infos[0][1]
            root_ckpt = task_ckpts.get(r_seg.content_hash)

        # Determine which segments will be cached vs decoded:
        # - Up to `best_ckpt_info_idx`: every segment with `ent is not None` is a HIT (mem_attn
        #   restored + M-RoPE shifted), and every segment with `ent is None` is decoded (fresh
        #   mem_attn KV spliced in).
        # - After `best_ckpt_info_idx`: must be decoded sequentially so mem_recr + mem_attn
        #   stay synchronized through the end of the prompt.
        plan_cached_tok = 0
        plan_decode_tok = 0
        plan_hits = 0
        plan_misses = 0
        seg_payloads: list[dict[str, Any]] = []
        for i, (orig_idx, seg, s_pos, e_pos, ent) in enumerate(seg_infos):
            sl = e_pos - s_pos
            will_hit = best_ckpt is not None and i <= best_ckpt_info_idx and ent is not None
            if will_hit:
                plan_hits += 1
                plan_cached_tok += sl
                delta = s_pos - ent.base_pos
                seg_payloads.append(
                    {
                        "index": orig_idx,
                        "id": f"{task_hash}:{seg.content_hash}",
                        "msg_hash": seg.content_hash,
                        "name": seg.name,
                        "role": seg.role,
                        "n_tokens": sl,
                        "start_pos": s_pos,
                        "end_pos": e_pos,
                        "status": "hit",
                        "base_pos": ent.base_pos,
                        "shift": delta,
                        "reuse_count": ent.reuse_count + 1,
                        "pinned": bool(ent.pinned),
                    }
                )
            else:
                plan_decode_tok += sl
                st = "miss" if (seg.cacheable and seg.content_hash) else "uncacheable"
                if st == "miss":
                    plan_misses += 1
                seg_payloads.append(
                    {
                        "index": orig_idx,
                        "id": f"{task_hash}:{seg.content_hash}" if st == "miss" else "",
                        "msg_hash": seg.content_hash if st == "miss" else "",
                        "name": seg.name,
                        "role": seg.role,
                        "n_tokens": sl,
                        "start_pos": s_pos,
                        "end_pos": e_pos,
                        "status": st,
                        "base_pos": s_pos if st == "miss" else None,
                        "shift": 0,
                        "reuse_count": 0,
                        "pinned": bool(seg.pinned),
                    }
                )

        if logger.isEnabledFor(logging.INFO):
            hit_pct = (plan_cached_tok / n_total * 100.0) if n_total else 0.0
            strat = (
                "exact_prefix"
                if (best_ckpt is not None and best_ckpt_is_exact)
                else ("split_restore" if best_ckpt is not None else "cold")
            )
            logger.info(
                "[kv task=%s] hybrid(%s) plan prompt=%d tok cached=%d (%.1f%%) "
                "remaining_pp=%d tok | hits=%d misses=%d w_replay=%d",
                task_tag,
                strat,
                n_total,
                plan_cached_tok,
                hit_pct,
                plan_decode_tok,
                plan_hits,
                plan_misses,
                w_replay,
                extra={
                    "covas_event": {
                        "type": "kv_plan",
                        "mode": "hybrid_rerope",
                        "strategy": strat,
                        "task_hash": task_hash,
                        "task_tag": task_tag,
                        "prompt_tokens": n_total,
                        "cached_tokens": plan_cached_tok,
                        "remaining_pp": plan_decode_tok,
                        "hit_pct": round(hit_pct, 2),
                        "hits": plan_hits,
                        "misses": plan_misses,
                        "replay_window": w_replay,
                        "segments": seg_payloads,
                    }
                },
            )

        # 3. Execute prefill!
        cache_restore_ms = 0.0
        cache_rerope_ms = 0.0
        prefill_decode_ms = 0.0
        cached_tokens = 0
        decoded_tokens = 0
        cache_hits = 0
        cache_misses = 0
        segment_events: list[SegmentCacheEvent] = []
        new_segments: list[tuple[PromptSegment, int, int]] = []
        seen_new: set[str] = set()
        pre_serialized_kv: dict[str, bytes] = {}
        new_recr_anchors: list[tuple[str, int, bytes, bool]] = []

        last_cacheable = next(
            (item for item in reversed(seg_infos) if item[1].cacheable and item[1].content_hash),
            None,
        )
        lc_hash = last_cacheable[1].content_hash if last_cacheable is not None else ""
        lc_end = last_cacheable[3] if last_cacheable is not None else n_total

        def _decode_to_end_and_capture(start_p: int) -> tuple[int, float]:
            """Decode [start_p .. n_total), splitting at `lc_end` to capture the recurrent
            checkpoint right at the last cacheable segment boundary before generation_prompt."""
            if start_p >= n_total:
                return 0, 0.0
            nonlocal decoded_tokens
            total_dec_ms = 0.0
            if lc_hash and start_p < lc_end < n_total:
                rc1, d1 = self._decode_chunked(
                    tokens[start_p:lc_end],
                    start_p,
                    seq_id,
                    False,
                    cancel_event,
                    task_tag=task_tag,
                    pp_done_before=decoded_tokens,
                    pp_total=plan_decode_tok,
                )
                total_dec_ms += d1
                if rc1 == 2:
                    return 2, total_dec_ms
                decoded_tokens += lc_end - start_p
                c_bytes = save_seq_state(
                    self._ctx,
                    seq_id,
                    flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
                    storage=self._storage,
                )
                new_recr_anchors.append((lc_hash, lc_end, c_bytes, False))
                rc2, d2 = self._decode_chunked(
                    tokens[lc_end:n_total],
                    lc_end,
                    seq_id,
                    True,
                    cancel_event,
                    task_tag=task_tag,
                    pp_done_before=decoded_tokens,
                    pp_total=plan_decode_tok,
                )
                total_dec_ms += d2
                if rc2 == 2:
                    return 2, total_dec_ms
                decoded_tokens += n_total - lc_end
                return 0, total_dec_ms
            rc, d_ms = self._decode_chunked(
                tokens[start_p:n_total],
                start_p,
                seq_id,
                True,
                cancel_event,
                task_tag=task_tag,
                pp_done_before=decoded_tokens,
                pp_total=plan_decode_tok,
            )
            total_dec_ms += d_ms
            if rc == 2:
                return 2, total_dec_ms
            decoded_tokens += n_total - start_p
            if lc_hash and lc_end == n_total:
                c_bytes = save_seq_state(
                    self._ctx,
                    seq_id,
                    flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
                    storage=self._storage,
                )
                new_recr_anchors.append((lc_hash, lc_end, c_bytes, False))
            return 0, total_dec_ms

        if best_ckpt is not None:
            if best_ckpt_is_exact:
                self._exact_prefix_restores += 1
            else:
                self._split_restores += 1
            best_ckpt.last_used_seq = self._access_seq

            # Phase A: Build exact mem_attn for [0 .. best_ckpt_end_pos)
            # First decode any missed segments before best_ckpt_end_pos (using root_ckpt if
            # seg[0] is a hit so missed seg[1] sees exact seg[0] hidden states!).
            pre_misses = [
                (i, orig_idx, seg, s_pos, e_pos)
                for i, (orig_idx, seg, s_pos, e_pos, ent) in enumerate(
                    seg_infos[: best_ckpt_info_idx + 1]
                )
                if ent is None
            ]
            if pre_misses:
                # Restore seg[0] (mem_attn + mem_recr) if available so misses after seg[0]
                # compute accurate hidden states.
                if root_ckpt is not None and seg_infos[0][4] is not None:
                    t_r = time.perf_counter()
                    load_seq_state(
                        self._ctx,
                        seq_id,
                        seg_infos[0][4].kv_bytes,
                        flags=_native.STATE_SEQ_FLAG_ATTN_ONLY,
                    )
                    load_seq_state(
                        self._ctx,
                        seq_id,
                        root_ckpt.state_bytes,
                        flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
                    )
                    cache_restore_ms += (time.perf_counter() - t_r) * 1000.0
                # Decode each contiguous run of pre_misses and snapshot their ATTN_ONLY KV
                m_idx = 0
                while m_idx < len(pre_misses):
                    run_start = pre_misses[m_idx][3]
                    run_end = pre_misses[m_idx][4]
                    run_segs = [pre_misses[m_idx]]
                    while m_idx + 1 < len(pre_misses) and pre_misses[m_idx + 1][3] == run_end:
                        m_idx += 1
                        run_end = pre_misses[m_idx][4]
                        run_segs.append(pre_misses[m_idx])
                    rc, d_ms = self._decode_chunked(
                        tokens[run_start:run_end],
                        run_start,
                        seq_id,
                        False,
                        cancel_event,
                        task_tag=task_tag,
                        pp_done_before=decoded_tokens,
                        pp_total=plan_decode_tok,
                    )
                    prefill_decode_ms += d_ms
                    if rc == 2:
                        return PrefillResult(
                            seq_id=seq_id,
                            prompt_tokens=n_total,
                            cached_tokens=cached_tokens,
                            decoded_tokens=decoded_tokens,
                            task_hash=task_hash,
                            mode="hybrid_rerope",
                            aborted=True,
                        )
                    decoded_tokens += run_end - run_start
                    for _, _, p_seg, ps, pe in run_segs:
                        if (
                            p_seg.cacheable
                            and p_seg.content_hash
                            and p_seg.content_hash not in seen_new
                        ):
                            seen_new.add(p_seg.content_hash)
                            new_segments.append((p_seg, ps, pe))
                            self._ctx.kv_seq_rm(staging_seq, -1, -1)
                            self._ctx.kv_seq_cp(seq_id, staging_seq, ps, pe)
                            pre_serialized_kv[p_seg.content_hash] = save_seq_state(
                                self._ctx,
                                staging_seq,
                                flags=_native.STATE_SEQ_FLAG_ATTN_ONLY,
                                storage=self._storage,
                            )
                            self._ctx.kv_seq_rm(staging_seq, -1, -1)
                    m_idx += 1

            # Restore all HIT segments in [0 .. best_ckpt_info_idx] into seq_id's mem_attn
            # (skip seg[0] if already restored above)
            already_restored_seg0 = bool(pre_misses and root_ckpt is not None)
            needs_shift_flush = False
            for i, (orig_idx, seg, s_pos, e_pos, ent) in enumerate(
                seg_infos[: best_ckpt_info_idx + 1]
            ):
                sl = e_pos - s_pos
                if ent is not None:
                    delta = s_pos - ent.base_pos
                    t_r = time.perf_counter()
                    if not (i == 0 and already_restored_seg0):
                        self._ctx.kv_seq_rm(staging_seq, -1, -1)
                        load_seq_state(
                            self._ctx,
                            staging_seq,
                            ent.kv_bytes,
                            flags=_native.STATE_SEQ_FLAG_ATTN_ONLY,
                        )
                        if delta != 0:
                            self._ctx.kv_seq_add(staging_seq, -1, -1, delta)
                            needs_shift_flush = True
                        self._ctx.kv_seq_cp(staging_seq, seq_id, -1, -1)
                        self._ctx.kv_seq_rm(staging_seq, -1, -1)
                    seg_r_ms = (time.perf_counter() - t_r) * 1000.0
                    cache_restore_ms += seg_r_ms
                    ent.reuse_count += 1
                    ent.last_used_at = now_wall
                    ent.last_used_mono = now_mono
                    ent.last_used_seq = self._access_seq
                    ent.last_used_task_req = task_cache.request_count
                    cached_tokens += sl
                    cache_hits += 1
                    segment_events.append(
                        SegmentCacheEvent(
                            index=orig_idx,
                            name=seg.name,
                            role=seg.role,
                            msg_hash=seg.content_hash,
                            start_pos=s_pos,
                            end_pos=e_pos,
                            n_tokens=sl,
                            status="hit",
                            rerope_shift=delta,
                            cached_base_pos=ent.base_pos,
                            reuse_count=ent.reuse_count,
                            kv_bytes=ent.size_bytes,
                            restore_ms=seg_r_ms,
                            first_inserted_at=ent.first_inserted_at,
                            last_used_at=ent.last_used_at,
                        )
                    )
                else:
                    is_c = bool(seg.cacheable and seg.content_hash)
                    if is_c:
                        cache_misses += 1
                    segment_events.append(
                        SegmentCacheEvent(
                            index=orig_idx,
                            name=seg.name,
                            role=seg.role,
                            msg_hash=seg.content_hash,
                            start_pos=s_pos,
                            end_pos=e_pos,
                            n_tokens=sl,
                            status="miss" if is_c else "uncacheable",
                            cached_base_pos=s_pos if is_c else None,
                        )
                    )

            # Flush M-RoPE K-shifts on mem_attn before restoring mem_recr
            if needs_shift_flush:
                t_sh = time.perf_counter()
                self._ctx.kv_update(False)
                cache_rerope_ms += (time.perf_counter() - t_sh) * 1000.0

            # Phase B: Restore `PARTIAL_ONLY` recurrent state at `best_ckpt_end_pos`!
            t_rc = time.perf_counter()
            self._restore_shifted_recr(seq_id, staging_seq, best_ckpt, best_ckpt_end_pos)
            cache_restore_ms += (time.perf_counter() - t_rc) * 1000.0

            # Phase C: Decode remaining tail [best_ckpt_end_pos .. n_total)
            tail_segs = seg_infos[best_ckpt_info_idx + 1 :]
            rc, d_ms = _decode_to_end_and_capture(best_ckpt_end_pos)
            prefill_decode_ms += d_ms
            if rc == 2:
                return PrefillResult(
                    seq_id=seq_id,
                    prompt_tokens=n_total,
                    cached_tokens=cached_tokens,
                    decoded_tokens=decoded_tokens,
                    task_hash=task_hash,
                    mode="hybrid_rerope",
                    aborted=True,
                )
            for orig_idx, seg, s_pos, e_pos, _ in tail_segs:
                sl = e_pos - s_pos
                is_c = bool(seg.cacheable and seg.content_hash)
                if is_c:
                    cache_misses += 1
                    if seg.content_hash not in seen_new:
                        seen_new.add(seg.content_hash)
                        new_segments.append((seg, s_pos, e_pos))
                segment_events.append(
                    SegmentCacheEvent(
                        index=orig_idx,
                        name=seg.name,
                        role=seg.role,
                        msg_hash=seg.content_hash,
                        start_pos=s_pos,
                        end_pos=e_pos,
                        n_tokens=sl,
                        status="miss" if is_c else "uncacheable",
                        cached_base_pos=s_pos if is_c else None,
                    )
                )
        else:
            # Cold start (no usable recurrent checkpoint): decode in two steps so we capture
            # the pinned seg[0] recurrent checkpoint cleanly, then decode the rest!
            first_end = seg_infos[0][3] if (seg_infos and seg_infos[0][3] < n_total) else 0
            if first_end > 0:
                rc, d_ms = self._decode_chunked(
                    tokens[:first_end],
                    0,
                    seq_id,
                    False,
                    cancel_event,
                    task_tag=task_tag,
                    pp_done_before=0,
                    pp_total=n_total,
                )
                prefill_decode_ms += d_ms
                if rc == 2:
                    return PrefillResult(
                        seq_id=seq_id,
                        prompt_tokens=n_total,
                        cached_tokens=0,
                        decoded_tokens=0,
                        task_hash=task_hash,
                        mode="hybrid_rerope",
                        aborted=True,
                    )
                decoded_tokens += first_end
                r_seg = seg_infos[0][1]
                if r_seg.cacheable and r_seg.content_hash:
                    r_bytes = save_seq_state(
                        self._ctx,
                        seq_id,
                        flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
                        storage=self._storage,
                    )
                    new_recr_anchors.append((r_seg.content_hash, first_end, r_bytes, True))
                rc, d_ms = _decode_to_end_and_capture(first_end)
                prefill_decode_ms += d_ms
                if rc == 2:
                    return PrefillResult(
                        seq_id=seq_id,
                        prompt_tokens=n_total,
                        cached_tokens=0,
                        decoded_tokens=decoded_tokens,
                        task_hash=task_hash,
                        mode="hybrid_rerope",
                        aborted=True,
                    )
            else:
                rc, d_ms = _decode_to_end_and_capture(0)
                prefill_decode_ms += d_ms
                if rc == 2:
                    return PrefillResult(
                        seq_id=seq_id,
                        prompt_tokens=n_total,
                        cached_tokens=0,
                        decoded_tokens=0,
                        task_hash=task_hash,
                        mode="hybrid_rerope",
                        aborted=True,
                    )

            for orig_idx, seg, s_pos, e_pos, _ in seg_infos:
                sl = e_pos - s_pos
                is_c = bool(seg.cacheable and seg.content_hash)
                if is_c:
                    cache_misses += 1
                    if seg.content_hash not in seen_new:
                        seen_new.add(seg.content_hash)
                        new_segments.append((seg, s_pos, e_pos))
                segment_events.append(
                    SegmentCacheEvent(
                        index=orig_idx,
                        name=seg.name,
                        role=seg.role,
                        msg_hash=seg.content_hash,
                        start_pos=s_pos,
                        end_pos=e_pos,
                        n_tokens=sl,
                        status="miss" if is_c else "uncacheable",
                        cached_base_pos=s_pos if is_c else None,
                    )
                )

        # Save any newly captured recurrent checkpoints
        for a_hash, a_end, a_bytes, a_pin in new_recr_anchors:
            self._store_recr_checkpoint(task_hash, a_hash, a_end, a_bytes, pinned=a_pin)

        prefill_total_ms = (time.perf_counter() - t_start) * 1000.0
        if logger.isEnabledFor(logging.INFO):
            hit_pct = (cached_tokens / n_total * 100.0) if n_total else 0.0
            eff_tps = (n_total / (prefill_total_ms / 1000.0)) if prefill_total_ms > 0 else 0.0
            logger.info(
                "[pp task=%s] done cached=%d decoded=%d (hit=%.1f%%) | "
                "restore=%.1fms rope=%.1fms dec=%.1fms total=%.1fms (eff=%.0f tok/s)",
                task_tag,
                cached_tokens,
                decoded_tokens,
                hit_pct,
                cache_restore_ms,
                cache_rerope_ms,
                prefill_decode_ms,
                prefill_total_ms,
                eff_tps,
                extra={
                    "covas_event": {
                        "type": "pp_done",
                        "task_hash": task_hash,
                        "task_tag": task_tag,
                        "cached_tokens": cached_tokens,
                        "decoded_tokens": decoded_tokens,
                        "hit_pct": round(hit_pct, 2),
                        "restore_ms": round(cache_restore_ms, 2),
                        "rope_ms": round(cache_rerope_ms, 2),
                        "decode_ms": round(prefill_decode_ms, 2),
                        "total_ms": round(prefill_total_ms, 2),
                        "effective_tps": round(eff_tps, 1),
                    }
                },
            )

        self._requests_prepared += 1
        self._total_prompt_tokens += n_total
        self._total_cached_tokens += cached_tokens
        task_cache.total_prompt_tokens += n_total
        task_cache.total_cached_tokens += cached_tokens

        return PrefillResult(
            seq_id=seq_id,
            prompt_tokens=n_total,
            cached_tokens=cached_tokens,
            decoded_tokens=decoded_tokens,
            task_hash=task_hash,
            mode="hybrid_rerope",
            cache_enabled=True,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            new_segments=new_segments,
            pre_serialized_kv=pre_serialized_kv,
            segments=segment_events,
            cache_restore_ms=cache_restore_ms,
            cache_rerope_ms=cache_rerope_ms,
            prefill_decode_ms=prefill_decode_ms,
            prefill_total_ms=prefill_total_ms,
        )

    def commit_tokens(self, seq_id: int, new_tokens: list[int]) -> None:
        return None

    def finalize_request(self, result: PrefillResult) -> FinalizeResult:
        if result.aborted or not result.task_hash or not result.cache_enabled:
            self._ctx.kv_clear(False)
            return FinalizeResult()
        task_cache = self._tasks.get(result.task_hash)
        if task_cache is None:
            self._ctx.kv_clear(False)
            return FinalizeResult()

        t_store_start = time.perf_counter()
        now_wall = self._wall_clock()
        now_mono = self._monotonic_clock()
        scratch_seq = 1 if result.seq_id == 0 else 0
        serialize_ms = 0.0
        stored_sizes: dict[str, int] = {}
        stored_timestamps: dict[str, tuple[float, float]] = {}
        stored_items: list[dict[str, Any]] = []
        stored_bytes = 0

        for seg, start_pos, end_pos in result.new_segments:
            if not seg.content_hash or seg.content_hash in task_cache.entries:
                continue
            cached_pre = result.pre_serialized_kv.get(seg.content_hash)
            if cached_pre is not None:
                kv_bytes = cached_pre
            else:
                self._ctx.kv_seq_rm(scratch_seq, -1, -1)
                self._ctx.kv_seq_cp(result.seq_id, scratch_seq, start_pos, end_pos)
                t_ser = time.perf_counter()
                kv_bytes = save_seq_state(
                    self._ctx,
                    scratch_seq,
                    flags=_native.STATE_SEQ_FLAG_ATTN_ONLY,
                    storage=self._storage,
                )
                serialize_ms += (time.perf_counter() - t_ser) * 1000.0
                self._ctx.kv_seq_rm(scratch_seq, -1, -1)

            kv_size = state_size_bytes(kv_bytes)
            is_pinned = bool(
                self._pruning.pin_task_root
                and (seg.pinned or seg.content_hash == result.task_hash)
            )
            self._insert_order += 1
            ins_order = self._insert_order
            task_cache.entries[seg.content_hash] = CachedMessageEntry(
                msg_hash=seg.content_hash,
                role=seg.role,
                tokens=list(seg.tokens),
                kv_bytes=kv_bytes,
                base_pos=start_pos,
                reuse_count=0,
                first_inserted_at=now_wall,
                last_used_at=now_wall,
                first_inserted_mono=now_mono,
                last_used_mono=now_mono,
                first_inserted_seq=self._access_seq,
                last_used_seq=self._access_seq,
                last_used_task_req=task_cache.request_count,
                pinned=is_pinned,
                name=seg.name,
                insert_order=ins_order,
            )
            stored_sizes[seg.content_hash] = kv_size
            stored_timestamps[seg.content_hash] = (now_wall, now_wall)
            stored_items.append(
                {
                    "id": f"{result.task_hash}:{seg.content_hash}",
                    "task_hash": result.task_hash,
                    "task_tag": result.task_hash[:12],
                    "msg_hash": seg.content_hash,
                    "name": seg.name,
                    "role": seg.role,
                    "n_tokens": len(seg.tokens),
                    "size_bytes": kv_size,
                    "reuse_count": 0,
                    "pinned": is_pinned,
                    "insert_order": ins_order,
                }
            )
            stored_bytes += kv_size

        self._ctx.kv_clear(False)

        # Prune attention entries if over budget
        prune_res = self._maybe_prune(result.task_hash)
        store_ms = (time.perf_counter() - t_store_start) * 1000.0
        total_entries, total_bytes = self._total_cache_usage()
        pressure = self._pressure(total_entries, total_bytes)

        fin_res = FinalizeResult(
            stored_entries=len(stored_sizes),
            stored_bytes=stored_bytes,
            stored_sizes=stored_sizes,
            stored_timestamps=stored_timestamps,
            task_entry_count=len(task_cache.entries),
            task_total_bytes=task_cache.size_bytes,
            evicted_entries=prune_res.evicted_entries,
            evicted_bytes=prune_res.evicted_bytes,
            cache_total_entries=total_entries,
            cache_total_bytes=total_bytes,
            cache_pressure=round(pressure, 4),
            cache_prune_ms=prune_res.prune_ms,
            cache_serialize_ms=serialize_ms,
            cache_store_ms=store_ms,
        )
        if logger.isEnabledFor(logging.INFO) and (
            fin_res.stored_entries > 0 or fin_res.evicted_entries > 0
        ):
            mib = 1024.0 * 1024.0
            logger.info(
                "[cache task=%s] hybrid admit stored=%d (+%.2fMiB) evicted=%d (-%.2fMiB) | "
                "total=%d entries %.2fMiB (pressure=%.3f) store=%.1fms",
                result.task_hash[:12],
                fin_res.stored_entries,
                fin_res.stored_bytes / mib,
                fin_res.evicted_entries,
                fin_res.evicted_bytes / mib,
                total_entries,
                total_bytes / mib,
                pressure,
                store_ms,
                extra={
                    "covas_event": {
                        "type": "cache_admit",
                        "mode": "hybrid_rerope",
                        "task_hash": result.task_hash,
                        "task_tag": result.task_hash[:12],
                        "stored_entries": fin_res.stored_entries,
                        "stored_bytes": fin_res.stored_bytes,
                        "evicted_entries": fin_res.evicted_entries,
                        "evicted_bytes": fin_res.evicted_bytes,
                        "evicted_ids": prune_res.evicted_ids,
                        "stored_items": stored_items,
                        "total_entries": total_entries,
                        "total_bytes": total_bytes,
                        "max_bytes": self._pruning.max_bytes,
                        "pressure": round(pressure, 4),
                        "store_ms": round(store_ms, 2),
                        "prune_ms": round(prune_res.prune_ms, 2),
                    }
                },
            )
        return fin_res

    def _maybe_prune(self, active_task: str | None = None) -> PruneResult:
        t0 = time.perf_counter()
        cfg = self._pruning
        total_entries, total_bytes = self._total_cache_usage()
        p_before = self._pressure(total_entries, total_bytes)
        over_b = cfg.max_bytes > 0 and total_bytes > cfg.max_bytes
        over_e = cfg.max_entries > 0 and total_entries > cfg.max_entries
        if not (over_b or over_e):
            return PruneResult(
                remaining_entries=total_entries,
                remaining_bytes=total_bytes,
                pressure_before=round(p_before, 4),
                pressure_after=round(p_before, 4),
            )
        soft_b = int(cfg.max_bytes * cfg.target_ratio) if cfg.max_bytes > 0 else None
        soft_e = int(cfg.max_entries * cfg.target_ratio) if cfg.max_entries > 0 else None
        candidates: list[tuple[int, int, str, str]] = []
        for th, t in self._tasks.items():
            for mh, e in t.entries.items():
                if e.pinned:
                    continue
                t_idle = max(0, t.request_count - e.last_used_task_req)
                # Prefer evicting stale (t_idle >= 1) then least-recently-used
                candidates.append((0 if t_idle >= 1 else 1, e.last_used_seq, th, mh))
        candidates.sort()
        ev_entries = 0
        ev_bytes = 0
        ev_hashes: list[str] = []
        ev_ids: list[str] = []
        for _, _, th, mh in candidates:
            if (soft_b is None or total_bytes <= soft_b) and (
                soft_e is None or total_entries <= soft_e
            ):
                break
            t = self._tasks.get(th)
            if t is None:
                continue
            rem = t.entries.pop(mh, None)
            if rem is None:
                continue
            rem_bytes = rem.size_bytes
            rem.release()
            t.evicted_entries += 1
            t.evicted_bytes += rem_bytes
            self._total_evicted_entries += 1
            self._total_evicted_bytes += rem_bytes
            total_entries -= 1
            total_bytes -= rem_bytes
            ev_entries += 1
            ev_bytes += rem_bytes
            ev_hashes.append(mh)
            ev_ids.append(f"{th}:{mh}")
        if ev_entries > 0:
            self._prune_count += 1
        p_after = self._pressure(total_entries, total_bytes)
        return PruneResult(
            evicted_entries=ev_entries,
            evicted_bytes=ev_bytes,
            evicted_hashes=ev_hashes,
            evicted_ids=ev_ids,
            remaining_entries=total_entries,
            remaining_bytes=total_bytes,
            pressure_before=round(p_before, 4),
            pressure_after=round(p_after, 4),
            prune_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str | None = None,
        *,
        include_pinned: bool = False,
    ) -> PruneResult:
        return self._maybe_prune(task_hash)

    def clear(self, seq_id: int | None = None, task_hash: str | None = None) -> None:
        if task_hash is not None:
            rem_task = self._tasks.pop(task_hash, None)
            if rem_task is not None:
                for entry in rem_task.entries.values():
                    entry.release()
            rem_ckpts = self._recr_checkpoints.pop(task_hash, None)
            if rem_ckpts is not None:
                for ckpt in rem_ckpts.values():
                    ckpt.release()
            return
        if seq_id is not None:
            self._ctx.kv_seq_rm(seq_id, -1, -1)
            return
        self._ctx.kv_clear(False)
        for task in self._tasks.values():
            for entry in task.entries.values():
                entry.release()
        for ckpts in self._recr_checkpoints.values():
            for ckpt in ckpts.values():
                ckpt.release()
        self._tasks.clear()
        self._recr_checkpoints.clear()

    def stats(self) -> dict[str, Any]:
        total_entries, total_bytes = self._total_cache_usage()
        recr_count = sum(len(c) for c in self._recr_checkpoints.values())
        recr_bytes = sum(
            c.size_bytes for ckpts in self._recr_checkpoints.values() for c in ckpts.values()
        )
        pressure = self._pressure(total_entries, total_bytes)
        hit_ratio = (
            self._total_cached_tokens / self._total_prompt_tokens
            if self._total_prompt_tokens > 0
            else 0.0
        )
        blocks_raw: list[tuple[int, float, dict[str, Any]]] = []
        for thash, task in self._tasks.items():
            t_tag = thash[:12]
            for entry in task.entries.values():
                blocks_raw.append(
                    (
                        entry.insert_order,
                        entry.first_inserted_mono,
                        {
                            "id": f"{thash}:{entry.msg_hash}",
                            "task_hash": thash,
                            "task_tag": t_tag,
                            "msg_hash": entry.msg_hash,
                            "name": entry.name or entry.role,
                            "role": entry.role,
                            "n_tokens": entry.n_tokens,
                            "size_bytes": entry.size_bytes,
                            "storage": entry.storage,
                            "reuse_count": entry.reuse_count,
                            "pinned": entry.pinned,
                            "insert_order": entry.insert_order,
                        },
                    )
                )
        blocks_raw.sort(key=lambda it: (it[0], it[1]))
        total_ram_bytes = sum(
            e.ram_bytes for t in self._tasks.values() for e in t.entries.values()
        ) + sum(
            c.ram_bytes for ckpts in self._recr_checkpoints.values() for c in ckpts.values()
        )
        total_vram_bytes = sum(
            e.vram_bytes for t in self._tasks.values() for e in t.entries.values()
        ) + sum(
            c.vram_bytes for ckpts in self._recr_checkpoints.values() for c in ckpts.values()
        )
        return {
            "mode": "hybrid_rerope",
            "storage": self._storage,
            "ram_bytes": total_ram_bytes,
            "vram_bytes": total_vram_bytes,
            "n_ctx": self._ctx.n_ctx,
            "n_ctx_seq": self._ctx.n_ctx_seq,
            "n_seq_max": self._ctx.n_seq_max,
            "kv_unified": self._ctx.kv_unified,
            "memory_can_shift": self._ctx.memory_can_shift(),
            "max_tokens_per_chunk": self._max_tokens_per_chunk,
            "replay_window": self._replay_window,
            "probe_curve": dict(self._probe_curve),
            "split_restores": self._split_restores,
            "exact_prefix_restores": self._exact_prefix_restores,
            "recurrent_checkpoints": recr_count,
            "recurrent_checkpoint_bytes": recr_bytes,
            "task_count": len(self._tasks),
            "total_entries": total_entries,
            "total_bytes": total_bytes,
            "max_bytes": self._pruning.max_bytes,
            "max_entries": self._pruning.max_entries,
            "target_ratio": self._pruning.target_ratio,
            "cache_pressure": round(pressure, 4),
            "total_evicted_entries": self._total_evicted_entries,
            "total_evicted_bytes": self._total_evicted_bytes,
            "prune_count": self._prune_count,
            "requests_prepared": self._requests_prepared,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_cached_tokens": self._total_cached_tokens,
            "cache_hit_ratio": hit_ratio,
            "blocks": [it[2] for it in blocks_raw],
        }
