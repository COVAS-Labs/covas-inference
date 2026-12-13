from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from covas_inference import _native
from covas_inference.kv.rerope import _ChunkCache, _hash_chunk_tokens
from covas_inference.kv.sizing import _partial_state_rel_l2, probe_recurrent_decay
from covas_inference.kv.types import (
    CachedMessageEntry,
    CachePruningConfig,
    CacheStorage,
    KvStateData,
    PrefillResult,
    SegmentCacheEvent,
    load_seq_state,
    release_state,
    save_seq_state,
)
from covas_inference.prompt.types import CompiledPrompt, PromptSegment

logger = logging.getLogger(__name__)


class HybridReRopeKvCacheManager(_ChunkCache):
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
      state checkpoints keyed by ordered prefix. A model-agnostic runtime
      impulse-response probe determines `replay_window` (`W_replay`), the distance
      over which recurrent state perturbations decay:
        * Pure tail appends reuse the exact prefix checkpoint (zero approximation).
        * Edits at least `W_replay` tokens before the checkpoint allow restoring a
          saved recurrent checkpoint past the edit while splicing fresh attention KV.
        * Edits within `W_replay` tokens of the end replay recurrent layers from
          before the edit so short-range recurrent heads remain exact.
    """

    _hybrid = True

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
        super().__init__(
            ctx,
            pruning,
            max_tokens_per_chunk=max_tokens_per_chunk,
            storage=storage,
            wall_clock=wall_clock,
            monotonic_clock=monotonic_clock,
        )
        # Retain the legacy argument for callers. All state shares one global budget.
        self._configured_replay_window = replay_window
        self._replay_window: int | None = replay_window
        self._decay_threshold = decay_threshold
        self._probe_curve: dict[int, float] = dict(probe_curve) if probe_curve else {}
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

    def _restore_shifted_recr(
        self,
        seq_id: int,
        staging_seq: int,
        ckpt: CachedMessageEntry,
        target_pos_end: int,
    ) -> None:
        """Restore `PARTIAL_ONLY` recurrent state into `seq_id` aligned to `target_pos_end - 1`
        without touching `seq_id`'s `mem_attn` cells."""
        delta = target_pos_end - ckpt.base_pos
        if delta == 0:
            load_seq_state(
                self._ctx,
                seq_id,
                ckpt.kv_bytes,
                flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
            )
            return
        # Shift recurrent cell.pos on an otherwise empty staging_seq so mem_attn is untouched.
        self._ctx.kv_seq_rm(staging_seq, -1, -1)
        load_seq_state(
            self._ctx,
            staging_seq,
            ckpt.kv_bytes,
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
            if pp_total > step and done_now < pp_total and logger.isEnabledFor(logging.INFO):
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
        task_ckpts = [c for c in task_cache.entries.values() if c.chunk_hashes]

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
            if ent is not None and (ent.tokens != seg.tokens or (pos == 0 and ent.base_pos != 0)):
                ent = None
            seg_infos.append((idx, seg, pos, pos + sl, ent))
            pos += sl

        hashes = tuple(
            seg.content_hash or _hash_chunk_tokens(seg.role, seg.tokens) for _, seg, *_ in seg_infos
        )
        root_ckpt = best_ckpt = None
        best_ckpt_info_idx = -1
        best_ckpt_end_pos = 0
        best_ckpt_is_exact = False
        last_miss_end = -1
        for i, (_, _, _, e_pos, ent) in enumerate(seg_infos):
            if ent is None:
                last_miss_end = e_pos
                continue
            self._touch(ent, now_wall, now_mono)
            if e_pos >= n_total:
                continue  # Leave a token to compute logits.
            for ckpt in task_ckpts:
                if ckpt.chunk_hashes[-1] != hashes[i]:
                    continue
                exact = last_miss_end < 0 and ckpt.chunk_hashes == hashes[: i + 1]
                if not exact:
                    j = i
                    for old in reversed(ckpt.chunk_hashes):
                        if j < 0 or old != hashes[j]:
                            break
                        j -= 1
                    divergence = max(last_miss_end, seg_infos[j][3] if j >= 0 else 0)
                    if e_pos - divergence < w_replay:
                        continue
                self._touch(ckpt, now_wall, now_mono)
                if i == 0 and exact:
                    root_ckpt = ckpt
                if best_ckpt is None or (i, exact, ckpt.insert_order) > (
                    best_ckpt_info_idx,
                    best_ckpt_is_exact,
                    best_ckpt.insert_order,
                ):
                    best_ckpt = ckpt
                    best_ckpt_info_idx = i
                    best_ckpt_end_pos = e_pos
                    best_ckpt_is_exact = exact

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
                        "reuse_count": ent.reuse_count,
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
                        "pinned": False,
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
        pre_serialized_kv: dict[str, KvStateData] = {}
        checkpoints: list[CachedMessageEntry] = []
        cacheable = [
            i for i, (_, seg, *_) in enumerate(seg_infos) if seg.cacheable and seg.content_hash
        ]

        def capture(i: int) -> None:
            prefix = hashes[: i + 1]
            key = "recr:" + hashlib.sha256("|".join(prefix).encode()).hexdigest()
            if key in task_cache.entries:
                return
            state = save_seq_state(
                self._ctx, seq_id, flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY, storage=self._storage
            )
            checkpoints.append(
                CachedMessageEntry(key, "", [], state, seg_infos[i][3], chunk_hashes=prefix)
            )

        def _decode_to_end_and_capture(start_p: int) -> tuple[int, float]:
            nonlocal decoded_tokens
            total_dec_ms = 0.0
            boundaries = {}
            if cacheable:
                end = seg_infos[cacheable[-1]][3]
                gap = max(512, w_replay)
                for i in reversed(cacheable[:-1]):
                    if start_p + gap <= seg_infos[i][3] <= end - gap:
                        boundaries[seg_infos[i][3]] = i
                        break
                if end > start_p:
                    boundaries[end] = cacheable[-1]
            boundaries.setdefault(n_total, None)
            for stop, index in boundaries.items():
                if stop <= start_p:
                    continue
                rc, ms = self._decode_chunked(
                    tokens[start_p:stop],
                    start_p,
                    seq_id,
                    stop == n_total,
                    cancel_event,
                    task_tag=task_tag,
                    pp_done_before=decoded_tokens,
                    pp_total=plan_decode_tok,
                )
                total_dec_ms += ms
                if rc:
                    return rc, total_dec_ms
                decoded_tokens += stop - start_p
                start_p = stop
                if index is not None:
                    capture(index)
            return 0, total_dec_ms

        if best_ckpt is not None:
            if best_ckpt_is_exact:
                self._exact_prefix_restores += 1
            else:
                self._split_restores += 1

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
                        root_ckpt.kv_bytes,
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
            # the first recurrent checkpoint before decoding the rest.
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
                    capture(0)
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
            checkpoints=checkpoints,
            segments=segment_events,
            cache_restore_ms=cache_restore_ms,
            cache_rerope_ms=cache_rerope_ms,
            prefill_decode_ms=prefill_decode_ms,
            prefill_total_ms=prefill_total_ms,
        )

    def stats(self) -> dict[str, Any]:
        stats = super().stats()
        checkpoints = [
            c for t in self._tasks.values() for c in t.entries.values() if c.chunk_hashes
        ]
        stats.update(
            replay_window=self._replay_window,
            probe_curve=dict(self._probe_curve),
            split_restores=self._split_restores,
            exact_prefix_restores=self._exact_prefix_restores,
            recurrent_checkpoints=len(checkpoints),
            recurrent_checkpoint_bytes=sum(c.size_bytes for c in checkpoints),
        )
        return stats
