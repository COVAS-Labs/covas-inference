from __future__ import annotations

import array
import hashlib
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from covas_inference import _native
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
    release_state,
    save_seq_state,
    state_size_bytes,
    state_storage,
)
from covas_inference.prompt.types import CompiledPrompt, PromptSegment, hash_message

logger = logging.getLogger(__name__)


def _hash_chunk_tokens(role: str, tokens: list[int]) -> str:
    h = hashlib.sha256()
    h.update(b"chunk:")
    h.update(role.encode("utf-8"))
    h.update(b"\x00")
    h.update(array.array("i", tokens).tobytes())
    return h.hexdigest()


class ReRopeKvCacheManager:
    """Per-task, message-level KV cache using single-pass delta RoPE shifting.

    Requests are grouped into independent task caches keyed by the first message's
    canonical hash (`prompt.task_hash`). After a prompt is processed, every newly
    evaluated cacheable message is detached at its original position (`base_pos =
    start_pos`) without store-time RoPE rotation and stored alongside its message
    hash and reuse counter. Incoming requests look up each message by hash,
    restore cached hits, apply a single signed delta shift (`delta = seg_start -
    entry.base_pos`) via `kv_seq_add` only when `delta != 0`, merge them into
    the active sequence, and decode only missing segments.
    """

    def __init__(
        self,
        ctx: _native.Context,
        pruning: CachePruningConfig | None = None,
        *,
        max_tokens_per_chunk: int = 256,
        storage: CacheStorage = "ram",
        wall_clock: Callable[[], float] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        if storage not in ("ram", "vram"):
            raise ValueError(f"storage must be 'ram' or 'vram', got {storage!r}")
        if max_tokens_per_chunk < 0:
            raise ValueError("max_tokens_per_chunk must be >= 0")
        if not ctx.kv_unified:
            raise ValueError("ReRopeKvCacheManager requires ContextConfig(kv_unified=True)")
        if ctx.n_seq_max < 2:
            raise ValueError("ReRopeKvCacheManager requires n_seq_max >= 2")
        model_info = ctx.model.info()
        if getattr(model_info, "is_recurrent", False) or getattr(model_info, "is_hybrid", False):
            raise RuntimeError(
                "ReRopeKvCacheManager does not support recurrent or hybrid models; "
                "use PrefixKvCacheManager with checkpoint/snapshot caching instead"
            )
        if not ctx.memory_can_shift():
            raise RuntimeError("Context memory does not support KV RoPE position shifting")

        self._ctx = ctx
        self._pruning = pruning or CachePruningConfig()
        self._max_tokens_per_chunk = max_tokens_per_chunk
        self._storage: CacheStorage = storage
        self._n_swa = int(getattr(model_info, "n_swa", 0) or 0)
        self._wall_clock = wall_clock or time.time
        self._monotonic_clock = monotonic_clock or time.monotonic
        self._tasks: dict[str, TaskKvCache] = {}
        self._ghost_freq: dict[tuple[str, str], int] = {}
        self._ghost_freq_cap = 16384
        self._requests_prepared = 0
        self._total_prompt_tokens = 0
        self._total_cached_tokens = 0
        self._access_seq = 0
        self._insert_order = 0
        self._total_evicted_entries = 0
        self._total_evicted_bytes = 0
        self._prune_count = 0

    def _validate_seq_id(self, seq_id: int) -> None:
        if seq_id < 0 or seq_id >= self._ctx.n_seq_max:
            raise ValueError(f"seq_id {seq_id} out of range [0, {self._ctx.n_seq_max})")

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
        total_bytes = sum(t.size_bytes for t in self._tasks.values())
        return total_entries, total_bytes

    @staticmethod
    def _pressure_for(
        total_entries: int,
        total_bytes: int,
        max_bytes: int,
        max_entries: int,
    ) -> float:
        p_bytes = (total_bytes / max_bytes) if max_bytes > 0 else 0.0
        p_entries = (total_entries / max_entries) if max_entries > 0 else 0.0
        return max(p_bytes, p_entries)

    def cache_pressure(self) -> float:
        total_entries, total_bytes = self._total_cache_usage()
        return self._pressure_for(
            total_entries,
            total_bytes,
            self._pruning.max_bytes,
            self._pruning.max_entries,
        )

    def _record_ghost_seen(self, task_hash: str, msg_hash: str) -> int:
        if not msg_hash:
            return 1
        key = (task_hash, msg_hash)
        count = self._ghost_freq.get(key, 0) + 1
        self._ghost_freq[key] = count
        if len(self._ghost_freq) > self._ghost_freq_cap:
            # Drop oldest 25% of ghost entries (insertion-ordered dict).
            drop = self._ghost_freq_cap // 4
            for old_key in list(self._ghost_freq.keys())[:drop]:
                self._ghost_freq.pop(old_key, None)
        return count

    def entry_retention_score(
        self,
        entry: CachedMessageEntry,
        *,
        task_hash: str = "",
        now_mono: float | None = None,
        access_seq: int | None = None,
    ) -> float:
        """Compute retention score balancing recent use against reuse density (higher = keep)."""
        t_now = self._monotonic_clock() if now_mono is None else now_mono
        seq_now = self._access_seq if access_seq is None else access_seq
        cfg = self._pruning

        idle_s = max(0.0, t_now - entry.last_used_mono)
        age_s = max(0.0, t_now - entry.first_inserted_mono)
        idle_req = max(0, seq_now - entry.last_used_seq)
        age_req = max(0, seq_now - entry.first_inserted_seq)

        hl_s = cfg.recency_half_life_seconds
        hl_req = cfg.recency_half_life_requests
        idle_steps = max(
            0.0,
            idle_s / hl_s if hl_s > 0.0 else 0.0,
            idle_req / hl_req if hl_req > 0 else 0.0,
        )
        life_windows = max(
            1.0,
            age_s / hl_s if hl_s > 0.0 else 1.0,
            age_req / hl_req if hl_req > 0 else 1.0,
        )

        recency = math.pow(2.0, -min(idle_steps, 500.0))
        ghost_reuse = (
            max(0, self._ghost_freq.get((task_hash, entry.msg_hash), 1) - 1)
            if task_hash
            else 0
        )
        eff_reuse = max(entry.reuse_count, ghost_reuse)
        reuse_density = eff_reuse / life_windows
        return recency * (
            cfg.recency_weight + cfg.frequency_weight * math.log2(1.0 + reuse_density)
        )

    def _evict_sort_key(
        self,
        task_hash: str,
        entry: CachedMessageEntry,
        *,
        now_mono: float,
        access_seq: int,
    ) -> tuple[float, int, float, int, float, int, int, str, str]:
        score = self.entry_retention_score(
            entry,
            task_hash=task_hash,
            now_mono=now_mono,
            access_seq=access_seq,
        )
        return (
            score,
            entry.reuse_count,
            entry.last_used_mono,
            entry.last_used_seq,
            entry.first_inserted_mono,
            entry.first_inserted_seq,
            -entry.size_bytes,
            entry.msg_hash,
            task_hash,
        )

    def _resolve_task_hash(self, prompt: CompiledPrompt) -> str:
        if prompt.task_hash:
            return prompt.task_hash
        if prompt.segments and prompt.segments[0].content_hash:
            return prompt.segments[0].content_hash
        return hash_message("fallback", prompt.formatted_text)

    def _effective_segments(self, prompt: CompiledPrompt) -> list[PromptSegment]:
        if not prompt.segments:
            return [
                PromptSegment(
                    name="prompt",
                    role="user",
                    text=prompt.formatted_text,
                    tokens=list(prompt.tokens),
                    content_hash="",
                    cacheable=False,
                )
            ]

        chunk_limit = self._max_tokens_per_chunk
        if chunk_limit <= 0:
            return prompt.segments

        out: list[PromptSegment] = []
        for seg in prompt.segments:
            if not seg.cacheable or len(seg.tokens) <= chunk_limit:
                out.append(seg)
                continue

            for chunk_idx, offset in enumerate(range(0, len(seg.tokens), chunk_limit)):
                chunk_tokens = list(seg.tokens[offset : offset + chunk_limit])
                out.append(
                    PromptSegment(
                        name=f"{seg.name}#chunk{chunk_idx}",
                        role=seg.role,
                        text="",
                        tokens=chunk_tokens,
                        content_hash=_hash_chunk_tokens(seg.role, chunk_tokens),
                        cacheable=True,
                        pinned=seg.pinned,
                    )
                )
        return out

    def _decode_run(
        self,
        tokens: list[int],
        start_pos: int,
        seq_id: int,
        output_last_logits: bool,
        cancel_event: threading.Event | None,
        needs_rerope_flush: bool,
        *,
        task_tag: str = "-",
        pp_decoded_before: int = 0,
        pp_total_to_decode: int = 0,
    ) -> tuple[int, float, float]:
        """Flush any pending RoPE shifts (measured separately) and decode `tokens`."""
        rerope_ms = 0.0
        decode_ms = 0.0
        if not tokens:
            return 0, rerope_ms, decode_ms
        if cancel_event is not None and cancel_event.is_set():
            return 2, rerope_ms, decode_ms

        if needs_rerope_flush:
            t_rope = time.perf_counter()
            self._ctx.kv_update(False)
            rerope_ms = (time.perf_counter() - t_rope) * 1000.0

        step_size = max(1, int(getattr(self._ctx, "n_batch", len(tokens)) or len(tokens)))
        n_run = len(tokens)
        offset = 0
        while offset < n_run:
            if cancel_event is not None and cancel_event.is_set():
                return 2, rerope_ms, decode_ms
            end = min(n_run, offset + step_size)
            chunk = tokens[offset:end]
            is_last_chunk = end == n_run

            t_dec = time.perf_counter()
            rc = self._ctx.decode_tokens(
                chunk,
                start_pos + offset,
                seq_id=seq_id,
                output_last_logits=output_last_logits and is_last_chunk,
            )
            chunk_ms = (time.perf_counter() - t_dec) * 1000.0
            decode_ms += chunk_ms
            if rc == 1:
                raise RuntimeError("KV cache full during Re-RoPE prompt prefill")
            if rc == 2 or (cancel_event is not None and cancel_event.is_set()):
                return 2, rerope_ms, decode_ms

            offset = end
            if pp_total_to_decode > step_size and offset < n_run and logger.isEnabledFor(
                logging.INFO
            ):
                done_now = pp_decoded_before + offset
                rem = max(0, pp_total_to_decode - done_now)
                pct = (done_now / pp_total_to_decode * 100.0) if pp_total_to_decode > 0 else 100.0
                tps = (len(chunk) / (chunk_ms / 1000.0)) if chunk_ms > 0 else 0.0
                logger.info(
                    "[pp task=%s] %d/%d tok (%.1f%%) remaining=%d tok | %.1f tok/s (%.1fms)",
                    task_tag,
                    done_now,
                    pp_total_to_decode,
                    pct,
                    rem,
                    tps,
                    chunk_ms,
                    extra={
                        "covas_event": {
                            "type": "pp_progress",
                            "task_hash": task_tag,
                            "done_tokens": done_now,
                            "total_tokens": pp_total_to_decode,
                            "remaining_tokens": rem,
                            "pct": round(pct, 1),
                            "tps": round(tps, 1),
                            "batch_ms": round(chunk_ms, 2),
                        }
                    },
                )
        return 0, rerope_ms, decode_ms

    def prefill(
        self,
        prompt: CompiledPrompt,
        seq_id: int = 0,
        use_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> PrefillResult:
        t_prefill_start = time.perf_counter()
        self._validate_seq_id(seq_id)
        tokens = prompt.tokens
        if not tokens:
            raise ValueError("Prompt must tokenize to at least 1 token")
        if len(tokens) > self._ctx.n_ctx_seq:
            raise ValueError(
                f"Prompt length ({len(tokens)} tokens) exceeds context n_ctx_seq "
                f"({self._ctx.n_ctx_seq})"
            )

        self._ctx.kv_clear(False)

        task_hash = self._resolve_task_hash(prompt)
        segments = self._effective_segments(prompt)

        if not use_cache:
            rc, _, decode_ms = self._decode_run(tokens, 0, seq_id, True, cancel_event, False)
            total_ms = (time.perf_counter() - t_prefill_start) * 1000.0
            if rc == 2:
                return PrefillResult(
                    seq_id=seq_id,
                    prompt_tokens=len(tokens),
                    cached_tokens=0,
                    decoded_tokens=0,
                    task_hash=task_hash,
                    mode="rerope",
                    cache_enabled=False,
                    aborted=True,
                    prefill_decode_ms=decode_ms,
                    prefill_total_ms=total_ms,
                )
            seg_events: list[SegmentCacheEvent] = []
            pos = 0
            for idx, seg in enumerate(segments):
                seg_len = len(seg.tokens)
                if seg_len == 0:
                    continue
                seg_events.append(
                    SegmentCacheEvent(
                        index=idx,
                        name=seg.name,
                        role=seg.role,
                        msg_hash=seg.content_hash,
                        start_pos=pos,
                        end_pos=pos + seg_len,
                        n_tokens=seg_len,
                        status="uncacheable",
                    )
                )
                pos += seg_len
            self._requests_prepared += 1
            self._total_prompt_tokens += len(tokens)
            return PrefillResult(
                seq_id=seq_id,
                prompt_tokens=len(tokens),
                cached_tokens=0,
                decoded_tokens=len(tokens),
                task_hash=task_hash,
                mode="rerope",
                cache_enabled=False,
                segments=seg_events,
                prefill_decode_ms=decode_ms,
                prefill_total_ms=total_ms,
            )

        now_wall = self._wall_clock()
        now_mono = self._monotonic_clock()
        self._access_seq += 1
        task_cache = self._get_or_create_task(task_hash, now_wall, now_mono)
        task_cache.request_count += 1
        task_cache.last_used_at = now_wall
        task_cache.last_used_mono = now_mono
        task_tag = task_hash[:12] if task_hash else "-"

        # Pre-scan cache hits/misses so we can log per-message plan & remaining pp tokens up front.
        planned_hits = 0
        planned_misses = 0
        planned_cached_tok = 0
        planned_decode_tok = 0
        if logger.isEnabledFor(logging.INFO):
            p_pos = 0
            hit_by_role: dict[str, list[int]] = {}
            miss_items: list[str] = []
            seg_lines: list[str] = []
            seg_payloads: list[dict[str, Any]] = []
            for p_idx, p_seg in enumerate(segments):
                p_len = len(p_seg.tokens)
                if p_len == 0:
                    continue
                p_ent = (
                    task_cache.entries.get(p_seg.content_hash)
                    if (p_seg.cacheable and p_seg.content_hash)
                    else None
                )
                if (
                    p_ent is not None
                    and p_ent.tokens == p_seg.tokens
                    and (p_ent.base_pos == 0) == (p_pos == 0)
                ):
                    planned_hits += 1
                    planned_cached_tok += p_len
                    hit_by_role.setdefault(p_seg.role, []).append(p_len)
                    delta = p_pos - p_ent.base_pos
                    seg_lines.append(
                        f"  seg #{p_idx:02d} HIT  {p_seg.name} ({p_seg.role}) "
                        f"{p_len} tok pos={p_pos}..{p_pos + p_len} shift={delta:+d}"
                    )
                    seg_payloads.append(
                        {
                            "index": p_idx,
                            "id": f"{task_hash}:{p_seg.content_hash}",
                            "msg_hash": p_seg.content_hash,
                            "name": p_seg.name,
                            "role": p_seg.role,
                            "n_tokens": p_len,
                            "start_pos": p_pos,
                            "end_pos": p_pos + p_len,
                            "status": "hit",
                            "base_pos": p_ent.base_pos,
                            "shift": delta,
                            "reuse_count": p_ent.reuse_count + 1,
                            "pinned": bool(p_ent.pinned),
                        }
                    )
                else:
                    planned_decode_tok += p_len
                    if p_seg.cacheable and p_seg.content_hash:
                        planned_misses += 1
                        miss_items.append(f"{p_seg.name}:{p_len}")
                        st_lbl = "MISS"
                        st_code = "miss"
                    else:
                        st_lbl = "SKIP"
                        st_code = "uncacheable"
                    seg_lines.append(
                        f"  seg #{p_idx:02d} {st_lbl} {p_seg.name} ({p_seg.role}) "
                        f"{p_len} tok pos={p_pos}..{p_pos + p_len}"
                    )
                    seg_payloads.append(
                        {
                            "index": p_idx,
                            "id": (
                                f"{task_hash}:{p_seg.content_hash}"
                                if st_code == "miss"
                                else ""
                            ),
                            "msg_hash": p_seg.content_hash if st_code == "miss" else "",
                            "name": p_seg.name,
                            "role": p_seg.role,
                            "n_tokens": p_len,
                            "start_pos": p_pos,
                            "end_pos": p_pos + p_len,
                            "status": st_code,
                            "base_pos": p_pos if st_code == "miss" else None,
                            "shift": 0,
                            "reuse_count": 0,
                            "pinned": bool(p_seg.pinned),
                        }
                    )
                p_pos += p_len
            if planned_decode_tok == 0 and len(tokens) > 0:
                planned_decode_tok = 1
                planned_cached_tok = max(0, planned_cached_tok - 1)
            hit_pct = (planned_cached_tok / len(tokens) * 100.0) if tokens else 0.0
            hit_summary = ", ".join(
                f"{r}x{len(ls)}:{sum(ls)}" for r, ls in hit_by_role.items()
            )
            miss_summary = ", ".join(miss_items[:12]) + (
                f", ... (+{len(miss_items) - 12} more)" if len(miss_items) > 12 else ""
            )
            logger.info(
                "[kv task=%s] plan prompt=%d tok cached=%d (%.1f%%) remaining_pp=%d tok "
                "| hits=%d [%s] misses=%d [%s]",
                task_tag,
                len(tokens),
                planned_cached_tok,
                hit_pct,
                planned_decode_tok,
                planned_hits,
                hit_summary or "-",
                planned_misses,
                miss_summary or "-",
                extra={
                    "covas_event": {
                        "type": "kv_plan",
                        "mode": "rerope",
                        "task_hash": task_hash,
                        "task_tag": task_tag,
                        "prompt_tokens": len(tokens),
                        "cached_tokens": planned_cached_tok,
                        "remaining_pp": planned_decode_tok,
                        "hit_pct": round(hit_pct, 2),
                        "hits": planned_hits,
                        "misses": planned_misses,
                        "max_tokens_per_chunk": self._max_tokens_per_chunk,
                        "segments": seg_payloads,
                    }
                },
            )
            if len(seg_lines) <= 24:
                for line in seg_lines:
                    logger.info("[kv task=%s]%s", task_tag, line)
            elif logger.isEnabledFor(logging.DEBUG):
                for line in seg_lines:
                    logger.debug("[kv task=%s]%s", task_tag, line)

        staging_seq = 1 if seq_id == 0 else 0

        pos = 0
        cached_tokens = 0
        decoded_tokens = 0
        cache_hits = 0
        cache_misses = 0
        cache_restore_ms = 0.0
        cache_rerope_ms = 0.0
        prefill_decode_ms = 0.0
        needs_rerope_flush = False
        pending_tokens: list[int] = []
        pending_start = 0
        pending_new_segs: list[tuple[PromptSegment, int, int]] = []
        pre_serialized_kv: dict[str, bytes] = {}
        last_decoded_end = 0
        new_segments: list[tuple[PromptSegment, int, int]] = []
        seen_new_hashes: set[str] = set()
        segment_events: list[SegmentCacheEvent] = []

        for idx, seg in enumerate(segments):
            seg_tokens = seg.tokens
            seg_len = len(seg_tokens)
            if seg_len == 0:
                continue

            seg_start = pos
            seg_end = pos + seg_len
            pos = seg_end

            entry = (
                task_cache.entries.get(seg.content_hash)
                if (seg.cacheable and seg.content_hash)
                else None
            )
            if (
                entry is not None
                and entry.tokens == seg_tokens
                and (entry.base_pos == 0) == (seg_start == 0)
            ):
                if pending_tokens:
                    rc, r_ms, d_ms = self._decode_run(
                        pending_tokens,
                        pending_start,
                        seq_id,
                        False,
                        cancel_event,
                        needs_rerope_flush,
                        task_tag=task_tag,
                        pp_decoded_before=decoded_tokens,
                        pp_total_to_decode=planned_decode_tok,
                    )
                    cache_rerope_ms += r_ms
                    prefill_decode_ms += d_ms
                    needs_rerope_flush = False
                    if rc == 2:
                        return PrefillResult(
                            seq_id=seq_id,
                            prompt_tokens=len(tokens),
                            cached_tokens=cached_tokens,
                            decoded_tokens=decoded_tokens,
                            task_hash=task_hash,
                            mode="rerope",
                            cache_enabled=True,
                            cache_hits=cache_hits,
                            cache_misses=cache_misses,
                            aborted=True,
                            segments=segment_events,
                            cache_restore_ms=cache_restore_ms,
                            cache_rerope_ms=cache_rerope_ms,
                            prefill_decode_ms=prefill_decode_ms,
                            prefill_total_ms=(time.perf_counter() - t_prefill_start) * 1000.0,
                        )
                    decoded_tokens += len(pending_tokens)
                    last_decoded_end = pending_start + len(pending_tokens)
                    pending_tokens.clear()
                    # On SWA models, snapshot newly decoded mid-prompt segments now before later
                    # restores/decodes advance pos_max past their SWA window and overwrite cells.
                    if self._n_swa > 0 and pending_new_segs:
                        for p_seg, p_start, p_end in pending_new_segs:
                            if p_seg.content_hash in pre_serialized_kv:
                                continue
                            self._ctx.kv_seq_rm(staging_seq, -1, -1)
                            self._ctx.kv_seq_cp(seq_id, staging_seq, p_start, p_end)
                            b = self._ctx.kv_seq_bounds(staging_seq)
                            if not b.empty and b.pos_min == p_start and b.pos_max == p_end - 1:
                                pre_serialized_kv[p_seg.content_hash] = save_seq_state(
                                    self._ctx,
                                    staging_seq,
                                    storage=self._storage,
                                )
                            self._ctx.kv_seq_rm(staging_seq, -1, -1)
                    pending_new_segs.clear()

                if cancel_event is not None and cancel_event.is_set():
                    return PrefillResult(
                        seq_id=seq_id,
                        prompt_tokens=len(tokens),
                        cached_tokens=cached_tokens,
                        decoded_tokens=decoded_tokens,
                        task_hash=task_hash,
                        mode="rerope",
                        cache_enabled=True,
                        cache_hits=cache_hits,
                        cache_misses=cache_misses,
                        aborted=True,
                        segments=segment_events,
                        cache_restore_ms=cache_restore_ms,
                        cache_rerope_ms=cache_rerope_ms,
                        prefill_decode_ms=prefill_decode_ms,
                        prefill_total_ms=(time.perf_counter() - t_prefill_start) * 1000.0,
                    )

                delta = seg_start - entry.base_pos
                t_res = time.perf_counter()
                load_seq_state(self._ctx, staging_seq, entry.kv_bytes)
                if delta != 0:
                    self._ctx.kv_seq_add(staging_seq, -1, -1, delta)
                    needs_rerope_flush = True
                self._ctx.kv_seq_cp(staging_seq, seq_id, -1, -1)
                self._ctx.kv_seq_rm(staging_seq, -1, -1)
                seg_restore_ms = (time.perf_counter() - t_res) * 1000.0
                cache_restore_ms += seg_restore_ms

                entry.reuse_count += 1
                entry.last_used_at = now_wall
                entry.last_used_mono = now_mono
                entry.last_used_seq = self._access_seq
                entry.last_used_task_req = task_cache.request_count
                self._record_ghost_seen(task_hash, seg.content_hash)
                cached_tokens += seg_len
                cache_hits += 1
                segment_events.append(
                    SegmentCacheEvent(
                        index=idx,
                        name=seg.name,
                        role=seg.role,
                        msg_hash=seg.content_hash,
                        start_pos=seg_start,
                        end_pos=seg_end,
                        n_tokens=seg_len,
                        status="hit",
                        rerope_shift=delta,
                        cached_base_pos=entry.base_pos,
                        reuse_count=entry.reuse_count,
                        kv_bytes=entry.size_bytes,
                        restore_ms=seg_restore_ms,
                        first_inserted_at=entry.first_inserted_at,
                        last_used_at=entry.last_used_at,
                    )
                )
            else:
                if not pending_tokens:
                    pending_start = seg_start
                pending_tokens.extend(seg_tokens)
                is_cacheable = bool(seg.cacheable and seg.content_hash)
                if is_cacheable:
                    cache_misses += 1
                    if seg.content_hash not in seen_new_hashes:
                        seen_new_hashes.add(seg.content_hash)
                        self._record_ghost_seen(task_hash, seg.content_hash)
                        new_segments.append((seg, seg_start, seg_end))
                        pending_new_segs.append((seg, seg_start, seg_end))
                segment_events.append(
                    SegmentCacheEvent(
                        index=idx,
                        name=seg.name,
                        role=seg.role,
                        msg_hash=seg.content_hash,
                        start_pos=seg_start,
                        end_pos=seg_end,
                        n_tokens=seg_len,
                        status="miss" if is_cacheable else "uncacheable",
                        cached_base_pos=seg_start if is_cacheable else None,
                    )
                )

        if pending_tokens:
            rc, r_ms, d_ms = self._decode_run(
                pending_tokens,
                pending_start,
                seq_id,
                True,
                cancel_event,
                needs_rerope_flush,
                task_tag=task_tag,
                pp_decoded_before=decoded_tokens,
                pp_total_to_decode=planned_decode_tok,
            )
            cache_rerope_ms += r_ms
            prefill_decode_ms += d_ms
            needs_rerope_flush = False
            if rc == 2:
                return PrefillResult(
                    seq_id=seq_id,
                    prompt_tokens=len(tokens),
                    cached_tokens=cached_tokens,
                    decoded_tokens=decoded_tokens,
                    task_hash=task_hash,
                    mode="rerope",
                    cache_enabled=True,
                    cache_hits=cache_hits,
                    cache_misses=cache_misses,
                    aborted=True,
                    segments=segment_events,
                    cache_restore_ms=cache_restore_ms,
                    cache_rerope_ms=cache_rerope_ms,
                    prefill_decode_ms=prefill_decode_ms,
                    prefill_total_ms=(time.perf_counter() - t_prefill_start) * 1000.0,
                )
            decoded_tokens += len(pending_tokens)
            last_decoded_end = pending_start + len(pending_tokens)
            pending_tokens.clear()

        # Ensure output logits at the final prompt position exist even if the prompt
        # ended with a cached segment (e.g., all-hit prompt without generation_prompt).
        if last_decoded_end < len(tokens):
            tail_pos = len(tokens) - 1
            self._ctx.kv_seq_rm(seq_id, tail_pos, -1)
            rc, r_ms, d_ms = self._decode_run(
                [tokens[tail_pos]],
                tail_pos,
                seq_id,
                True,
                cancel_event,
                needs_rerope_flush,
            )
            cache_rerope_ms += r_ms
            prefill_decode_ms += d_ms
            needs_rerope_flush = False
            if rc == 2:
                return PrefillResult(
                    seq_id=seq_id,
                    prompt_tokens=len(tokens),
                    cached_tokens=cached_tokens,
                    decoded_tokens=decoded_tokens,
                    task_hash=task_hash,
                    mode="rerope",
                    cache_enabled=True,
                    cache_hits=cache_hits,
                    cache_misses=cache_misses,
                    aborted=True,
                    segments=segment_events,
                    cache_restore_ms=cache_restore_ms,
                    cache_rerope_ms=cache_rerope_ms,
                    prefill_decode_ms=prefill_decode_ms,
                    prefill_total_ms=(time.perf_counter() - t_prefill_start) * 1000.0,
                )
            cached_tokens = max(0, cached_tokens - 1)
            decoded_tokens += 1

        prefill_total_ms = (time.perf_counter() - t_prefill_start) * 1000.0
        if logger.isEnabledFor(logging.INFO):
            hit_pct = (cached_tokens / len(tokens) * 100.0) if tokens else 0.0
            eff_tps = (len(tokens) / (prefill_total_ms / 1000.0)) if prefill_total_ms > 0 else 0.0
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
        self._total_prompt_tokens += len(tokens)
        self._total_cached_tokens += cached_tokens
        task_cache.total_prompt_tokens += len(tokens)
        task_cache.total_cached_tokens += cached_tokens

        return PrefillResult(
            seq_id=seq_id,
            prompt_tokens=len(tokens),
            cached_tokens=cached_tokens,
            decoded_tokens=decoded_tokens,
            task_hash=task_hash,
            mode="rerope",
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

    def _prune_internal(
        self,
        *,
        soft_bytes: int | None,
        hard_bytes: int | None,
        soft_entries: int | None,
        hard_entries: int | None,
        task_hash: str | None = None,
        protected_keys: set[tuple[str, str]] | None = None,
        include_pinned: bool = False,
        now_mono: float | None = None,
    ) -> PruneResult:
        t_start = time.perf_counter()
        t_now = self._monotonic_clock() if now_mono is None else now_mono
        total_entries_before, total_bytes_before = self._total_cache_usage()
        pressure_before = self._pressure_for(
            total_entries_before,
            total_bytes_before,
            self._pruning.max_bytes,
            self._pruning.max_entries,
        )

        if task_hash is not None:
            task_obj = self._tasks.get(task_hash)
            tasks_in_scope = [(task_hash, task_obj)] if task_obj is not None else []
        else:
            tasks_in_scope = list(self._tasks.items())

        scope_entries = sum(len(t.entries) for _, t in tasks_in_scope)
        scope_bytes = sum(t.size_bytes for _, t in tasks_in_scope)

        def _exceeds_soft(cur_entries: int, cur_bytes: int) -> bool:
            if soft_bytes is not None and cur_bytes > soft_bytes:
                return True
            return soft_entries is not None and cur_entries > soft_entries

        def _exceeds_hard(cur_entries: int, cur_bytes: int) -> bool:
            if hard_bytes is not None and cur_bytes > hard_bytes:
                return True
            return hard_entries is not None and cur_entries > hard_entries

        if not _exceeds_soft(scope_entries, scope_bytes):
            return PruneResult(
                remaining_entries=total_entries_before,
                remaining_bytes=total_bytes_before,
                pressure_before=round(pressure_before, 4),
                pressure_after=round(pressure_before, 4),
                prune_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        tier0_dead: list[tuple[tuple[Any, ...], str, str]] = []
        tier0_live: list[tuple[tuple[Any, ...], str, str]] = []
        tier1: list[tuple[tuple[Any, ...], str, str]] = []
        tier2: list[tuple[tuple[Any, ...], str, str]] = []
        tier3: list[tuple[tuple[Any, ...], str, str]] = []
        prot = protected_keys or set()
        min_age = self._pruning.min_age_seconds

        for thash, task in tasks_in_scope:
            for mhash, entry in task.entries.items():
                item = (
                    self._evict_sort_key(
                        thash,
                        entry,
                        now_mono=t_now,
                        access_seq=self._access_seq,
                    ),
                    thash,
                    mhash,
                )
                if entry.pinned:
                    if include_pinned:
                        tier3.append(item)
                    continue
                if (thash, mhash) in prot:
                    tier2.append(item)
                elif max(0.0, t_now - entry.first_inserted_mono) >= min_age:
                    # Entries absent from their own task's latest request (t_idle >= 1)
                    # are either one-shots or dropped from a sliding window: evict them
                    # before touching entries still active in another task's latest turn.
                    task_idle = max(0, task.request_count - entry.last_used_task_req)
                    if task_idle >= 1:
                        tier0_dead.append(item)
                    else:
                        tier0_live.append(item)
                else:
                    tier1.append(item)

        tier0_dead.sort(key=lambda it: it[0])
        tier0_live.sort(key=lambda it: it[0])
        tier1.sort(key=lambda it: it[0])
        tier2.sort(key=lambda it: it[0])
        tier3.sort(key=lambda it: it[0])

        evicted_entries = 0
        evicted_bytes = 0
        evicted_hashes: list[str] = []
        evicted_ids: list[str] = []

        def _evict_from(
            candidates: list[tuple[tuple[Any, ...], str, str]],
            limit_fn: Callable[[int, int], bool],
        ) -> None:
            nonlocal scope_entries, scope_bytes, evicted_entries, evicted_bytes
            for _, thash, mhash in candidates:
                if not limit_fn(scope_entries, scope_bytes):
                    break
                task = self._tasks.get(thash)
                if task is None:
                    continue
                removed = task.entries.pop(mhash, None)
                if removed is None:
                    continue
                ev_bytes = removed.size_bytes
                removed.release()
                task.evicted_entries += 1
                task.evicted_bytes += ev_bytes
                self._total_evicted_entries += 1
                self._total_evicted_bytes += ev_bytes
                scope_entries -= 1
                scope_bytes -= ev_bytes
                evicted_entries += 1
                evicted_bytes += ev_bytes
                evicted_hashes.append(mhash)
                evicted_ids.append(f"{thash}:{mhash}")
                if not task.entries:
                    self._tasks.pop(thash, None)

        _evict_from(tier0_dead, _exceeds_soft)
        _evict_from(tier0_live, _exceeds_hard)
        _evict_from(tier1, _exceeds_hard)
        _evict_from(tier2, _exceeds_hard)
        if include_pinned:
            _evict_from(tier3, _exceeds_hard)

        if evicted_entries > 0:
            self._prune_count += 1

        remaining_entries, remaining_bytes = self._total_cache_usage()
        pressure_after = self._pressure_for(
            remaining_entries,
            remaining_bytes,
            self._pruning.max_bytes,
            self._pruning.max_entries,
        )
        return PruneResult(
            evicted_entries=evicted_entries,
            evicted_bytes=evicted_bytes,
            evicted_hashes=evicted_hashes,
            evicted_ids=evicted_ids,
            remaining_entries=remaining_entries,
            remaining_bytes=remaining_bytes,
            pressure_before=round(pressure_before, 4),
            pressure_after=round(pressure_after, 4),
            prune_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    def prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str | None = None,
        *,
        include_pinned: bool = False,
    ) -> PruneResult:
        if target_bytes is not None and target_bytes < 0:
            raise ValueError("target_bytes must be >= 0")
        if max_entries is not None and max_entries < 0:
            raise ValueError("max_entries must be >= 0")

        if target_bytes is None and max_entries is None:
            cfg = self._pruning
            if cfg.max_bytes == 0 and cfg.max_entries == 0:
                total_entries, total_bytes = self._total_cache_usage()
                return PruneResult(
                    remaining_entries=total_entries,
                    remaining_bytes=total_bytes,
                )
            hard_bytes = cfg.max_bytes if cfg.max_bytes > 0 else None
            soft_bytes = (
                int(hard_bytes * cfg.target_ratio) if hard_bytes is not None else None
            )
            hard_entries = cfg.max_entries if cfg.max_entries > 0 else None
            soft_entries = (
                max(1, int(hard_entries * cfg.target_ratio))
                if hard_entries is not None
                else None
            )
        else:
            soft_bytes = target_bytes
            hard_bytes = target_bytes
            soft_entries = max_entries
            hard_entries = max_entries

        return self._prune_internal(
            soft_bytes=soft_bytes,
            hard_bytes=hard_bytes,
            soft_entries=soft_entries,
            hard_entries=hard_entries,
            task_hash=task_hash,
            include_pinned=include_pinned,
        )

    def _finalize_snapshot(
        self,
        task_hash: str,
        *,
        stored_entries: int = 0,
        stored_bytes: int = 0,
        stored_sizes: dict[str, int] | None = None,
        stored_timestamps: dict[str, tuple[float, float]] | None = None,
        prune_res: PruneResult | None = None,
        rotate_ms: float = 0.0,
        serialize_ms: float = 0.0,
        store_ms: float = 0.0,
    ) -> FinalizeResult:
        task_after = self._tasks.get(task_hash)
        total_entries, total_bytes = self._total_cache_usage()
        pressure = self._pressure_for(
            total_entries,
            total_bytes,
            self._pruning.max_bytes,
            self._pruning.max_entries,
        )
        return FinalizeResult(
            stored_entries=stored_entries,
            stored_bytes=stored_bytes,
            stored_sizes=stored_sizes or {},
            stored_timestamps=stored_timestamps or {},
            task_entry_count=len(task_after.entries) if task_after is not None else 0,
            task_total_bytes=task_after.size_bytes if task_after is not None else 0,
            evicted_entries=prune_res.evicted_entries if prune_res is not None else 0,
            evicted_bytes=prune_res.evicted_bytes if prune_res is not None else 0,
            cache_total_entries=total_entries,
            cache_total_bytes=total_bytes,
            cache_pressure=round(pressure, 4),
            cache_prune_ms=prune_res.prune_ms if prune_res is not None else 0.0,
            cache_rotate_ms=rotate_ms,
            cache_serialize_ms=serialize_ms,
            cache_store_ms=store_ms,
        )

    def finalize_request(self, result: PrefillResult) -> FinalizeResult:
        if result.aborted or not result.task_hash:
            return FinalizeResult()

        task_cache = self._tasks.get(result.task_hash)
        if task_cache is None:
            return FinalizeResult()

        if not result.cache_enabled or not result.new_segments:
            self._ctx.kv_clear(False)
            return self._finalize_snapshot(result.task_hash)

        scratch_seqs = [sid for sid in range(self._ctx.n_seq_max) if sid != result.seq_id]
        if not scratch_seqs:
            return self._finalize_snapshot(result.task_hash)

        pending = [
            item
            for item in result.new_segments
            if item[0].content_hash and item[0].content_hash not in task_cache.entries
        ]
        if not pending:
            self._ctx.kv_clear(False)
            return self._finalize_snapshot(result.task_hash)

        t_store_start = time.perf_counter()
        now_wall = self._wall_clock()
        now_mono = self._monotonic_clock()
        rotate_ms = 0.0
        serialize_ms = 0.0
        stored_sizes: dict[str, int] = {}
        stored_timestamps: dict[str, tuple[float, float]] = {}
        stored_items: list[dict[str, Any]] = []
        stored_bytes = 0
        skipped_admission = 0
        skipped_swa = 0
        skipped_oversized = 0

        # Compute bytes currently held by active proven + pinned entries so we can skip
        # serializing unproven one-shot segments when the budget is already full of proven data.
        proven_active_bytes = 0
        if self._pruning.max_bytes > 0:
            for th, t in self._tasks.items():
                for mh, e in t.entries.items():
                    t_idle = max(0, t.request_count - e.last_used_task_req)
                    g_freq = self._ghost_freq.get((th, mh), e.reuse_count + 1)
                    if e.pinned or (t_idle == 0 and (e.reuse_count >= 1 or g_freq >= 2)):
                        proven_active_bytes += e.size_bytes

        scratch_seq = scratch_seqs[0]
        for seg, start_pos, end_pos in pending:
            is_pinned = bool(
                self._pruning.pin_task_root
                and (seg.pinned or seg.content_hash == result.task_hash)
            )
            g_freq = self._ghost_freq.get((result.task_hash, seg.content_hash), 1)
            if (
                self._pruning.max_bytes > 0
                and not is_pinned
                and g_freq <= 1
                and proven_active_bytes >= self._pruning.max_bytes
            ):
                self._ctx.kv_seq_rm(result.seq_id, start_pos, end_pos)
                skipped_admission += 1
                continue

            cached_pre = result.pre_serialized_kv.get(seg.content_hash)
            if cached_pre is not None:
                self._ctx.kv_seq_rm(result.seq_id, start_pos, end_pos)
                kv_bytes = cached_pre
            else:
                self._ctx.kv_seq_rm(scratch_seq, -1, -1)
                self._ctx.kv_seq_cp(result.seq_id, scratch_seq, start_pos, end_pos)
                self._ctx.kv_seq_rm(result.seq_id, start_pos, end_pos)

                if self._n_swa > 0:
                    bounds = self._ctx.kv_seq_bounds(scratch_seq)
                    if bounds.empty or bounds.pos_min != start_pos or bounds.pos_max != end_pos - 1:
                        self._ctx.kv_seq_rm(scratch_seq, -1, -1)
                        skipped_swa += 1
                        continue

                t_ser = time.perf_counter()
                kv_bytes: KvStateData = save_seq_state(
                    self._ctx,
                    scratch_seq,
                    storage=self._storage,
                )
                serialize_ms += (time.perf_counter() - t_ser) * 1000.0
                self._ctx.kv_seq_rm(scratch_seq, -1, -1)

            kv_size = state_size_bytes(kv_bytes)
            if self._pruning.max_bytes > 0 and kv_size > self._pruning.max_bytes:
                release_state(kv_bytes)
                skipped_oversized += 1
                continue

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
            if is_pinned or g_freq >= 2:
                proven_active_bytes += kv_size
            stored_sizes[seg.content_hash] = kv_size
            stored_timestamps[seg.content_hash] = (now_wall, now_wall)
            stored_items.append(
                {
                    "id": f"{result.task_hash}:{seg.content_hash}",
                    "task_hash": result.task_hash,
                    "task_tag": result.task_hash[:12] if result.task_hash else "-",
                    "msg_hash": seg.content_hash,
                    "name": seg.name,
                    "role": seg.role,
                    "n_tokens": len(seg.tokens),
                    "size_bytes": kv_size,
                    "storage": state_storage(kv_bytes),
                    "reuse_count": 0,
                    "pinned": is_pinned,
                    "insert_order": ins_order,
                }
            )
            stored_bytes += kv_size

        if stored_sizes:
            task_cache.last_used_at = now_wall
            task_cache.last_used_mono = now_mono
        self._ctx.kv_clear(False)

        prune_res: PruneResult | None = None
        cfg = self._pruning
        total_entries, total_bytes = self._total_cache_usage()
        over_bytes = cfg.max_bytes > 0 and total_bytes > cfg.max_bytes
        over_entries = cfg.max_entries > 0 and total_entries > cfg.max_entries
        if over_bytes or over_entries:
            # When other tasks have live entries in cache, only protect proven
            # (reused/returning) segments from the current request so unproven
            # one-shot bursts cannot evict another task's active working set.
            has_other_live_tasks = any(
                th != result.task_hash
                and any(
                    max(0, t.request_count - e.last_used_task_req) == 0
                    for e in t.entries.values()
                )
                for th, t in self._tasks.items()
            )
            protected_keys = {
                (result.task_hash, s.msg_hash)
                for s in result.segments
                if s.msg_hash
                and (
                    not has_other_live_tasks
                    or self._ghost_freq.get((result.task_hash, s.msg_hash), 1) >= 2
                )
            }
            hard_bytes = cfg.max_bytes if cfg.max_bytes > 0 else None
            soft_bytes = (
                int(hard_bytes * cfg.target_ratio) if hard_bytes is not None else None
            )
            hard_entries = cfg.max_entries if cfg.max_entries > 0 else None
            soft_entries = (
                max(1, int(hard_entries * cfg.target_ratio))
                if hard_entries is not None
                else None
            )
            prune_res = self._prune_internal(
                soft_bytes=soft_bytes,
                hard_bytes=hard_bytes,
                soft_entries=soft_entries,
                hard_entries=hard_entries,
                protected_keys=protected_keys,
                include_pinned=False,
                now_mono=now_mono,
            )

        store_ms = (time.perf_counter() - t_store_start) * 1000.0
        fin_res = self._finalize_snapshot(
            result.task_hash,
            stored_entries=len(stored_sizes),
            stored_bytes=stored_bytes,
            stored_sizes=stored_sizes,
            stored_timestamps=stored_timestamps,
            prune_res=prune_res,
            rotate_ms=rotate_ms,
            serialize_ms=serialize_ms,
            store_ms=store_ms,
        )
        if logger.isEnabledFor(logging.INFO):
            mib = 1024.0 * 1024.0
            max_mib_str = f"/{cfg.max_bytes / mib:.1f}MiB" if cfg.max_bytes > 0 else ""
            logger.info(
                "[cache task=%s] admit stored=%d (+%.2fMiB) skipped(admit=%d swa=%d size=%d) "
                "evicted=%d (-%.2fMiB) | total=%d entries %.2fMiB%s (pressure=%.3f) "
                "store=%.1fms prune=%.1fms",
                result.task_hash[:12] if result.task_hash else "-",
                fin_res.stored_entries,
                fin_res.stored_bytes / mib,
                skipped_admission,
                skipped_swa,
                skipped_oversized,
                fin_res.evicted_entries,
                fin_res.evicted_bytes / mib,
                fin_res.cache_total_entries,
                fin_res.cache_total_bytes / mib,
                max_mib_str,
                fin_res.cache_pressure,
                store_ms,
                fin_res.cache_prune_ms,
                extra={
                    "covas_event": {
                        "type": "cache_admit",
                        "mode": "rerope",
                        "task_hash": result.task_hash,
                        "task_tag": result.task_hash[:12] if result.task_hash else "-",
                        "stored_entries": fin_res.stored_entries,
                        "stored_bytes": fin_res.stored_bytes,
                        "skipped_admission": skipped_admission,
                        "skipped_swa": skipped_swa,
                        "skipped_oversized": skipped_oversized,
                        "evicted_entries": fin_res.evicted_entries,
                        "evicted_bytes": fin_res.evicted_bytes,
                        "evicted_ids": prune_res.evicted_ids if prune_res is not None else [],
                        "stored_items": stored_items,
                        "total_entries": fin_res.cache_total_entries,
                        "total_bytes": fin_res.cache_total_bytes,
                        "max_bytes": cfg.max_bytes,
                        "pressure": round(fin_res.cache_pressure, 4),
                        "store_ms": round(store_ms, 2),
                        "prune_ms": round(fin_res.cache_prune_ms, 2),
                    }
                },
            )
        return fin_res

    def clear(self, seq_id: int | None = None, task_hash: str | None = None) -> None:
        if task_hash is not None:
            removed_task = self._tasks.pop(task_hash, None)
            if removed_task is not None:
                for entry in removed_task.entries.values():
                    entry.release()
            for k in [k for k in self._ghost_freq if k[0] == task_hash]:
                self._ghost_freq.pop(k, None)
            return
        if seq_id is not None:
            self._validate_seq_id(seq_id)
            self._ctx.kv_seq_rm(seq_id, -1, -1)
            return
        self._ctx.kv_clear(False)
        for task in self._tasks.values():
            for entry in task.entries.values():
                entry.release()
        self._tasks.clear()
        self._ghost_freq.clear()

    def stats(self) -> dict[str, Any]:
        now_mono = self._monotonic_clock()
        total_entries, total_bytes = self._total_cache_usage()
        pressure = self._pressure_for(
            total_entries,
            total_bytes,
            self._pruning.max_bytes,
            self._pruning.max_entries,
        )
        hit_ratio = (
            self._total_cached_tokens / self._total_prompt_tokens
            if self._total_prompt_tokens > 0
            else 0.0
        )

        tasks_out: dict[str, Any] = {}
        blocks_raw: list[tuple[int, float, dict[str, Any]]] = []
        for thash, task in self._tasks.items():
            t_tag = thash[:12] if thash else "-"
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
            tasks_out[thash] = {
                "task_hash": thash,
                "request_count": task.request_count,
                "entry_count": len(task.entries),
                "size_bytes": task.size_bytes,
                "total_prompt_tokens": task.total_prompt_tokens,
                "total_cached_tokens": task.total_cached_tokens,
                "first_inserted_at": task.first_inserted_at,
                "last_used_at": task.last_used_at,
                "evicted_entries": task.evicted_entries,
                "evicted_bytes": task.evicted_bytes,
                "entries": [
                    {
                        "msg_hash": entry.msg_hash,
                        "name": entry.name,
                        "role": entry.role,
                        "n_tokens": entry.n_tokens,
                        "base_pos": entry.base_pos,
                        "size_bytes": entry.size_bytes,
                        "storage": entry.storage,
                        "reuse_count": entry.reuse_count,
                        "first_inserted_at": entry.first_inserted_at,
                        "last_used_at": entry.last_used_at,
                        "insert_order": entry.insert_order,
                        "age_seconds": round(max(0.0, now_mono - entry.first_inserted_mono), 6),
                        "idle_seconds": round(max(0.0, now_mono - entry.last_used_mono), 6),
                        "retention_score": round(
                            self.entry_retention_score(
                                entry,
                                now_mono=now_mono,
                                access_seq=self._access_seq,
                            ),
                            6,
                        ),
                        "pinned": entry.pinned,
                    }
                    for entry in task.entries.values()
                ],
            }

        blocks_raw.sort(key=lambda item: (item[0], item[1]))
        blocks_out = [item[2] for item in blocks_raw]
        total_ram_bytes = sum(
            entry.ram_bytes for task in self._tasks.values() for entry in task.entries.values()
        )
        total_vram_bytes = sum(
            entry.vram_bytes for task in self._tasks.values() for entry in task.entries.values()
        )

        return {
            "mode": "rerope",
            "storage": self._storage,
            "ram_bytes": total_ram_bytes,
            "vram_bytes": total_vram_bytes,
            "n_ctx": self._ctx.n_ctx,
            "n_ctx_seq": self._ctx.n_ctx_seq,
            "n_seq_max": self._ctx.n_seq_max,
            "kv_unified": self._ctx.kv_unified,
            "memory_can_shift": self._ctx.memory_can_shift(),
            "max_tokens_per_chunk": self._max_tokens_per_chunk,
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
            "policy": {
                "recency_weight": self._pruning.recency_weight,
                "frequency_weight": self._pruning.frequency_weight,
                "recency_half_life_seconds": self._pruning.recency_half_life_seconds,
                "recency_half_life_requests": self._pruning.recency_half_life_requests,
                "min_age_seconds": self._pruning.min_age_seconds,
                "pin_task_root": self._pruning.pin_task_root,
            },
            "blocks": blocks_out,
            "tasks": tasks_out,
        }
