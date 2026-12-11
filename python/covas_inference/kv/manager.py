from __future__ import annotations

import array
import hashlib
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from covas_inference import _native
from covas_inference.kv.types import (
    CachePruningConfig,
    CacheStorage,
    FinalizeResult,
    KvPlan,
    KvSlotState,
    PrefillResult,
    PrefixSnapshotEntry,
    PruneResult,
    SegmentCacheEvent,
    SlotCheckpoint,
    load_seq_state,
    save_seq_state,
    state_size_bytes,
)
from covas_inference.prompt.types import CompiledPrompt

logger = logging.getLogger(__name__)


def _longest_common_prefix(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    for idx in range(limit):
        if a[idx] != b[idx]:
            return idx
    return limit


def _hash_tokens(tokens: list[int]) -> str:
    buf = array.array("i", tokens)
    return hashlib.sha256(buf.tobytes()).hexdigest()


@runtime_checkable
class KvCacheManager(Protocol):
    """Protocol for custom KV cache planning, prefill, post-request caching, and inspection."""

    def prefill(
        self,
        prompt: CompiledPrompt,
        seq_id: int = 0,
        use_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> PrefillResult: ...

    def commit_tokens(self, seq_id: int, new_tokens: list[int]) -> None: ...

    def finalize_request(self, result: PrefillResult) -> FinalizeResult: ...

    def prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str | None = None,
    ) -> PruneResult: ...

    def clear(self, seq_id: int | None = None, task_hash: str | None = None) -> None: ...

    def stats(self) -> dict[str, Any]: ...


class PrefixKvCacheManager:
    """Longest-common-prefix KV cache manager with SWA & recurrent checkpoint/snapshot support.

    Supports three complementary caching tiers:
    1. Live in-VRAM sequence prefix reuse (with SWA-window and recurrent-state validity checks).
    2. Lightweight per-slot partial-state checkpoints (`STATE_SEQ_FLAG_PARTIAL_ONLY`) for
       SWA (`swa_full=False`), recurrent, and hybrid architectures so rollbacks and regenerations
       never trigger full prompt re-prefill.
    3. Budget-managed RAM full-state prefix snapshots (`STATE_SEQ_FLAG_NONE`) keyed by prefix
       token hash, enabling fast switching across tasks, tool modes, or cleared slots.
    """

    def __init__(
        self,
        ctx: _native.Context,
        pruning: CachePruningConfig | None = None,
        *,
        storage: CacheStorage = "ram",
        enable_checkpoints: bool = True,
        max_slot_checkpoints: int = 8,
        enable_prefix_snapshots: bool = True,
        snapshot_last_cacheable: bool = False,
        wall_clock: Callable[[], float] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        if storage not in ("ram", "vram"):
            raise ValueError(f"storage must be 'ram' or 'vram', got {storage!r}")
        if max_slot_checkpoints < 0:
            raise ValueError("max_slot_checkpoints must be >= 0")

        self._ctx = ctx
        self._pruning = pruning or CachePruningConfig()
        self._storage: CacheStorage = storage
        self._enable_checkpoints = enable_checkpoints and max_slot_checkpoints > 0
        self._max_slot_checkpoints = max_slot_checkpoints
        self._enable_prefix_snapshots = enable_prefix_snapshots
        self._snapshot_last_cacheable = snapshot_last_cacheable
        self._wall_clock = wall_clock or time.time
        self._monotonic_clock = monotonic_clock or time.monotonic

        model_info = ctx.model.info()
        self._is_recurrent = bool(getattr(model_info, "is_recurrent", False))
        self._is_hybrid = bool(getattr(model_info, "is_hybrid", False))
        self._n_swa = int(getattr(model_info, "n_swa", 0) or 0)
        self._swa_full = bool(getattr(ctx, "swa_full", True))

        self._has_recurrent_state = self._is_recurrent or self._is_hybrid
        self._has_partial_swa = self._n_swa > 0 and not self._swa_full
        self._needs_partial_checkpoints = self._has_recurrent_state or self._has_partial_swa

        self._slots: dict[int, KvSlotState] = {}
        self._snapshots: dict[str, PrefixSnapshotEntry] = {}

        self._total_prompt_tokens = 0
        self._total_cached_tokens = 0
        self._requests_prepared = 0
        self._access_seq = 0
        self._checkpoints_captured = 0
        self._checkpoints_restored = 0
        self._snapshots_stored = 0
        self._snapshots_restored = 0
        self._total_evicted_entries = 0
        self._total_evicted_bytes = 0
        self._prune_count = 0

        # Transient per-request capture stats handed off from prefill() to finalize_request().
        self._pending_finalize: dict[
            int, tuple[int, int, dict[str, int], dict[str, tuple[float, float]], float]
        ] = {}

    def _validate_seq_id(self, seq_id: int) -> None:
        if seq_id < 0 or seq_id >= self._ctx.n_seq_max:
            raise ValueError(f"seq_id {seq_id} out of range [0, {self._ctx.n_seq_max})")

    def _get_or_create_slot(self, seq_id: int) -> KvSlotState:
        self._validate_seq_id(seq_id)
        slot = self._slots.get(seq_id)
        if slot is None:
            now = self._wall_clock()
            slot = KvSlotState(seq_id=seq_id, first_inserted_at=now, last_used_at=now)
            self._slots[seq_id] = slot
        return slot

    def _touch_slot(self, slot: KvSlotState) -> None:
        now = self._wall_clock()
        if slot.first_inserted_at == 0.0:
            slot.first_inserted_at = now
        slot.last_used_at = now

    def _is_swa_window_valid(self, pos_min: int, target_pos: int) -> bool:
        """Return True if KV starting at `pos_min` covers the SWA window for `target_pos`."""
        if target_pos <= 0:
            return True
        if not self._has_partial_swa:
            return pos_min == 0
        required_min = max(0, target_pos - self._n_swa + 1)
        return pos_min <= required_min

    def _find_best_slot_checkpoint(
        self,
        slot: KvSlotState,
        max_tokens: int,
    ) -> SlotCheckpoint | None:
        if max_tokens <= 0 or not slot.checkpoints:
            return None
        best: SlotCheckpoint | None = None
        for ckpt in slot.checkpoints:
            if ckpt.n_tokens <= 0 or ckpt.n_tokens > max_tokens:
                continue
            if (
                self._has_partial_swa
                and not self._has_recurrent_state
                and not self._is_swa_window_valid(ckpt.pos_min, ckpt.n_tokens)
            ):
                continue
            if best is None or ckpt.n_tokens > best.n_tokens:
                best = ckpt
        return best

    def _find_best_prefix_snapshot(
        self,
        tokens: list[int],
        max_tokens: int,
    ) -> PrefixSnapshotEntry | None:
        if max_tokens <= 0 or not self._snapshots:
            return None
        best: PrefixSnapshotEntry | None = None
        for snap in self._snapshots.values():
            n_tok = snap.n_tokens
            if n_tok <= 0 or n_tok > max_tokens:
                continue
            if best is not None and n_tok <= best.n_tokens:
                continue
            if tokens[:n_tok] == snap.tokens:
                best = snap
        return best

    def _restore_slot_checkpoint(self, slot: KvSlotState, ckpt: SlotCheckpoint) -> bool:
        try:
            load_seq_state(self._ctx, slot.seq_id, ckpt.state_bytes, flags=ckpt.flags)
        except Exception:
            return False

        # Trim full-attention KV layers past the checkpoint position (no-op on recurrent/SWA
        # because their state was just restored to ckpt.n_tokens - 1).
        if not self._ctx.kv_seq_rm(slot.seq_id, ckpt.n_tokens, -1):
            return False

        slot.tokens = slot.tokens[: ckpt.n_tokens]
        kept: list[SlotCheckpoint] = []
        for c in slot.checkpoints:
            if c.n_tokens <= ckpt.n_tokens:
                kept.append(c)
            else:
                c.release()
        slot.checkpoints = kept
        self._checkpoints_restored += 1
        return True

    def _restore_prefix_snapshot(
        self,
        slot: KvSlotState,
        snap: PrefixSnapshotEntry,
    ) -> bool:
        self._ctx.kv_seq_rm(slot.seq_id, -1, -1)
        try:
            load_seq_state(
                self._ctx,
                slot.seq_id,
                snap.state_bytes,
                flags=_native.STATE_SEQ_FLAG_NONE,
            )
        except Exception:
            self._ctx.kv_seq_rm(slot.seq_id, -1, -1)
            slot.tokens.clear()
            for c in slot.checkpoints:
                c.release()
            slot.checkpoints.clear()
            return False

        now = self._wall_clock()
        mono = self._monotonic_clock()
        self._access_seq += 1
        snap.reuse_count += 1
        snap.last_used_at = now
        snap.last_used_mono = mono
        snap.last_used_seq = self._access_seq

        slot.tokens = list(snap.tokens)
        slot.checkpoints.clear()
        self._snapshots_restored += 1
        return True

    def capture_checkpoint(self, seq_id: int, *, pinned: bool = False) -> SlotCheckpoint | None:
        """Capture an in-slot partial checkpoint (`STATE_SEQ_FLAG_PARTIAL_ONLY`) if applicable."""
        if not self._enable_checkpoints or not self._needs_partial_checkpoints:
            return None
        slot = self._get_or_create_slot(seq_id)
        if not slot.tokens:
            return None
        bounds = self._ctx.kv_seq_bounds(seq_id)
        if bounds.empty:
            return None

        n_tokens = len(slot.tokens)
        # Skip if we already have an identical-length checkpoint for this slot.
        for existing in slot.checkpoints:
            if existing.n_tokens == n_tokens:
                if pinned:
                    existing.pinned = True
                return existing

        state_bytes = save_seq_state(
            self._ctx,
            seq_id,
            flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
            storage=self._storage,
        )
        if state_size_bytes(state_bytes) == 0:
            return None

        ckpt = SlotCheckpoint(
            n_tokens=n_tokens,
            pos_min=bounds.pos_min,
            pos_max=bounds.pos_max,
            state_bytes=state_bytes,
            flags=_native.STATE_SEQ_FLAG_PARTIAL_ONLY,
            created_at=self._wall_clock(),
            pinned=pinned,
        )
        slot.checkpoints.append(ckpt)
        slot.checkpoints.sort(key=lambda c: c.n_tokens)
        self._trim_slot_checkpoints(slot)
        self._checkpoints_captured += 1
        return ckpt

    def _trim_slot_checkpoints(self, slot: KvSlotState) -> None:
        limit = self._max_slot_checkpoints
        if limit <= 0:
            slot.checkpoints.clear()
            return
        while len(slot.checkpoints) > limit:
            # Prefer dropping the oldest non-pinned checkpoint; keep pinned and newest checkpoints.
            drop_idx = next(
                (idx for idx, ckpt in enumerate(slot.checkpoints) if not ckpt.pinned),
                0,
            )
            dropped = slot.checkpoints.pop(drop_idx)
            dropped.release()

    def capture_prefix_snapshot(
        self,
        seq_id: int,
        *,
        task_hash: str = "",
        label: str = "prefix",
        pinned: bool = False,
    ) -> PrefixSnapshotEntry | None:
        """Capture a full-state RAM prefix snapshot (`STATE_SEQ_FLAG_NONE`) of `seq_id`."""
        if not self._enable_prefix_snapshots:
            return None
        slot = self._get_or_create_slot(seq_id)
        if not slot.tokens:
            return None
        bounds = self._ctx.kv_seq_bounds(seq_id)
        if bounds.empty:
            return None

        prefix_hash = _hash_tokens(slot.tokens)
        now = self._wall_clock()
        mono = self._monotonic_clock()
        self._access_seq += 1

        existing = self._snapshots.get(prefix_hash)
        if existing is not None:
            existing.last_used_at = now
            existing.last_used_mono = mono
            existing.last_used_seq = self._access_seq
            if pinned and self._pruning.pin_task_root:
                existing.pinned = True
            return existing

        state_bytes = save_seq_state(
            self._ctx,
            seq_id,
            flags=_native.STATE_SEQ_FLAG_NONE,
            storage=self._storage,
        )
        if state_size_bytes(state_bytes) == 0:
            return None

        entry = PrefixSnapshotEntry(
            prefix_hash=prefix_hash,
            task_hash=task_hash,
            label=label,
            tokens=list(slot.tokens),
            state_bytes=state_bytes,
            pos_min=bounds.pos_min,
            pos_max=bounds.pos_max,
            reuse_count=0,
            first_inserted_at=now,
            last_used_at=now,
            first_inserted_mono=mono,
            last_used_mono=mono,
            first_inserted_seq=self._access_seq,
            last_used_seq=self._access_seq,
            pinned=bool(pinned and self._pruning.pin_task_root),
        )
        self._snapshots[prefix_hash] = entry
        self._snapshots_stored += 1
        return entry

    def _total_snapshot_usage(self) -> tuple[int, int]:
        total_entries = len(self._snapshots)
        total_bytes = sum(entry.size_bytes for entry in self._snapshots.values())
        return total_entries, total_bytes

    def _pressure_for(self, total_entries: int, total_bytes: int) -> float:
        ratios: list[float] = []
        if self._pruning.max_bytes > 0:
            ratios.append(total_bytes / self._pruning.max_bytes)
        if self._pruning.max_entries > 0:
            ratios.append(total_entries / self._pruning.max_entries)
        return max(ratios) if ratios else 0.0

    def cache_pressure(self) -> float:
        total_entries, total_bytes = self._total_snapshot_usage()
        return self._pressure_for(total_entries, total_bytes)

    def _snapshot_retention_score(self, entry: PrefixSnapshotEntry, now_mono: float) -> float:
        cfg = self._pruning
        idle_s = max(0.0, now_mono - entry.last_used_mono)
        idle_reqs = max(0, self._access_seq - entry.last_used_seq)

        time_recency = (
            math.pow(0.5, idle_s / cfg.recency_half_life_seconds)
            if cfg.recency_half_life_seconds > 0.0
            else 1.0
        )
        req_recency = (
            math.pow(0.5, idle_reqs / cfg.recency_half_life_requests)
            if cfg.recency_half_life_requests > 0
            else 1.0
        )
        recency = 0.5 * (time_recency + req_recency)

        age_s = max(1.0, now_mono - entry.first_inserted_mono)
        hits_per_min = entry.reuse_count / (age_s / 60.0)
        freq_score = math.log1p(entry.reuse_count) + 0.5 * math.log1p(hits_per_min)

        return cfg.recency_weight * recency + cfg.frequency_weight * freq_score

    def _prune_snapshots(
        self,
        *,
        hard_bytes: int | None = None,
        hard_entries: int | None = None,
        soft_bytes: int | None = None,
        soft_entries: int | None = None,
        task_hash: str | None = None,
        respect_min_age: bool = True,
    ) -> PruneResult:
        t0 = time.perf_counter()
        cur_entries, cur_bytes = self._total_snapshot_usage()
        pressure_before = self._pressure_for(cur_entries, cur_bytes)

        if hard_bytes is None and hard_entries is None:
            return PruneResult(
                remaining_entries=cur_entries,
                remaining_bytes=cur_bytes,
                pressure_before=pressure_before,
                pressure_after=pressure_before,
                prune_ms=(time.perf_counter() - t0) * 1000.0,
            )

        def _over_limit(e: int, b: int, lim_e: int | None, lim_b: int | None) -> bool:
            if lim_b is not None and lim_b >= 0 and b > lim_b:
                return True
            return bool(lim_e is not None and lim_e >= 0 and e > lim_e)

        if not _over_limit(cur_entries, cur_bytes, hard_entries, hard_bytes):
            return PruneResult(
                remaining_entries=cur_entries,
                remaining_bytes=cur_bytes,
                pressure_before=pressure_before,
                pressure_after=pressure_before,
                prune_ms=(time.perf_counter() - t0) * 1000.0,
            )

        target_e = soft_entries if soft_entries is not None else hard_entries
        target_b = soft_bytes if soft_bytes is not None else hard_bytes

        now_mono = self._monotonic_clock()
        candidates = [
            entry
            for entry in self._snapshots.values()
            if (task_hash is None or entry.task_hash == task_hash) and not entry.pinned
        ]
        candidates.sort(
            key=lambda e: (
                self._snapshot_retention_score(e, now_mono),
                e.last_used_seq,
                e.last_used_mono,
                e.prefix_hash,
            )
        )

        evicted_hashes: list[str] = []
        evicted_bytes = 0

        for entry in candidates:
            if not _over_limit(cur_entries, cur_bytes, target_e, target_b):
                break
            if respect_min_age and self._pruning.min_age_seconds > 0.0:
                age_s = max(0.0, now_mono - entry.first_inserted_mono)
                if age_s < self._pruning.min_age_seconds and not _over_limit(
                    cur_entries, cur_bytes, hard_entries, hard_bytes
                ):
                    continue
            removed = self._snapshots.pop(entry.prefix_hash, None)
            if removed is None:
                continue
            rem_bytes = removed.size_bytes
            removed.release()
            cur_entries -= 1
            cur_bytes -= rem_bytes
            evicted_bytes += rem_bytes
            evicted_hashes.append(removed.prefix_hash)

        if evicted_hashes:
            self._total_evicted_entries += len(evicted_hashes)
            self._total_evicted_bytes += evicted_bytes
            self._prune_count += 1

        pressure_after = self._pressure_for(cur_entries, cur_bytes)
        return PruneResult(
            evicted_entries=len(evicted_hashes),
            evicted_bytes=evicted_bytes,
            evicted_hashes=evicted_hashes,
            remaining_entries=cur_entries,
            remaining_bytes=cur_bytes,
            pressure_before=pressure_before,
            pressure_after=pressure_after,
            prune_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def prepare(
        self,
        prompt: CompiledPrompt,
        seq_id: int = 0,
        use_cache: bool = True,
    ) -> KvPlan:
        tokens = prompt.tokens
        if not tokens:
            raise ValueError("Prompt must tokenize to at least 1 token")

        n_ctx_seq = self._ctx.n_ctx_seq
        if len(tokens) > n_ctx_seq:
            raise ValueError(
                f"Prompt length ({len(tokens)} tokens) exceeds context n_ctx_seq ({n_ctx_seq})"
            )

        slot = self._get_or_create_slot(seq_id)
        bounds = self._ctx.kv_seq_bounds(seq_id)
        prev_len = len(slot.tokens)
        max_reusable = len(tokens) - 1  # Always decode >= 1 token so logits are populated.

        common = 0
        checkpoint_restored = False
        snapshot_restored = False
        restore_ms = 0.0

        if not use_cache:
            if not bounds.empty:
                self._ctx.kv_seq_rm(seq_id, -1, -1)
            slot.tokens.clear()
            slot.checkpoints.clear()
        else:
            # 1. Inspect live slot state.
            live_valid = not bounds.empty and bounds.pos_max >= 0 and bool(slot.tokens)
            if live_valid:
                valid_kv_len = max(0, bounds.pos_max + 1)
                if valid_kv_len < len(slot.tokens):
                    slot.tokens = slot.tokens[:valid_kv_len]
                    slot.checkpoints = [
                        c for c in slot.checkpoints if c.n_tokens <= valid_kv_len
                    ]

            lcp = _longest_common_prefix(slot.tokens, tokens) if live_valid else 0
            target_common = min(lcp, max_reusable)

            # Check if live slot can directly serve `target_common` without checkpoint restore.
            direct_ok = False
            if live_valid and target_common > 0:
                if self._has_recurrent_state:
                    # Recurrent/hybrid: pure append (target_common == len(slot.tokens)) is always
                    # valid; rollback requires kv_seq_rm to succeed (e.g. ubatch rollback buffer).
                    if target_common == len(slot.tokens):
                        direct_ok = True
                elif self._has_partial_swa:
                    # SWA with swa_full=False: valid iff SWA window covers target_common.
                    direct_ok = self._is_swa_window_valid(bounds.pos_min, target_common)
                else:
                    direct_ok = bounds.pos_min == 0

            # Best RAM full-state prefix snapshot matching this prompt.
            best_snap = (
                self._find_best_prefix_snapshot(tokens, max_reusable)
                if self._enable_prefix_snapshots
                else None
            )

            # If direct live reuse is possible and no RAM snapshot is strictly longer, use slot.
            used_direct = False
            if direct_ok and (best_snap is None or best_snap.n_tokens <= target_common):
                if target_common < len(slot.tokens):
                    if self._ctx.kv_seq_rm(seq_id, target_common, -1):
                        slot.tokens = slot.tokens[:target_common]
                        slot.checkpoints = [
                            c for c in slot.checkpoints if c.n_tokens <= target_common
                        ]
                        common = target_common
                        used_direct = True
                else:
                    common = target_common
                    used_direct = True

            # On recurrent/hybrid rollback (target_common < len(slot.tokens)), also try native
            # kv_seq_rm first (succeeds when within llama_memory_recurrent's rollback buffer).
            if (
                not used_direct
                and live_valid
                and target_common > 0
                and self._has_recurrent_state
                and target_common < len(slot.tokens)
                and (best_snap is None or best_snap.n_tokens <= target_common)
                and self._ctx.kv_seq_rm(seq_id, target_common, -1)
            ):
                slot.tokens = slot.tokens[:target_common]
                slot.checkpoints = [c for c in slot.checkpoints if c.n_tokens <= target_common]
                common = target_common
                used_direct = True

            # Otherwise, pick the best recovery between in-slot partial checkpoint and RAM snapshot.
            if not used_direct:
                best_ckpt = (
                    self._find_best_slot_checkpoint(slot, target_common)
                    if (live_valid and self._enable_checkpoints and target_common > 0)
                    else None
                )
                ckpt_len = best_ckpt.n_tokens if best_ckpt is not None else 0
                snap_len = best_snap.n_tokens if best_snap is not None else 0

                t_restore = time.perf_counter()
                if best_snap is not None and snap_len > ckpt_len:
                    if self._restore_prefix_snapshot(slot, best_snap):
                        common = best_snap.n_tokens
                        snapshot_restored = True
                        restore_ms = (time.perf_counter() - t_restore) * 1000.0
                elif best_ckpt is not None and ckpt_len > 0:
                    if self._restore_slot_checkpoint(slot, best_ckpt):
                        common = best_ckpt.n_tokens
                        checkpoint_restored = True
                        restore_ms = (time.perf_counter() - t_restore) * 1000.0
                    elif best_snap is not None and self._restore_prefix_snapshot(slot, best_snap):
                        common = best_snap.n_tokens
                        snapshot_restored = True
                        restore_ms = (time.perf_counter() - t_restore) * 1000.0

                if common == 0:
                    if not bounds.empty:
                        self._ctx.kv_seq_rm(seq_id, -1, -1)
                    slot.tokens.clear()
                    slot.checkpoints.clear()

        evicted = max(0, prev_len - common)
        tokens_to_decode = list(tokens[common:])
        self._touch_slot(slot)

        self._requests_prepared += 1
        self._total_prompt_tokens += len(tokens)
        self._total_cached_tokens += common

        return KvPlan(
            seq_id=seq_id,
            matched_prefix_tokens=common,
            tokens_to_decode=tokens_to_decode,
            start_pos=common,
            evicted_tokens=evicted,
            cached_tokens=common,
            checkpoint_restored=checkpoint_restored,
            snapshot_restored=snapshot_restored,
            restore_ms=restore_ms,
        )

    def _plan_capture_boundaries(
        self,
        prompt: CompiledPrompt,
        start_pos: int,
    ) -> list[tuple[int, str, bool, bool, bool]]:
        """Return sorted list of `(end_pos, label, pinned, capture_partial, capture_snapshot)`.

        Boundaries are strictly > `start_pos` and <= `len(prompt.tokens)`.
        """
        total_len = len(prompt.tokens)
        if not prompt.segments:
            return [
                (
                    total_len,
                    "prompt_end",
                    False,
                    self._enable_checkpoints and self._needs_partial_checkpoints,
                    self._enable_prefix_snapshots and self._snapshot_last_cacheable,
                )
            ]

        boundaries: dict[int, tuple[str, bool, bool, bool]] = {}
        pos = 0
        pinned_end = 0
        in_pinned_prefix = True
        cacheable_ends: list[tuple[int, str]] = []

        for seg in prompt.segments:
            pos += len(seg.tokens)
            if in_pinned_prefix and seg.pinned and seg.cacheable:
                pinned_end = pos
            else:
                in_pinned_prefix = False
            if seg.cacheable and pos < total_len:
                cacheable_ends.append((pos, seg.name or seg.role or "segment"))

        # 1. Pinned prefix boundary (e.g. system prompt / tools): partial + full snapshot.
        if pinned_end > start_pos and pinned_end < total_len:
            cap_partial = self._enable_checkpoints and self._needs_partial_checkpoints
            cap_snap = self._enable_prefix_snapshots
            if cap_partial or cap_snap:
                boundaries[pinned_end] = ("pinned_prefix", True, cap_partial, cap_snap)

        # 2. Last cacheable segment boundary (right before generation prompt):
        #    partial checkpoint for SWA/recurrent rollback; full snapshot only if opted in.
        if cacheable_ends:
            last_pos, last_label = cacheable_ends[-1]
            if last_pos > start_pos and last_pos < total_len and last_pos not in boundaries:
                cap_partial = self._enable_checkpoints and self._needs_partial_checkpoints
                cap_snap = self._enable_prefix_snapshots and self._snapshot_last_cacheable
                if cap_partial or cap_snap:
                    boundaries[last_pos] = (last_label, False, cap_partial, cap_snap)

        # 3. End of prompt (always decoded; capture partial checkpoint for next-turn rollback).
        if total_len > start_pos and total_len not in boundaries:
            boundaries[total_len] = (
                "prompt_end",
                False,
                self._enable_checkpoints and self._needs_partial_checkpoints,
                False,
            )

        return [
            (end_pos, lbl, pinned, cap_partial, cap_snap)
            for end_pos, (lbl, pinned, cap_partial, cap_snap) in sorted(boundaries.items())
        ]

    def prefill(
        self,
        prompt: CompiledPrompt,
        seq_id: int = 0,
        use_cache: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> PrefillResult:
        t_start = time.perf_counter()
        plan = self.prepare(prompt, seq_id=seq_id, use_cache=use_cache)
        if cancel_event is not None and cancel_event.is_set():
            return PrefillResult(
                seq_id=seq_id,
                prompt_tokens=len(prompt.tokens),
                cached_tokens=plan.cached_tokens,
                decoded_tokens=0,
                task_hash=prompt.task_hash,
                mode="prefix",
                cache_enabled=use_cache,
                aborted=True,
                cache_restore_ms=plan.restore_ms,
                prefill_total_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        total_len = len(prompt.tokens)
        tokens = prompt.tokens
        task_tag = prompt.task_hash[:12] if prompt.task_hash else "-"
        total_to_decode = len(plan.tokens_to_decode)
        if logger.isEnabledFor(logging.INFO):
            hit_via = (
                "snapshot"
                if plan.snapshot_restored
                else ("checkpoint" if plan.checkpoint_restored else "live_prefix")
            )
            hit_pct = (plan.cached_tokens / total_len * 100.0) if total_len else 0.0
            prefix_segs: list[dict[str, Any]] = []
            if plan.cached_tokens > 0:
                prefix_segs.append(
                    {
                        "index": 0,
                        "id": f"prefix:{hit_via}",
                        "msg_hash": "",
                        "name": hit_via,
                        "role": "prefix",
                        "n_tokens": plan.cached_tokens,
                        "start_pos": 0,
                        "end_pos": plan.cached_tokens,
                        "status": "hit",
                        "base_pos": 0,
                        "shift": 0,
                        "reuse_count": 1,
                        "pinned": False,
                    }
                )
            if total_to_decode > 0:
                prefix_segs.append(
                    {
                        "index": len(prefix_segs),
                        "id": f"suffix:{prompt.task_hash[:12]}",
                        "msg_hash": "",
                        "name": "suffix" if plan.cached_tokens > 0 else "prompt",
                        "role": "user",
                        "n_tokens": total_to_decode,
                        "start_pos": plan.start_pos,
                        "end_pos": total_len,
                        "status": "miss" if use_cache else "uncacheable",
                        "base_pos": plan.start_pos,
                        "shift": 0,
                        "reuse_count": 0,
                        "pinned": False,
                    }
                )
            logger.info(
                "[kv task=%s] prefix plan prompt=%d tok cached=%d (%.1f%% via %s) "
                "remaining_pp=%d tok",
                task_tag,
                total_len,
                plan.cached_tokens,
                hit_pct,
                hit_via,
                total_to_decode,
                extra={
                    "covas_event": {
                        "type": "kv_plan",
                        "mode": "prefix",
                        "task_hash": prompt.task_hash,
                        "task_tag": task_tag,
                        "prompt_tokens": total_len,
                        "cached_tokens": plan.cached_tokens,
                        "remaining_pp": total_to_decode,
                        "hit_pct": round(hit_pct, 2),
                        "hits": 1 if plan.cached_tokens > 0 else 0,
                        "misses": 1 if (use_cache and total_to_decode > 0) else 0,
                        "hit_via": hit_via,
                        "segments": prefix_segs,
                    }
                },
            )

        boundaries = (
            self._plan_capture_boundaries(prompt, plan.start_pos)
            if use_cache and (self._needs_partial_checkpoints or self._enable_prefix_snapshots)
            else [(total_len, "prompt_end", False, False, False)]
        )
        if not boundaries or boundaries[-1][0] != total_len:
            boundaries.append((total_len, "prompt_end", False, False, False))

        cur_pos = plan.start_pos
        decode_ms = 0.0
        serialize_ms = 0.0
        stored_entries = 0
        stored_bytes = 0
        stored_sizes: dict[str, int] = {}
        stored_timestamps: dict[str, tuple[float, float]] = {}
        step_size = max(1, int(getattr(self._ctx, "n_batch", total_len) or total_len))

        for end_pos, label, pinned, cap_partial, cap_snap in boundaries:
            if end_pos <= cur_pos:
                continue
            chunk = tokens[cur_pos:end_pos]
            is_final = end_pos == total_len

            c_off = 0
            c_len = len(chunk)
            while c_off < c_len:
                c_end = min(c_len, c_off + step_size)
                sub = chunk[c_off:c_end]
                t_dec = time.perf_counter()
                rc = self._ctx.decode_tokens(
                    sub,
                    cur_pos + c_off,
                    seq_id=seq_id,
                    output_last_logits=is_final and (c_end == c_len),
                )
                sub_ms = (time.perf_counter() - t_dec) * 1000.0
                decode_ms += sub_ms

                if rc == 2 or (cancel_event is not None and cancel_event.is_set()):
                    return PrefillResult(
                        seq_id=seq_id,
                        prompt_tokens=total_len,
                        cached_tokens=plan.cached_tokens,
                        decoded_tokens=(cur_pos + c_off) - plan.start_pos,
                        task_hash=prompt.task_hash,
                        mode="prefix",
                        cache_enabled=use_cache,
                        aborted=True,
                        cache_restore_ms=plan.restore_ms,
                        prefill_decode_ms=decode_ms,
                        prefill_total_ms=(time.perf_counter() - t_start) * 1000.0,
                    )
                if rc == 1:
                    raise RuntimeError("KV cache full during prompt prefill")

                self.commit_tokens(seq_id, sub)
                c_off = c_end
                done_now = (cur_pos + c_off) - plan.start_pos
                if (
                    total_to_decode > step_size
                    and done_now < total_to_decode
                    and logger.isEnabledFor(logging.INFO)
                ):
                    rem = max(0, total_to_decode - done_now)
                    pct = (done_now / total_to_decode * 100.0) if total_to_decode > 0 else 100.0
                    tps = (len(sub) / (sub_ms / 1000.0)) if sub_ms > 0 else 0.0
                    logger.info(
                        "[pp task=%s] %d/%d tok (%.1f%%) remaining=%d tok | %.1f tok/s (%.1fms)",
                        task_tag,
                        done_now,
                        total_to_decode,
                        pct,
                        rem,
                        tps,
                        sub_ms,
                        extra={
                            "covas_event": {
                                "type": "pp_progress",
                                "task_tag": task_tag,
                                "done_tokens": done_now,
                                "total_tokens": total_to_decode,
                                "remaining_tokens": rem,
                                "pct": round(pct, 2),
                                "tps": round(tps, 1),
                                "batch_ms": round(sub_ms, 2),
                            }
                        },
                    )

            cur_pos = end_pos

            if use_cache:
                if cap_partial:
                    t_ser = time.perf_counter()
                    self.capture_checkpoint(seq_id, pinned=pinned)
                    serialize_ms += (time.perf_counter() - t_ser) * 1000.0
                if cap_snap:
                    t_ser = time.perf_counter()
                    prev_count = len(self._snapshots)
                    snap = self.capture_prefix_snapshot(
                        seq_id,
                        task_hash=prompt.task_hash,
                        label=label,
                        pinned=pinned,
                    )
                    serialize_ms += (time.perf_counter() - t_ser) * 1000.0
                    if snap is not None and len(self._snapshots) > prev_count:
                        stored_entries += 1
                        stored_bytes += snap.size_bytes
                        stored_sizes[snap.prefix_hash] = snap.size_bytes
                        stored_timestamps[snap.prefix_hash] = (
                            snap.first_inserted_at,
                            snap.last_used_at,
                        )

        self._pending_finalize[seq_id] = (
            stored_entries,
            stored_bytes,
            stored_sizes,
            stored_timestamps,
            serialize_ms,
        )

        segments: list[SegmentCacheEvent] = []
        seg_idx = 0
        if plan.cached_tokens > 0:
            hit_name = (
                "kv_snapshot"
                if plan.snapshot_restored
                else ("kv_checkpoint" if plan.checkpoint_restored else "kv_prefix")
            )
            segments.append(
                SegmentCacheEvent(
                    index=seg_idx,
                    name=hit_name,
                    role="prefix",
                    msg_hash="",
                    start_pos=0,
                    end_pos=plan.cached_tokens,
                    n_tokens=plan.cached_tokens,
                    status="hit",
                    reuse_count=1,
                    restore_ms=plan.restore_ms,
                )
            )
            seg_idx += 1
        if plan.tokens_to_decode:
            segments.append(
                SegmentCacheEvent(
                    index=seg_idx,
                    name="kv_suffix" if plan.cached_tokens > 0 else "kv_prompt",
                    role="suffix" if plan.cached_tokens > 0 else "prompt",
                    msg_hash="",
                    start_pos=plan.start_pos,
                    end_pos=total_len,
                    n_tokens=len(plan.tokens_to_decode),
                    status="miss" if use_cache else "uncacheable",
                    stored=stored_entries > 0,
                )
            )

        prefill_total_ms = (time.perf_counter() - t_start) * 1000.0
        if logger.isEnabledFor(logging.INFO):
            hit_pct = (plan.cached_tokens / total_len * 100.0) if total_len else 0.0
            eff_tps = (total_len / (prefill_total_ms / 1000.0)) if prefill_total_ms > 0 else 0.0
            logger.info(
                "[pp task=%s] done cached=%d decoded=%d (hit=%.1f%%) | "
                "restore=%.1fms dec=%.1fms total=%.1fms (eff=%.0f tok/s)",
                task_tag,
                plan.cached_tokens,
                len(plan.tokens_to_decode),
                hit_pct,
                plan.restore_ms,
                decode_ms,
                prefill_total_ms,
                eff_tps,
                extra={
                    "covas_event": {
                        "type": "pp_done",
                        "task_hash": prompt.task_hash,
                        "task_tag": task_tag,
                        "cached_tokens": plan.cached_tokens,
                        "decoded_tokens": len(plan.tokens_to_decode),
                        "hit_pct": round(hit_pct, 2),
                        "restore_ms": round(plan.restore_ms, 2),
                        "rope_ms": 0.0,
                        "decode_ms": round(decode_ms, 2),
                        "total_ms": round(prefill_total_ms, 2),
                        "effective_tps": round(eff_tps, 1),
                    }
                },
            )

        return PrefillResult(
            seq_id=seq_id,
            prompt_tokens=total_len,
            cached_tokens=plan.cached_tokens,
            decoded_tokens=len(plan.tokens_to_decode),
            task_hash=prompt.task_hash,
            mode="prefix",
            cache_enabled=use_cache,
            cache_hits=1 if plan.cached_tokens > 0 else 0,
            cache_misses=1 if (use_cache and plan.tokens_to_decode) else 0,
            segments=segments,
            cache_restore_ms=plan.restore_ms,
            prefill_decode_ms=decode_ms,
            prefill_total_ms=prefill_total_ms,
        )

    def commit_tokens(self, seq_id: int, new_tokens: list[int]) -> None:
        if not new_tokens:
            return
        slot = self._get_or_create_slot(seq_id)
        slot.tokens.extend(new_tokens)
        self._touch_slot(slot)

    def finalize_request(self, result: PrefillResult) -> FinalizeResult:
        pending = self._pending_finalize.pop(result.seq_id, None)
        stored_entries = 0
        stored_bytes = 0
        stored_sizes: dict[str, int] = {}
        stored_timestamps: dict[str, tuple[float, float]] = {}
        serialize_ms = 0.0
        if pending is not None:
            (
                stored_entries,
                stored_bytes,
                stored_sizes,
                stored_timestamps,
                serialize_ms,
            ) = pending

        hard_b = self._pruning.max_bytes if self._pruning.max_bytes > 0 else None
        hard_e = self._pruning.max_entries if self._pruning.max_entries > 0 else None
        soft_b = (
            int(self._pruning.max_bytes * self._pruning.target_ratio)
            if hard_b is not None
            else None
        )
        soft_e = (
            int(self._pruning.max_entries * self._pruning.target_ratio)
            if hard_e is not None
            else None
        )

        prune_res = self._prune_snapshots(
            hard_bytes=hard_b,
            hard_entries=hard_e,
            soft_bytes=soft_b,
            soft_entries=soft_e,
            respect_min_age=True,
        )

        total_entries, total_bytes = self._total_snapshot_usage()
        task_entries = (
            sum(1 for e in self._snapshots.values() if e.task_hash == result.task_hash)
            if result.task_hash
            else total_entries
        )
        task_bytes = (
            sum(e.size_bytes for e in self._snapshots.values() if e.task_hash == result.task_hash)
            if result.task_hash
            else total_bytes
        )

        fin_res = FinalizeResult(
            stored_entries=stored_entries,
            stored_bytes=stored_bytes,
            stored_sizes=stored_sizes,
            stored_timestamps=stored_timestamps,
            task_entry_count=task_entries or len(self._slots),
            task_total_bytes=task_bytes,
            evicted_entries=prune_res.evicted_entries,
            evicted_bytes=prune_res.evicted_bytes,
            cache_total_entries=total_entries or len(self._slots),
            cache_total_bytes=total_bytes,
            cache_pressure=prune_res.pressure_after,
            cache_prune_ms=prune_res.prune_ms,
            cache_serialize_ms=serialize_ms,
            cache_store_ms=serialize_ms,
        )
        if logger.isEnabledFor(logging.INFO) and (
            stored_entries > 0 or prune_res.evicted_entries > 0 or serialize_ms > 0.0
        ):
            mib = 1024.0 * 1024.0
            logger.info(
                "[cache task=%s] prefix stored=%d (+%.2fMiB) evicted=%d (-%.2fMiB) | "
                "snapshots=%d %.2fMiB store=%.1fms prune=%.1fms",
                result.task_hash[:12] if result.task_hash else "-",
                stored_entries,
                stored_bytes / mib,
                prune_res.evicted_entries,
                prune_res.evicted_bytes / mib,
                total_entries,
                total_bytes / mib,
                serialize_ms,
                prune_res.prune_ms,
                extra={
                    "covas_event": {
                        "type": "cache_admit",
                        "mode": "prefix",
                        "task_hash": result.task_hash,
                        "task_tag": result.task_hash[:12] if result.task_hash else "-",
                        "stored_entries": stored_entries,
                        "stored_bytes": stored_bytes,
                        "evicted_entries": prune_res.evicted_entries,
                        "evicted_bytes": prune_res.evicted_bytes,
                        "evicted_ids": [f"snap:{h}" for h in prune_res.evicted_hashes],
                        "stored_items": [],
                        "total_entries": total_entries,
                        "total_bytes": total_bytes,
                        "max_bytes": self._pruning.max_bytes,
                        "pressure": round(prune_res.pressure_after, 4),
                        "store_ms": round(serialize_ms, 2),
                        "prune_ms": round(prune_res.prune_ms, 2),
                    }
                },
            )
        return fin_res

    def prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str | None = None,
    ) -> PruneResult:
        if target_bytes is not None and target_bytes < 0:
            raise ValueError("target_bytes must be >= 0")
        if max_entries is not None and max_entries < 0:
            raise ValueError("max_entries must be >= 0")

        hard_b = (
            target_bytes
            if target_bytes is not None
            else (self._pruning.max_bytes if self._pruning.max_bytes > 0 else None)
        )
        hard_e = (
            max_entries
            if max_entries is not None
            else (self._pruning.max_entries if self._pruning.max_entries > 0 else None)
        )
        return self._prune_snapshots(
            hard_bytes=hard_b,
            hard_entries=hard_e,
            soft_bytes=hard_b,
            soft_entries=hard_e,
            task_hash=task_hash,
            respect_min_age=False,
        )

    def shift_window(self, seq_id: int, keep_prefix: int, discard_count: int) -> None:
        slot = self._get_or_create_slot(seq_id)
        if keep_prefix < 0 or discard_count <= 0:
            raise ValueError("keep_prefix must be >= 0 and discard_count must be > 0")
        if keep_prefix + discard_count > len(slot.tokens):
            raise ValueError("Cannot discard beyond cached sequence length")
        if self._has_recurrent_state or not self._ctx.memory_can_shift():
            raise RuntimeError("Active model memory does not support KV position shifting")

        p_end = keep_prefix + discard_count
        if not self._ctx.kv_seq_rm(seq_id, keep_prefix, p_end):
            raise RuntimeError("KV cache rejected partial sequence removal during shift")
        self._ctx.kv_seq_add(seq_id, p_end, -1, -discard_count)
        slot.tokens = slot.tokens[:keep_prefix] + slot.tokens[p_end:]
        slot.checkpoints.clear()
        self._touch_slot(slot)

    def copy_seq(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        p0: int = -1,
        p1: int = -1,
    ) -> None:
        self._validate_seq_id(src_seq_id)
        self._validate_seq_id(dst_seq_id)
        if src_seq_id == dst_seq_id:
            return

        src_slot = self._get_or_create_slot(src_seq_id)
        dst_slot = self._get_or_create_slot(dst_seq_id)

        self._ctx.kv_seq_rm(dst_seq_id, -1, -1)
        self._ctx.kv_seq_cp(src_seq_id, dst_seq_id, p0, p1)

        lo = 0 if p0 < 0 else p0
        hi = len(src_slot.tokens) if p1 < 0 else min(p1, len(src_slot.tokens))
        dst_slot.tokens = list(src_slot.tokens[lo:hi]) if lo < hi else []
        dst_slot.checkpoints = (
            [
                SlotCheckpoint(
                    n_tokens=c.n_tokens,
                    pos_min=c.pos_min,
                    pos_max=c.pos_max,
                    state_bytes=c.state_bytes,
                    flags=c.flags,
                    created_at=c.created_at,
                    pinned=c.pinned,
                )
                for c in src_slot.checkpoints
                if lo == 0 and c.n_tokens <= hi
            ]
            if lo < hi
            else []
        )
        self._touch_slot(dst_slot)

    def snapshot_seq(self, seq_id: int, flags: int = 0) -> bytes:
        self._validate_seq_id(seq_id)
        return self._ctx.state_seq_get_bytes(seq_id, flags)

    def restore_seq(
        self,
        seq_id: int,
        data: bytes,
        tokens: list[int],
        flags: int = 0,
    ) -> None:
        slot = self._get_or_create_slot(seq_id)
        if flags == _native.STATE_SEQ_FLAG_NONE:
            self._ctx.kv_seq_rm(seq_id, -1, -1)
        self._ctx.state_seq_set_bytes(seq_id, data, flags)
        slot.tokens = list(tokens)
        slot.checkpoints.clear()
        self._touch_slot(slot)

    def save_seq_file(self, filepath: str, seq_id: int) -> int:
        slot = self._get_or_create_slot(seq_id)
        return self._ctx.state_seq_save_file(filepath, seq_id, slot.tokens)

    def load_seq_file(self, filepath: str, dest_seq_id: int) -> list[int]:
        slot = self._get_or_create_slot(dest_seq_id)
        self._ctx.kv_seq_rm(dest_seq_id, -1, -1)
        tokens = self._ctx.state_seq_load_file(filepath, dest_seq_id)
        slot.tokens = list(tokens)
        slot.checkpoints.clear()
        self._touch_slot(slot)
        return tokens

    def clear(self, seq_id: int | None = None, task_hash: str | None = None) -> None:
        if task_hash is not None and seq_id is None:
            to_delete = [
                h for h, entry in self._snapshots.items() if entry.task_hash == task_hash
            ]
            for h in to_delete:
                rem = self._snapshots.pop(h, None)
                if rem is not None:
                    rem.release()
            return
        if seq_id is None:
            self._ctx.kv_clear(False)
            for slot in self._slots.values():
                for c in slot.checkpoints:
                    c.release()
            for snap in self._snapshots.values():
                snap.release()
            self._slots.clear()
            self._snapshots.clear()
            self._pending_finalize.clear()
            return

        self._validate_seq_id(seq_id)
        self._ctx.kv_seq_rm(seq_id, -1, -1)
        rem_slot = self._slots.pop(seq_id, None)
        if rem_slot is not None:
            for c in rem_slot.checkpoints:
                c.release()
        self._pending_finalize.pop(seq_id, None)

    def stats(self) -> dict[str, Any]:
        slots_info = []
        total_ckpt_bytes = 0
        total_ckpt_count = 0
        for sid in range(self._ctx.n_seq_max):
            bounds = self._ctx.kv_seq_bounds(sid)
            slot = self._slots.get(sid)
            if slot is None and bounds.empty:
                continue
            ckpt_count = len(slot.checkpoints) if slot else 0
            ckpt_bytes = sum(c.size_bytes for c in slot.checkpoints) if slot else 0
            total_ckpt_count += ckpt_count
            total_ckpt_bytes += ckpt_bytes
            slots_info.append(
                {
                    "seq_id": sid,
                    "cached_tokens": len(slot.tokens) if slot else 0,
                    "kv_pos_min": bounds.pos_min,
                    "kv_pos_max": bounds.pos_max,
                    "kv_empty": bounds.empty,
                    "checkpoint_count": ckpt_count,
                    "checkpoint_bytes": ckpt_bytes,
                    "first_inserted_at": slot.first_inserted_at if slot else 0.0,
                    "last_used_at": slot.last_used_at if slot else 0.0,
                }
            )

        snap_entries, snap_bytes = self._total_snapshot_usage()
        hit_ratio = (
            self._total_cached_tokens / self._total_prompt_tokens
            if self._total_prompt_tokens > 0
            else 0.0
        )
        blocks_out = [
            {
                "id": f"snap:{snap.prefix_hash}",
                "task_hash": snap.task_hash,
                "task_tag": snap.task_hash[:12] if snap.task_hash else "-",
                "msg_hash": snap.prefix_hash,
                "name": snap.label or "snapshot",
                "role": "prefix",
                "n_tokens": snap.n_tokens,
                "size_bytes": snap.size_bytes,
                "storage": snap.storage,
                "reuse_count": snap.reuse_count,
                "pinned": snap.pinned,
                "insert_order": snap.first_inserted_seq,
            }
            for snap in sorted(
                self._snapshots.values(),
                key=lambda s: (s.first_inserted_seq, s.first_inserted_mono),
            )
        ]
        total_ram_bytes = sum(s.ram_bytes for s in self._snapshots.values()) + sum(
            c.ram_bytes for slot in self._slots.values() for c in slot.checkpoints
        )
        total_vram_bytes = sum(s.vram_bytes for s in self._snapshots.values()) + sum(
            c.vram_bytes for slot in self._slots.values() for c in slot.checkpoints
        )
        return {
            "mode": "prefix",
            "storage": self._storage,
            "ram_bytes": total_ram_bytes,
            "vram_bytes": total_vram_bytes,
            "n_ctx": self._ctx.n_ctx,
            "n_ctx_seq": self._ctx.n_ctx_seq,
            "n_seq_max": self._ctx.n_seq_max,
            "can_shift": self._ctx.memory_can_shift() and not self._has_recurrent_state,
            "memory_capabilities": {
                "is_recurrent": self._is_recurrent,
                "is_hybrid": self._is_hybrid,
                "n_swa": self._n_swa,
                "swa_full": self._swa_full,
                "has_recurrent_state": self._has_recurrent_state,
                "has_partial_swa": self._has_partial_swa,
                "needs_partial_checkpoints": self._needs_partial_checkpoints,
            },
            "requests_prepared": self._requests_prepared,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_cached_tokens": self._total_cached_tokens,
            "hit_ratio": hit_ratio,
            "checkpoints_captured": self._checkpoints_captured,
            "checkpoints_restored": self._checkpoints_restored,
            "checkpoint_count": total_ckpt_count,
            "checkpoint_bytes": total_ckpt_bytes,
            "snapshots_stored": self._snapshots_stored,
            "snapshots_restored": self._snapshots_restored,
            "snapshot_entries": snap_entries,
            "snapshot_bytes": snap_bytes,
            "cache_pressure": self._pressure_for(snap_entries, snap_bytes),
            "evicted_entries": self._total_evicted_entries,
            "evicted_bytes": self._total_evicted_bytes,
            "prune_count": self._prune_count,
            "blocks": blocks_out,
            "active_slots": slots_info,
        }
