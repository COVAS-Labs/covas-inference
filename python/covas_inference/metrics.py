from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


def _put_drop_oldest(queue: asyncio.Queue[Any], item: Any) -> None:
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    with contextlib.suppress(asyncio.QueueFull):
        queue.put_nowait(item)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (p / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class _RollingSeries:
    """Tracks exact cumulative count/sum/min/max plus bounded rolling window for percentiles."""

    __slots__ = ("_window", "count", "total", "min_val", "max_val")

    def __init__(self, maxlen: int = 2048) -> None:
        self._window: deque[float] = deque(maxlen=maxlen)
        self.count: int = 0
        self.total: float = 0.0
        self.min_val: float = float("inf")
        self.max_val: float = float("-inf")

    def add(self, value: float) -> None:
        v = float(value)
        self.count += 1
        self.total += v
        if v < self.min_val:
            self.min_val = v
        if v > self.max_val:
            self.max_val = v
        self._window.append(v)

    def summary(self, *, include_total_s: bool = False) -> dict[str, Any]:
        if self.count == 0:
            out: dict[str, Any] = {
                "mean": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "min": 0.0,
                "max": 0.0,
            }
            if include_total_s:
                out["total_s"] = 0.0
            return out

        s = sorted(self._window)
        out = {
            "mean": round(self.total / self.count, 2),
            "p50": round(_percentile(s, 50.0), 2),
            "p90": round(_percentile(s, 90.0), 2),
            "p95": round(_percentile(s, 95.0), 2),
            "p99": round(_percentile(s, 99.0), 2),
            "min": round(self.min_val, 2),
            "max": round(self.max_val, 2),
        }
        if include_total_s:
            out["total_s"] = round(self.total / 1000.0, 3)
        return out


@dataclass(slots=True)
class _TaskMetrics:
    task_hash: str
    requests: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    decoded_tokens: int = 0
    completion_tokens: int = 0
    stored_entries: int = 0
    stored_bytes: int = 0
    evicted_entries: int = 0
    evicted_bytes: int = 0
    ttfb_ms: _RollingSeries = field(default_factory=lambda: _RollingSeries(512))
    prefill_ms: _RollingSeries = field(default_factory=lambda: _RollingSeries(512))
    store_ms: _RollingSeries = field(default_factory=lambda: _RollingSeries(512))
    last_used_at: float = 0.0


class MetricsTracker:
    """Thread-safe aggregate and per-task inference & KV-cache metrics tracker."""

    def __init__(self, *, window_size: int = 2048, recent_limit: int = 100) -> None:
        self._window_size = max(16, window_size)
        self._recent_limit = max(1, recent_limit)
        self._lock = threading.Lock()
        self._version = 0
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[int]]] = set()
        self._reset_unlocked()

    def _reset_unlocked(self) -> None:
        now = time.time()
        self._started_at = now
        self._started_mono = time.monotonic()
        self._last_request_at: float | None = None

        self._requests_total = 0
        self._requests_aborted = 0
        self._finish_reasons: dict[str, int] = {}
        self._last_task_hash: str | None = None
        self._task_switches = 0

        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._decoded_tokens = 0
        self._completion_tokens = 0

        self._segment_hits = 0
        self._segment_misses = 0
        self._stored_entries = 0
        self._stored_bytes = 0
        self._evicted_entries = 0
        self._evicted_bytes = 0
        self._peak_cache_bytes = 0

        ws = self._window_size
        self._prompt_tok_series = _RollingSeries(ws)
        self._completion_tok_series = _RollingSeries(ws)
        self._ttfb_ms = _RollingSeries(ws)
        self._prefill_total_ms = _RollingSeries(ws)
        self._prefill_decode_ms = _RollingSeries(ws)
        self._cache_restore_ms = _RollingSeries(ws)
        self._cache_rerope_ms = _RollingSeries(ws)
        self._cache_store_ms = _RollingSeries(ws)
        self._cache_prune_ms = _RollingSeries(ws)
        self._prompt_compile_ms = _RollingSeries(ws)
        self._generation_ms = _RollingSeries(ws)
        self._total_ms = _RollingSeries(ws)

        self._tasks: dict[str, _TaskMetrics] = {}
        self._recent: deque[dict[str, Any]] = deque(maxlen=self._recent_limit)

    def _notify_subscribers_unlocked(self) -> None:
        self._version += 1
        version = self._version
        stale: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[int]]] = []
        for sub in self._subscribers:
            loop, q = sub
            if loop.is_closed():
                stale.append(sub)
                continue
            try:
                loop.call_soon_threadsafe(_put_drop_oldest, q, version)
            except RuntimeError:
                stale.append(sub)
        for sub in stale:
            self._subscribers.discard(sub)

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[int]:
        q: asyncio.Queue[int] = asyncio.Queue(maxsize=4)
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[int]) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))

    def notify_change(self) -> None:
        """Notify SSE subscribers that metrics/KV state changed."""
        with self._lock:
            self._notify_subscribers_unlocked()

    def reset(self) -> None:
        with self._lock:
            self._reset_unlocked()
            self._notify_subscribers_unlocked()

    def record(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        decoded_tokens: int,
        completion_tokens: int,
        finish_reason: str,
        aborted: bool,
        cache_detail: dict[str, Any] | None,
        timings: dict[str, float] | None,
    ) -> None:
        now = time.time()
        cd = cache_detail or {}
        tm = timings or {}

        task_hash = str(cd.get("task_hash") or "")
        ttfb = float(tm.get("ttft_ms", 0.0))
        pre_tot = float(tm.get("prefill_total_ms", 0.0))
        pre_dec = float(tm.get("prefill_decode_ms", 0.0))
        rest_ms = float(tm.get("cache_restore_ms", 0.0))
        rope_ms = float(tm.get("cache_rerope_ms", 0.0))
        store_ms = float(tm.get("cache_store_ms", 0.0))
        prune_ms = float(tm.get("cache_prune_ms", 0.0))
        comp_ms = float(tm.get("prompt_compile_ms", 0.0))
        gen_ms = float(tm.get("generation_ms", 0.0))
        tot_ms = float(tm.get("total_ms", 0.0))

        hits = int(cd.get("cache_hits", 0))
        misses = int(cd.get("cache_misses", 0))
        stored_e = int(cd.get("stored_entries", 0))
        stored_b = int(cd.get("stored_bytes", 0))
        evicted_e = int(cd.get("evicted_entries", 0))
        evicted_b = int(cd.get("evicted_bytes", 0))
        cache_b = int(cd.get("cache_total_bytes", 0))

        with self._lock:
            self._last_request_at = now
            self._requests_total += 1
            if aborted:
                self._requests_aborted += 1
            self._finish_reasons[finish_reason] = self._finish_reasons.get(finish_reason, 0) + 1

            if task_hash:
                if self._last_task_hash is not None and self._last_task_hash != task_hash:
                    self._task_switches += 1
                self._last_task_hash = task_hash

            self._prompt_tokens += prompt_tokens
            self._cached_tokens += cached_tokens
            self._decoded_tokens += decoded_tokens
            self._completion_tokens += completion_tokens

            self._segment_hits += hits
            self._segment_misses += misses
            self._stored_entries += stored_e
            self._stored_bytes += stored_b
            self._evicted_entries += evicted_e
            self._evicted_bytes += evicted_b
            if cache_b > self._peak_cache_bytes:
                self._peak_cache_bytes = cache_b

            self._prompt_tok_series.add(prompt_tokens)
            self._completion_tok_series.add(completion_tokens)
            self._ttfb_ms.add(ttfb)
            self._prefill_total_ms.add(pre_tot)
            self._prefill_decode_ms.add(pre_dec)
            self._cache_restore_ms.add(rest_ms)
            self._cache_rerope_ms.add(rope_ms)
            self._cache_store_ms.add(store_ms)
            self._cache_prune_ms.add(prune_ms)
            self._prompt_compile_ms.add(comp_ms)
            self._generation_ms.add(gen_ms)
            self._total_ms.add(tot_ms)

            if task_hash:
                tm_entry = self._tasks.get(task_hash)
                if tm_entry is None:
                    tm_entry = _TaskMetrics(task_hash=task_hash)
                    self._tasks[task_hash] = tm_entry
                tm_entry.requests += 1
                tm_entry.prompt_tokens += prompt_tokens
                tm_entry.cached_tokens += cached_tokens
                tm_entry.decoded_tokens += decoded_tokens
                tm_entry.completion_tokens += completion_tokens
                tm_entry.stored_entries += stored_e
                tm_entry.stored_bytes += stored_b
                tm_entry.evicted_entries += evicted_e
                tm_entry.evicted_bytes += evicted_b
                tm_entry.ttfb_ms.add(ttfb)
                tm_entry.prefill_ms.add(pre_tot)
                tm_entry.store_ms.add(store_ms)
                tm_entry.last_used_at = now

            hit_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0
            self._recent.append(
                {
                    "timestamp": now,
                    "task_hash": task_hash,
                    "finish_reason": finish_reason,
                    "aborted": aborted,
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "decoded_tokens": decoded_tokens,
                    "completion_tokens": completion_tokens,
                    "hit_pct": round(hit_pct, 2),
                    "ttfb_ms": round(ttfb, 2),
                    "prefill_ms": round(pre_tot, 2),
                    "decode_ms": round(pre_dec, 2),
                    "restore_ms": round(rest_ms, 2),
                    "rerope_ms": round(rope_ms, 2),
                    "store_ms": round(store_ms, 2),
                    "generation_ms": round(gen_ms, 2),
                    "total_ms": round(tot_ms, 2),
                    "stored_entries": stored_e,
                    "evicted_entries": evicted_e,
                    "evicted_bytes": evicted_b,
                }
            )
            self._notify_subscribers_unlocked()

    def snapshot(
        self,
        *,
        model_meta: dict[str, Any],
        kv_stats: dict[str, Any],
        recent: int = 0,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            uptime_s = max(0.0, time.monotonic() - self._started_mono)
            hit_ratio = (
                self._cached_tokens / self._prompt_tokens if self._prompt_tokens > 0 else 0.0
            )
            prefill_s = self._prefill_total_ms.total / 1000.0
            step_s = (self._prefill_total_ms.total + self._cache_store_ms.total) / 1000.0
            decode_s = self._prefill_decode_ms.total / 1000.0
            gen_s = self._generation_ms.total / 1000.0

            cur_bytes = int(
                kv_stats.get("total_bytes")
                or (kv_stats.get("snapshot_bytes", 0) + kv_stats.get("checkpoint_bytes", 0))
            )
            cur_entries = int(
                kv_stats.get("total_entries")
                or kv_stats.get("snapshot_entries", 0)
                or len(kv_stats.get("active_slots", []))
            )
            max_bytes = int(kv_stats.get("max_bytes", 0) or 0)
            peak_bytes = max(self._peak_cache_bytes, cur_bytes)
            turnover = (self._evicted_bytes / max_bytes) if max_bytes > 0 else 0.0

            mib = 1024.0 * 1024.0
            cache_summary: dict[str, Any] = {
                "mode": kv_stats.get("mode", "unknown"),
                "current_entries": cur_entries,
                "current_bytes": cur_bytes,
                "current_mib": round(cur_bytes / mib, 2),
                "peak_bytes": peak_bytes,
                "peak_mib": round(peak_bytes / mib, 2),
                "max_bytes": max_bytes,
                "max_mib": round(max_bytes / mib, 2) if max_bytes > 0 else 0.0,
                "cache_pressure": round(float(kv_stats.get("cache_pressure", 0.0)), 4),
                "segment_hits_total": self._segment_hits,
                "segment_misses_total": self._segment_misses,
                "stored_entries_total": self._stored_entries,
                "stored_bytes_total": self._stored_bytes,
                "stored_mib_total": round(self._stored_bytes / mib, 2),
                "evicted_entries_total": self._evicted_entries,
                "evicted_bytes_total": self._evicted_bytes,
                "evicted_mib_total": round(self._evicted_bytes / mib, 2),
                "cache_turnover_ratio": round(turnover, 2),
                "blocks": kv_stats.get("blocks", []),
            }
            if "max_tokens_per_chunk" in kv_stats:
                cache_summary["max_tokens_per_chunk"] = kv_stats["max_tokens_per_chunk"]
            if "memory_capabilities" in kv_stats:
                cache_summary["memory_capabilities"] = kv_stats["memory_capabilities"]
                cache_summary["checkpoints_captured"] = kv_stats.get("checkpoints_captured", 0)
                cache_summary["checkpoints_restored"] = kv_stats.get("checkpoints_restored", 0)
                cache_summary["snapshots_stored"] = kv_stats.get("snapshots_stored", 0)
                cache_summary["snapshots_restored"] = kv_stats.get("snapshots_restored", 0)

            by_task: dict[str, Any] = {}
            for th, tm_entry in self._tasks.items():
                if task_hash is not None and th != task_hash:
                    continue
                t_hit = (
                    tm_entry.cached_tokens / tm_entry.prompt_tokens * 100.0
                    if tm_entry.prompt_tokens > 0
                    else 0.0
                )
                t_step_s = (tm_entry.prefill_ms.total + tm_entry.store_ms.total) / 1000.0
                by_task[th] = {
                    "requests": tm_entry.requests,
                    "prompt_tokens": tm_entry.prompt_tokens,
                    "cached_tokens": tm_entry.cached_tokens,
                    "decoded_tokens": tm_entry.decoded_tokens,
                    "completion_tokens": tm_entry.completion_tokens,
                    "hit_pct": round(t_hit, 2),
                    "ttfb_ms": tm_entry.ttfb_ms.summary(),
                    "prefill_ms": tm_entry.prefill_ms.summary(include_total_s=True),
                    "effective_prompt_tps": round(
                        tm_entry.prompt_tokens / t_step_s if t_step_s > 0 else 0.0, 1
                    ),
                    "stored_entries": tm_entry.stored_entries,
                    "stored_mib": round(tm_entry.stored_bytes / mib, 2),
                    "evicted_entries": tm_entry.evicted_entries,
                    "evicted_mib": round(tm_entry.evicted_bytes / mib, 2),
                    "last_used_at": tm_entry.last_used_at,
                }

            payload: dict[str, Any] = {
                "model": model_meta,
                "started_at": self._started_at,
                "last_request_at": self._last_request_at,
                "uptime_seconds": round(uptime_s, 2),
                "requests": {
                    "total": self._requests_total,
                    "aborted": self._requests_aborted,
                    "by_finish_reason": dict(self._finish_reasons),
                    "task_switches": self._task_switches,
                    "unique_tasks_seen": len(self._tasks),
                },
                "tokens": {
                    "prompt_total": self._prompt_tokens,
                    "cached_total": self._cached_tokens,
                    "decoded_total": self._decoded_tokens,
                    "completion_total": self._completion_tokens,
                    "cache_hit_ratio": round(hit_ratio, 4),
                    "cache_hit_pct": round(hit_ratio * 100.0, 2),
                    "prompt_per_request": self._prompt_tok_series.summary(),
                    "completion_per_request": self._completion_tok_series.summary(),
                },
                "throughput": {
                    "effective_prompt_tps": round(
                        self._prompt_tokens / prefill_s if prefill_s > 0 else 0.0, 1
                    ),
                    "effective_prompt_with_store_tps": round(
                        self._prompt_tokens / step_s if step_s > 0 else 0.0, 1
                    ),
                    "raw_decode_tps": round(
                        self._decoded_tokens / decode_s if decode_s > 0 else 0.0, 1
                    ),
                    "generation_tps": round(
                        self._completion_tokens / gen_s if gen_s > 0 else 0.0, 1
                    ),
                },
                "latency_ms": {
                    "ttfb": self._ttfb_ms.summary(include_total_s=True),
                    "prefill_total": self._prefill_total_ms.summary(include_total_s=True),
                    "prefill_decode": self._prefill_decode_ms.summary(include_total_s=True),
                    "cache_restore": self._cache_restore_ms.summary(include_total_s=True),
                    "cache_rerope": self._cache_rerope_ms.summary(include_total_s=True),
                    "cache_store": self._cache_store_ms.summary(include_total_s=True),
                    "cache_prune": self._cache_prune_ms.summary(include_total_s=True),
                    "prompt_compile": self._prompt_compile_ms.summary(include_total_s=True),
                    "generation": self._generation_ms.summary(include_total_s=True),
                    "total": self._total_ms.summary(include_total_s=True),
                },
                "cache": cache_summary,
                "by_task": by_task,
            }

            if recent > 0:
                items = list(self._recent)
                if task_hash is not None:
                    items = [r for r in items if r["task_hash"] == task_hash]
                payload["recent_requests"] = items[-recent:]

            payload["version"] = self._version
            return payload


class _BroadcasterLogHandler(logging.Handler):
    def __init__(self, broadcaster: LogEventBroadcaster) -> None:
        super().__init__(level=logging.DEBUG)
        self._broadcaster = broadcaster

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._broadcaster.publish(record)


class LogEventBroadcaster:
    """Thread-safe ring-buffered pub/sub broadcaster for Python logging records over SSE."""

    def __init__(self, *, history_size: int = 200) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._history: deque[dict[str, Any]] = deque(maxlen=max(1, history_size))
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = (
            set()
        )
        self._handler: _BroadcasterLogHandler | None = None
        self._attached_logger: logging.Logger | None = None

    def attach(self, logger_name: str = "covas_inference") -> None:
        if self._handler is not None:
            return
        target = logging.getLogger(logger_name)
        if target.level == logging.NOTSET:
            target.setLevel(logging.INFO)
        handler = _BroadcasterLogHandler(self)
        target.addHandler(handler)
        self._handler = handler
        self._attached_logger = target

    def detach(self) -> None:
        if self._handler is not None and self._attached_logger is not None:
            self._attached_logger.removeHandler(self._handler)
        self._handler = None
        self._attached_logger = None

    def publish(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        structured = getattr(record, "covas_event", None)
        with self._lock:
            self._seq += 1
            event: dict[str, Any] = {
                "seq": self._seq,
                "timestamp": record.created,
                "level": record.levelname,
                "levelno": record.levelno,
                "logger": record.name,
                "message": msg,
            }
            if isinstance(structured, dict):
                event["event"] = structured
            self._history.append(event)
            stale: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []
            for sub in self._subscribers:
                loop, q = sub
                if loop.is_closed():
                    stale.append(sub)
                    continue
                try:
                    loop.call_soon_threadsafe(_put_drop_oldest, q, event)
                except RuntimeError:
                    stale.append(sub)
            for sub in stale:
                self._subscribers.discard(sub)

    def subscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        tail: int = 0,
    ) -> tuple[list[dict[str, Any]], asyncio.Queue[dict[str, Any]]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            backlog = list(self._history)[-tail:] if tail > 0 else []
            self._subscribers.add((loop, q))
        return backlog, q

    def unsubscribe(
        self,
        loop: asyncio.AbstractEventLoop,
        q: asyncio.Queue[dict[str, Any]],
    ) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))
