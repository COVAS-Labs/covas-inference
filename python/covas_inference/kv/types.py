from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from covas_inference.prompt.types import PromptSegment


@dataclass(slots=True)
class CachePruningConfig:
    """Configuration governing size-pressure eviction for cached message snapshots."""

    max_bytes: int = 0
    max_entries: int = 0
    target_ratio: float = 0.95
    recency_weight: float = 1.0
    frequency_weight: float = 0.5
    recency_half_life_seconds: float = 300.0
    recency_half_life_requests: int = 32
    min_age_seconds: float = 0.0
    pin_task_root: bool = True

    def __post_init__(self) -> None:
        if self.max_bytes < 0:
            raise ValueError("max_bytes must be >= 0")
        if self.max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        if not (0.0 < self.target_ratio <= 1.0):
            raise ValueError("target_ratio must be in (0.0, 1.0]")
        if self.recency_weight < 0.0 or self.frequency_weight < 0.0:
            raise ValueError("recency_weight and frequency_weight must be >= 0")
        if self.recency_weight == 0.0 and self.frequency_weight == 0.0:
            raise ValueError("recency_weight and frequency_weight cannot both be 0")
        if self.recency_half_life_seconds < 0.0:
            raise ValueError("recency_half_life_seconds must be >= 0")
        if self.recency_half_life_requests < 0:
            raise ValueError("recency_half_life_requests must be >= 0")
        if self.min_age_seconds < 0.0:
            raise ValueError("min_age_seconds must be >= 0")


@dataclass(slots=True)
class PruneResult:
    """Summary of a manual or automatic KV cache pruning pass."""

    evicted_entries: int = 0
    evicted_bytes: int = 0
    evicted_hashes: list[str] = field(default_factory=list)
    evicted_ids: list[str] = field(default_factory=list)
    remaining_entries: int = 0
    remaining_bytes: int = 0
    pressure_before: float = 0.0
    pressure_after: float = 0.0
    prune_ms: float = 0.0


@dataclass(slots=True)
class SlotCheckpoint:
    """Lightweight partial-state checkpoint (SWA/recurrent) attached to a live slot."""

    n_tokens: int
    pos_min: int
    pos_max: int
    state_bytes: bytes
    flags: int = 0
    created_at: float = 0.0
    pinned: bool = False

    @property
    def size_bytes(self) -> int:
        return len(self.state_bytes)


@dataclass(slots=True)
class PrefixSnapshotEntry:
    """Full-state prefix snapshot stored in RAM for cross-task/mode or rollback reuse."""

    prefix_hash: str
    task_hash: str
    label: str
    tokens: list[int]
    state_bytes: bytes
    pos_min: int = 0
    pos_max: int = -1
    reuse_count: int = 0
    first_inserted_at: float = 0.0
    last_used_at: float = 0.0
    first_inserted_mono: float = 0.0
    last_used_mono: float = 0.0
    first_inserted_seq: int = 0
    last_used_seq: int = 0
    last_used_task_req: int = 0
    pinned: bool = False
    insert_order: int = 0

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def size_bytes(self) -> int:
        return len(self.state_bytes)


@dataclass(slots=True)
class KvSlotState:
    """Shadow state tracking cached tokens currently held in a KV sequence slot."""

    seq_id: int
    tokens: list[int] = field(default_factory=list)
    first_inserted_at: float = 0.0
    last_used_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    checkpoints: list[SlotCheckpoint] = field(default_factory=list)


@dataclass(slots=True)
class KvPlan:
    """Execution plan produced by a PrefixKvCacheManager before running prefill."""

    seq_id: int
    matched_prefix_tokens: int
    tokens_to_decode: list[int]
    start_pos: int
    evicted_tokens: int
    cached_tokens: int
    checkpoint_restored: bool = False
    snapshot_restored: bool = False
    restore_ms: float = 0.0


@dataclass(slots=True)
class SegmentCacheEvent:
    """Per-segment KV cache hit/miss and timing telemetry for one prompt."""

    index: int
    name: str
    role: str
    msg_hash: str
    start_pos: int
    end_pos: int
    n_tokens: int
    status: Literal["hit", "miss", "uncacheable"]
    rerope_shift: int = 0  # Signed delta (start_pos - cached_base_pos) applied on hit
    cached_base_pos: int | None = None
    reuse_count: int = 0
    kv_bytes: int = 0
    restore_ms: float = 0.0
    stored: bool = False
    first_inserted_at: float | None = None
    last_used_at: float | None = None


@dataclass(slots=True)
class PrefillResult:
    """Result of executing prompt prefill against the KV cache."""

    seq_id: int
    prompt_tokens: int
    cached_tokens: int
    decoded_tokens: int
    task_hash: str = ""
    mode: str = ""
    cache_enabled: bool = True
    cache_hits: int = 0
    cache_misses: int = 0
    aborted: bool = False
    new_segments: list[tuple[PromptSegment, int, int]] = field(default_factory=list)
    pre_serialized_kv: dict[str, bytes] = field(default_factory=dict)
    segments: list[SegmentCacheEvent] = field(default_factory=list)
    cache_restore_ms: float = 0.0
    cache_rerope_ms: float = 0.0
    prefill_decode_ms: float = 0.0
    prefill_total_ms: float = 0.0


@dataclass(slots=True)
class FinalizeResult:
    """Result and timing breakdown from post-request KV cache extraction/storage."""

    stored_entries: int = 0
    stored_bytes: int = 0
    stored_sizes: dict[str, int] = field(default_factory=dict)
    stored_timestamps: dict[str, tuple[float, float]] = field(default_factory=dict)
    task_entry_count: int = 0
    task_total_bytes: int = 0
    evicted_entries: int = 0
    evicted_bytes: int = 0
    cache_total_entries: int = 0
    cache_total_bytes: int = 0
    cache_pressure: float = 0.0
    cache_prune_ms: float = 0.0
    cache_rotate_ms: float = 0.0
    cache_serialize_ms: float = 0.0
    cache_store_ms: float = 0.0


@dataclass(slots=True)
class CachedMessageEntry:
    """Original-position KV cache snapshot for a single message within a task."""

    msg_hash: str
    role: str
    tokens: list[int]
    kv_bytes: bytes
    base_pos: int = 0
    reuse_count: int = 0
    first_inserted_at: float = 0.0
    last_used_at: float = 0.0
    first_inserted_mono: float = 0.0
    last_used_mono: float = 0.0
    first_inserted_seq: int = 0
    last_used_seq: int = 0
    last_used_task_req: int = 0
    pinned: bool = False
    name: str = ""
    insert_order: int = 0

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def size_bytes(self) -> int:
        return len(self.kv_bytes)

    @property
    def created_at(self) -> float:
        return self.first_inserted_at


@dataclass(slots=True)
class TaskKvCache:
    """Per-task collection of original-position message KV snapshots."""

    task_hash: str
    entries: dict[str, CachedMessageEntry] = field(default_factory=dict)
    request_count: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    first_inserted_at: float = 0.0
    last_used_at: float = 0.0
    first_inserted_mono: float = 0.0
    last_used_mono: float = 0.0
    evicted_entries: int = 0
    evicted_bytes: int = 0

    @property
    def size_bytes(self) -> int:
        return sum(entry.size_bytes for entry in self.entries.values())

    @property
    def created_at(self) -> float:
        return self.first_inserted_at
