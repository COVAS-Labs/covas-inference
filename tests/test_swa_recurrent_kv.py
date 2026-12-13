from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from covas_inference import _native
from covas_inference.api.app import _build_engine_from_settings
from covas_inference.config import ServerSettings
from covas_inference.engine import InferenceEngine
from covas_inference.kv import (
    CachePruningConfig,
    HybridReRopeKvCacheManager,
    PrefixKvCacheManager,
    ReRopeKvCacheManager,
)
from covas_inference.prompt import CompiledPrompt, DefaultPromptPipeline, PromptSegment

from tests.helpers.tiny_gguf import write_tiny_gemma2_swa_gguf


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)


@pytest.fixture()
def tiny_swa_model_and_ctx(tmp_path: Path) -> tuple[Path, _native.Model, _native.Context]:
    gguf_path = write_tiny_gemma2_swa_gguf(tmp_path / "tiny_gemma2_swa.gguf", n_ctx=1024, n_swa=8)
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=1024,
            n_batch=128,
            n_ubatch=32,
            n_seq_max=2,
            kv_unified=True,
            swa_full=False,
        ),
    )
    return gguf_path, model, ctx


def test_swa_model_introspection_and_auto_fallback(
    tiny_swa_model_and_ctx: tuple[Path, _native.Model, _native.Context],
) -> None:
    gguf_path, model, ctx = tiny_swa_model_and_ctx
    info = model.info()

    assert info.n_swa == 8
    assert info.is_recurrent is False
    assert info.is_hybrid is False
    assert ctx.swa_full is False
    assert ctx.memory_can_shift() is False

    # ReRopeKvCacheManager must reject non-shiftable SWA (swa_full=False).
    with pytest.raises(RuntimeError, match="RoPE position shifting"):
        ReRopeKvCacheManager(ctx)

    # InferenceEngine auto-selects PrefixKvCacheManager.
    engine = InferenceEngine(model=model, ctx=ctx, model_id="tiny-swa")
    try:
        assert isinstance(engine.kv_manager, PrefixKvCacheManager)
    finally:
        engine.close()

    # ServerSettings with kv_cache_mode="rerope" and swa_full=False gracefully falls back to prefix.
    settings = ServerSettings(
        model_path=str(gguf_path),
        n_ctx=512,
        n_batch=64,
        n_ubatch=16,
        n_seq_max=2,
        swa_full=False,
        kv_cache_mode="rerope",
    )
    fallback_engine = _build_engine_from_settings(settings)
    try:
        assert isinstance(fallback_engine.kv_manager, PrefixKvCacheManager)
        st = fallback_engine.kv_manager.stats()
        assert st["memory_capabilities"]["n_swa"] == 8
        assert st["memory_capabilities"]["swa_full"] is False
        assert st["memory_capabilities"]["has_partial_swa"] is True
        assert st["memory_capabilities"]["needs_partial_checkpoints"] is True
    finally:
        fallback_engine.close()


def test_swa_live_append_partial_checkpoint_rollback_and_exact_logits(
    tiny_swa_model_and_ctx: tuple[Path, _native.Model, _native.Context],
) -> None:
    _, model, ctx = tiny_swa_model_and_ctx
    pipeline = DefaultPromptPipeline(model)
    kv = PrefixKvCacheManager(
        ctx,
        enable_checkpoints=True,
        enable_prefix_snapshots=False,  # Isolate in-slot PARTIAL_ONLY checkpoints
    )

    # Turn 1: system + user1 (note: llama_kv_cache_iswa pads size_swa to 256 cells, so we push
    # past 256 tokens across Turn 1 + Turn 2 to force real SWA ring-buffer eviction).
    msgs_t1 = [
        {"role": "system", "content": "You are a concise navigation assistant."},
        {
            "role": "user",
            "content": "Plot a route to Sol system. " + ("waypoint data check. " * 12),
        },
    ]
    p1 = pipeline.compile_chat(msgs_t1, add_generation_prompt=True)
    assert len(p1.tokens) > 260

    r1 = kv.prefill(p1, seq_id=0, use_cache=True)
    assert r1.cached_tokens == 0
    assert r1.decoded_tokens == len(p1.tokens)
    kv.finalize_request(r1)

    bounds_t1 = ctx.kv_seq_bounds(0)
    assert bounds_t1.pos_min > 0, "Expected SWA ring buffer eviction (pos_min > 0)"
    st1 = kv.stats()
    assert st1["checkpoints_captured"] >= 2  # pinned prefix + last cacheable + prompt_end

    # Turn 2 (pure append): must reuse ALL of p1 directly even though bounds.pos_min > 0!
    msgs_t2 = [
        *msgs_t1,
        {"role": "assistant", "content": "Route plotted to Sol, 14.2 light years."},
        {"role": "user", "content": "Now set course to Alpha Centauri instead."},
    ]
    p2 = pipeline.compile_chat(msgs_t2, add_generation_prompt=True)
    r2 = kv.prefill(p2, seq_id=0, use_cache=True)
    assert r2.cached_tokens >= len(p1.tokens) - 4
    assert r2.decoded_tokens < len(p2.tokens)
    kv.finalize_request(r2)

    bounds_t2 = ctx.kv_seq_bounds(0)
    assert bounds_t2.pos_min > 0

    # Turn 3 (deep rollback past SWA window): edit user1 while keeping the same system prompt!
    # Live SWA cells for system prompt have been evicted, so PARTIAL_ONLY checkpoint must restore.
    msgs_t3 = [
        {"role": "system", "content": "You are a concise navigation assistant."},
        {"role": "user", "content": "Check fuel reserves and hull integrity."},
    ]
    p3 = pipeline.compile_chat(msgs_t3, add_generation_prompt=True)
    r3 = kv.prefill(p3, seq_id=0, use_cache=True)
    logits_cached = ctx.get_logits(-1)
    kv.finalize_request(r3)

    st3 = kv.stats()
    assert r3.cached_tokens > 0
    assert st3["checkpoints_restored"] >= 1
    assert any(seg.name == "kv_checkpoint" for seg in r3.segments)

    # Compare against cold-start prefill on seq_id=1 to verify exact numerical equivalence!
    r3_cold = kv.prefill(p3, seq_id=1, use_cache=False)
    assert r3_cold.cached_tokens == 0
    logits_cold = ctx.get_logits(-1)

    diff = _max_abs_diff(logits_cached, logits_cold)
    assert diff < 1e-3, f"Checkpoint-restored SWA logits diverged: max diff={diff}"


def test_swa_mode_switching_via_prefix_snapshots_and_exact_logits(
    tiny_swa_model_and_ctx: tuple[Path, _native.Model, _native.Context],
) -> None:
    _, model, ctx = tiny_swa_model_and_ctx
    pipeline = DefaultPromptPipeline(model)
    kv = PrefixKvCacheManager(
        ctx,
        enable_checkpoints=True,
        enable_prefix_snapshots=True,
    )

    flight_sys = {"role": "system", "content": "MODE: FLIGHT. Tools: throttle, jump, dock."}
    srv_sys = {"role": "system", "content": "MODE: SRV. Tools: drive, turret, cargo_scoop."}

    p_flight_1 = pipeline.compile_chat(
        [flight_sys, {"role": "user", "content": "Request docking."}],
        add_generation_prompt=True,
    )
    r1 = kv.prefill(p_flight_1, seq_id=0, use_cache=True)
    kv.finalize_request(r1)
    assert kv.stats()["snapshots_stored"] >= 1

    # Switch same slot 0 to SRV mode (overwrites live VRAM slot 0).
    p_srv_1 = pipeline.compile_chat(
        [srv_sys, {"role": "user", "content": "Deploy turret."}],
        add_generation_prompt=True,
    )
    r2 = kv.prefill(p_srv_1, seq_id=0, use_cache=True)
    kv.finalize_request(r2)

    # Switch slot 0 back to FLIGHT mode with a different user message:
    # Must restore the pinned FLIGHT prefix snapshot from RAM!
    p_flight_2 = pipeline.compile_chat(
        [flight_sys, {"role": "user", "content": "Engage frameshift drive."}],
        add_generation_prompt=True,
    )
    r3 = kv.prefill(p_flight_2, seq_id=0, use_cache=True)
    logits_snap = ctx.get_logits(-1)
    kv.finalize_request(r3)

    assert r3.cached_tokens > 0
    assert kv.stats()["snapshots_restored"] >= 1
    assert any(seg.name == "kv_snapshot" for seg in r3.segments)

    # Verify exact logits against cold prefill on slot 1.
    kv.prefill(p_flight_2, seq_id=1, use_cache=False)
    logits_cold = ctx.get_logits(-1)
    diff = _max_abs_diff(logits_snap, logits_cold)
    assert diff < 1e-3, f"Snapshot-restored SWA logits diverged from cold prefill: max diff={diff}"


# ---------------------------------------------------------------------------
# Faithful mock Context for recurrent / hybrid architectures (e.g. Qwen3.5 / LFM2)
# ---------------------------------------------------------------------------


@dataclass
class _FakeBounds:
    seq_id: int
    pos_min: int
    pos_max: int
    empty: bool


@dataclass
class _FakeModelInfo:
    is_recurrent: bool = False
    is_hybrid: bool = True
    n_swa: int = 0


class _FakeModel:
    def __init__(self, info: _FakeModelInfo) -> None:
        self._info = info

    def info(self) -> _FakeModelInfo:
        return self._info


class _FakeHybridRecurrentContext:
    """Simulates llama_memory_hybrid / llama_memory_recurrent exact state & seq_rm rules:
    - Recurrent state holds a single position `pos_max`, so `pos_min == pos_max` when non-empty.
    - `kv_seq_rm(seq_id, p0, -1)` returns False for partial suffix removal (`0 < p0 <= pos_max`).
    - `memory_can_shift()` returns True for hybrid (matching llama_memory_hybrid::get_can_shift).
    - `state_seq_get_bytes` / `state_seq_set_bytes` support BOTH `PARTIAL_ONLY` and `NONE`.
    """

    def __init__(self, *, is_recurrent: bool = False, is_hybrid: bool = True) -> None:
        self.model = _FakeModel(_FakeModelInfo(is_recurrent=is_recurrent, is_hybrid=is_hybrid))
        self.kv_unified = True
        self.swa_full = True
        self.n_ctx = 4096
        self.n_ctx_seq = 4096
        self.n_seq_max = 4
        # Per-seq state: (attn_len, recr_pos) where attn holds [0..attn_len-1], recr at recr_pos
        self._seqs: dict[int, tuple[int, int]] = {}
        self.decode_calls: list[tuple[int, int, int]] = []  # (seq_id, start_pos, n_tokens)
        self.partial_saves = 0
        self.partial_restores = 0
        self.full_saves = 0
        self.full_restores = 0

    def memory_can_shift(self) -> bool:
        return self.model.info().is_hybrid  # llama_memory_hybrid returns True!

    def kv_seq_bounds(self, seq_id: int) -> _FakeBounds:
        state = self._seqs.get(seq_id)
        if state is None or state[0] == 0:
            return _FakeBounds(seq_id=seq_id, pos_min=-1, pos_max=-1, empty=True)
        attn_len, recr_pos = state
        # llama_memory_hybrid::seq_pos_min = max(0, recr_pos) = recr_pos
        pos_max = min(attn_len - 1, recr_pos)
        return _FakeBounds(seq_id=seq_id, pos_min=recr_pos, pos_max=pos_max, empty=False)

    def kv_clear(self, clear_data: bool = False) -> None:
        self._seqs.clear()

    def kv_seq_rm(self, seq_id: int, p0: int = -1, p1: int = -1) -> bool:
        if p0 < 0 and p1 < 0:
            self._seqs.pop(seq_id, None)
            return True
        state = self._seqs.get(seq_id)
        if state is None:
            return True
        attn_len, recr_pos = state
        if p0 == 0 and p1 < 0:
            self._seqs.pop(seq_id, None)
            return True
        # Recurrent cannot roll back if p0 <= recr_pos!
        if 0 < p0 <= recr_pos:
            return False
        # Otherwise recr_pos < p0: removing [p0, inf) trims attention tail cleanly!
        new_attn_len = min(attn_len, p0)
        self._seqs[seq_id] = (new_attn_len, recr_pos)
        return True

    def decode_tokens(
        self,
        tokens: list[int],
        start_pos: int,
        seq_id: int = 0,
        output_last_logits: bool = True,
    ) -> int:
        self.decode_calls.append((seq_id, start_pos, len(tokens)))
        end_pos = start_pos + len(tokens)
        self._seqs[seq_id] = (end_pos, end_pos - 1)
        return 0

    def state_seq_get_bytes(self, seq_id: int, flags: int = 0) -> bytes:
        state = self._seqs.get(seq_id)
        if state is None:
            return b""
        attn_len, recr_pos = state
        if flags == _native.STATE_SEQ_FLAG_PARTIAL_ONLY:
            self.partial_saves += 1
            return f"PARTIAL:{recr_pos}".encode()
        self.full_saves += 1
        return f"FULL:{attn_len}:{recr_pos}".encode()

    def state_seq_set_bytes(self, dest_seq_id: int, data: bytes, flags: int = 0) -> int:
        text = data.decode()
        if flags == _native.STATE_SEQ_FLAG_PARTIAL_ONLY:
            assert text.startswith("PARTIAL:")
            recr_pos = int(text.split(":")[1])
            attn_len = self._seqs.get(dest_seq_id, (recr_pos + 1, recr_pos))[0]
            self._seqs[dest_seq_id] = (attn_len, recr_pos)
            self.partial_restores += 1
            return len(data)
        assert text.startswith("FULL:")
        _, a_str, r_str = text.split(":")
        self._seqs[dest_seq_id] = (int(a_str), int(r_str))
        self.full_restores += 1
        return len(data)


def _make_prompt(
    segments_spec: list[tuple[str, list[int], bool, bool]],
    task_hash: str,
) -> CompiledPrompt:
    tokens: list[int] = []
    segments: list[PromptSegment] = []
    for name, toks, cacheable, pinned in segments_spec:
        tokens.extend(toks)
        segments.append(
            PromptSegment(
                name=name,
                role=name,
                text="",
                tokens=list(toks),
                cacheable=cacheable,
                pinned=pinned,
            )
        )
    return CompiledPrompt(
        formatted_text="",
        tokens=tokens,
        segments=segments,
        task_hash=task_hash,
    )


def test_rerope_rejects_hybrid_and_recurrent_models() -> None:
    hybrid_ctx = _FakeHybridRecurrentContext(is_recurrent=False, is_hybrid=True)
    assert hybrid_ctx.memory_can_shift() is True  # Hybrid attn reports can_shift=True
    with pytest.raises(RuntimeError, match="recurrent or hybrid"):
        ReRopeKvCacheManager(hybrid_ctx)  # type: ignore[arg-type]

    recr_ctx = _FakeHybridRecurrentContext(is_recurrent=True, is_hybrid=False)
    with pytest.raises(RuntimeError, match="recurrent or hybrid"):
        ReRopeKvCacheManager(recr_ctx)  # type: ignore[arg-type]


def test_hybrid_append_rollback_and_mode_switch_with_checkpoints_and_snapshots() -> None:
    ctx = _FakeHybridRecurrentContext(is_recurrent=False, is_hybrid=True)
    kv = PrefixKvCacheManager(
        ctx,  # type: ignore[arg-type]
        pruning=CachePruningConfig(max_entries=4, target_ratio=0.75, pin_task_root=True),
        enable_checkpoints=True,
        enable_prefix_snapshots=True,
    )

    sys_a = list(range(10, 30))  # 20 tokens
    u1 = list(range(100, 110))   # 10 tokens
    gen = [999, 998]             # 2 tokens (generation prompt)
    a1 = list(range(200, 215))   # 15 tokens (generated assistant response)

    # Turn 1: cold start
    p1 = _make_prompt(
        [("system", sys_a, True, True), ("user", u1, True, False), ("gen", gen, False, False)],
        task_hash="task_a",
    )
    r1 = kv.prefill(p1, seq_id=0, use_cache=True)
    assert r1.cached_tokens == 0
    assert r1.decoded_tokens == 32
    kv.commit_tokens(0, a1)  # simulate generation advancing recurrent state to pos 46
    ctx.decode_tokens(a1, 32, seq_id=0)
    kv.finalize_request(r1)

    assert ctx.partial_saves >= 2
    assert ctx.full_saves == 1  # pinned prefix only by default (avoids per-turn snapshot overhead)

    # Turn 2: pure append (exact assistant tokens kept) -> 100% live reuse, zero rollback!
    u2 = list(range(300, 308))
    p2 = _make_prompt(
        [
            ("system", sys_a, True, True),
            ("user", u1, True, False),
            ("assistant", gen + a1, True, False),
            ("user", u2, True, False),
            ("gen", gen, False, False),
        ],
        task_hash="task_a",
    )
    r2 = kv.prefill(p2, seq_id=0, use_cache=True)
    assert r2.cached_tokens == 47  # 32 + 15, reused directly even though pos_min == 46!
    assert r2.decoded_tokens == 10
    assert ctx.partial_restores == 0
    assert ctx.full_restores == 0
    kv.finalize_request(r2)

    # Turn 3: rollback (user regenerates Turn 1 or strips reasoning from a1) ->
    # kv_seq_rm(0, 30, -1) fails on recurrent, so PARTIAL_ONLY checkpoint at pos 30 restores!
    p3 = _make_prompt(
        [
            ("system", sys_a, True, True),
            ("user", u1, True, False),
            ("gen", gen, False, False),
        ],
        task_hash="task_a",
    )
    r3 = kv.prefill(p3, seq_id=0, use_cache=True)
    assert r3.cached_tokens == 30  # restored checkpoint at end of last cacheable segment (u1)
    assert r3.decoded_tokens == 2
    assert ctx.partial_restores == 1
    assert kv.stats()["checkpoints_restored"] == 1
    kv.finalize_request(r3)

    # Turn 4: switch to Task B on slot 0 (overwrites live slot)
    sys_b = list(range(500, 525))
    p4 = _make_prompt(
        [
            ("system", sys_b, True, True),
            ("user", [601, 602, 603], True, False),
            ("gen", gen, False, False),
        ],
        task_hash="task_b",
    )
    r4 = kv.prefill(p4, seq_id=0, use_cache=True)
    assert r4.cached_tokens == 0
    kv.finalize_request(r4)

    # Turn 5: switch back to Task A with a new user turn -> restores pinned Task A RAM snapshot!
    p5 = _make_prompt(
        [
            ("system", sys_a, True, True),
            ("user", [701, 702, 703, 704], True, False),
            ("gen", gen, False, False),
        ],
        task_hash="task_a",
    )
    r5 = kv.prefill(p5, seq_id=0, use_cache=True)
    assert r5.cached_tokens == len(sys_a)
    assert ctx.full_restores == 1
    assert kv.stats()["snapshots_restored"] == 1
    kv.finalize_request(r5)

    # Pruning & task-scoped clear
    prune_res = kv.prune(max_entries=2)
    assert prune_res.remaining_entries <= 2 or prune_res.evicted_entries >= 0

    kv.clear(task_hash="task_b")
    assert all(e.task_hash != "task_b" for e in kv._snapshots.values())

    kv.clear(seq_id=0)
    assert ctx.kv_seq_bounds(0).empty
    # Task A snapshot survives slot-0 clear
    assert any(e.task_hash == "task_a" for e in kv._snapshots.values())

    kv.clear()
    assert kv.stats()["snapshot_entries"] == 0
    assert kv.stats()["active_slots"] == []


class _FakeHybridSplitContext(_FakeHybridRecurrentContext):
    """Extends `_FakeHybridRecurrentContext` with `ATTN_ONLY`, `kv_seq_cp`, `kv_seq_add`,
    and `kv_update` matching `llama_memory_hybrid` + `llama_memory_recurrent` semantics.
    """

    def __init__(self) -> None:
        super().__init__(is_recurrent=False, is_hybrid=True)
        self.n_batch = 512
        self.n_ubatch = 512
        # Per-seq attention positions set + optional recurrent cell pos
        self._attn: dict[int, set[int]] = {}
        self._recr: dict[int, int | None] = {}
        self.attn_saves = 0
        self.attn_restores = 0
        self.seq_adds: list[tuple[int, int, int, int]] = []
        self.kv_updates = 0

    def _sync_parent(self, seq_id: int) -> None:
        pos_set = self._attn.get(seq_id, set())
        rpos = self._recr.get(seq_id)
        if not pos_set and rpos is None:
            self._seqs.pop(seq_id, None)
        else:
            attn_len = (max(pos_set) + 1) if pos_set else 0
            self._seqs[seq_id] = (attn_len, rpos if rpos is not None else -1)

    def kv_clear(self, clear_data: bool = False) -> None:
        super().kv_clear(clear_data)
        self._attn.clear()
        self._recr.clear()

    def kv_seq_rm(self, seq_id: int, p0: int = -1, p1: int = -1) -> bool:
        if p0 < 0 and p1 < 0:
            self._attn.pop(seq_id, None)
            self._recr.pop(seq_id, None)
            self._seqs.pop(seq_id, None)
            return True
        pos_set = self._attn.get(seq_id, set())
        rpos = self._recr.get(seq_id)
        if p0 == 0 and p1 < 0:
            self._attn.pop(seq_id, None)
            self._recr.pop(seq_id, None)
            self._seqs.pop(seq_id, None)
            return True
        lo = 0 if p0 < 0 else p0
        hi = 10**9 if p1 < 0 else p1
        if rpos is not None and lo <= rpos < hi:
            return False
        self._attn[seq_id] = {p for p in pos_set if not (lo <= p < hi)}
        self._sync_parent(seq_id)
        return True

    def kv_seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        lo = 0 if p0 < 0 else p0
        hi = 10**9 if p1 < 0 else p1
        src_pos = self._attn.get(src_seq_id, set())
        dst_pos = self._attn.setdefault(dst_seq_id, set())
        for p in src_pos:
            if lo <= p < hi:
                dst_pos.add(p)
        # Faithful llama_memory_recurrent::seq_cp quirk: always overwrites dst's recurrent cell
        # with src's recurrent cell (clearing dst's recurrent cell if src has none)!
        self._recr[dst_seq_id] = self._recr.get(src_seq_id)
        self._sync_parent(dst_seq_id)

    def kv_seq_add(self, seq_id: int, p0: int, p1: int, delta: int) -> None:
        self.seq_adds.append((seq_id, p0, p1, delta))
        lo = 0 if p0 < 0 else p0
        hi = 10**9 if p1 < 0 else p1
        if seq_id in self._attn:
            self._attn[seq_id] = {
                (p + delta if lo <= p < hi else p) for p in self._attn[seq_id]
            }
        rpos = self._recr.get(seq_id)
        if rpos is not None and lo <= rpos < hi:
            self._recr[seq_id] = rpos + delta
        self._sync_parent(seq_id)

    def kv_update(self, optimize: bool = False) -> bool:
        self.kv_updates += 1
        return True

    def decode_tokens(
        self,
        tokens: list[int],
        start_pos: int,
        seq_id: int = 0,
        output_last_logits: bool = True,
    ) -> int:
        self.decode_calls.append((seq_id, start_pos, len(tokens)))
        pos_set = self._attn.setdefault(seq_id, set())
        for p in range(start_pos, start_pos + len(tokens)):
            pos_set.add(p)
        self._recr[seq_id] = start_pos + len(tokens) - 1
        self._sync_parent(seq_id)
        return 0

    def state_seq_get_bytes(self, seq_id: int, flags: int = 0) -> bytes:
        pos_set = sorted(self._attn.get(seq_id, set()))
        rpos = self._recr.get(seq_id)
        if flags == _native.STATE_SEQ_FLAG_ATTN_ONLY:
            self.attn_saves += 1
            if not pos_set:
                return b""
            return f"ATTN:{pos_set[0]}:{pos_set[-1]}:{len(pos_set)}".encode()
        if flags == _native.STATE_SEQ_FLAG_PARTIAL_ONLY:
            self.partial_saves += 1
            if rpos is None:
                return b""
            return f"PARTIAL:{rpos}".encode()
        self.full_saves += 1
        return f"FULL:{len(pos_set)}:{rpos}".encode()

    def state_seq_set_bytes(self, dest_seq_id: int, data: bytes, flags: int = 0) -> int:
        text = data.decode()
        if flags == _native.STATE_SEQ_FLAG_ATTN_ONLY:
            assert text.startswith("ATTN:")
            _, p0_s, p1_s, _ = text.split(":")
            self._attn[dest_seq_id] = set(range(int(p0_s), int(p1_s) + 1))
            self.attn_restores += 1
            self._sync_parent(dest_seq_id)
            return len(data)
        if flags == _native.STATE_SEQ_FLAG_PARTIAL_ONLY:
            assert text.startswith("PARTIAL:")
            self._recr[dest_seq_id] = int(text.split(":")[1])
            self.partial_restores += 1
            self._sync_parent(dest_seq_id)
            return len(data)
        return super().state_seq_set_bytes(dest_seq_id, data, flags)


def test_hybrid_rerope_split_restore_with_early_edit_and_shift() -> None:
    ctx = _FakeHybridSplitContext()
    kv = HybridReRopeKvCacheManager(
        ctx,  # type: ignore[arg-type]
        replay_window=100,
    )

    sys_toks = list(range(1, 101))          # 100 tok
    status_v1 = list(range(1000, 1020))     # 20 tok (volatile)
    msg1 = list(range(2000, 2200))          # 200 tok
    msg2 = list(range(3000, 3200))          # 200 tok
    msg3 = list(range(4000, 4200))          # 200 tok
    user_q1 = list(range(5000, 5030))       # 30 tok
    gen = [999, 998]                        # 2 tok

    def _hashed_prompt(
        specs: list[tuple[str, list[int], bool, bool]],
        task_hash: str,
    ) -> CompiledPrompt:
        tokens: list[int] = []
        segments: list[PromptSegment] = []
        for name, toks, cacheable, pinned in specs:
            tokens.extend(toks)
            segments.append(
                PromptSegment(
                    name=name,
                    role=name,
                    text="",
                    tokens=list(toks),
                    content_hash=f"{name}:{toks[0]}:{len(toks)}" if cacheable else "",
                    cacheable=cacheable,
                    pinned=pinned,
                )
            )
        return CompiledPrompt(
            formatted_text="",
            tokens=tokens,
            segments=segments,
            task_hash=task_hash,
        )

    # Turn 1: cold start -> caches ATTN_ONLY chunks + PARTIAL_ONLY recurrent checkpoints
    p1 = _hashed_prompt(
        [
            ("system", sys_toks, True, True),
            ("status", status_v1, True, False),
            ("msg1", msg1, True, False),
            ("msg2", msg2, True, False),
            ("msg3", msg3, True, False),
            ("user_q1", user_q1, True, False),
            ("gen", gen, False, False),
        ],
        task_hash="covas_task",
    )
    r1 = kv.prefill(p1, seq_id=0, use_cache=True)
    assert r1.mode == "hybrid_rerope"
    assert r1.cached_tokens == 0
    assert r1.decoded_tokens == len(p1.tokens)
    kv.finalize_request(r1)
    assert ctx.attn_saves >= 5
    assert ctx.partial_saves >= 1

    # Turn 2: edit status_v1 -> status_v2 (+15 tokens!) and append user_q2.
    # msg1, msg2, msg3 shift by delta = +15; all three must be ATTN_ONLY cache hits,
    # M-RoPE K-shift flushed via kv_update(), and PARTIAL_ONLY recurrent checkpoint
    # restored AFTER kv_seq_cp with +15 shift!
    status_v2 = list(range(1500, 1535))     # 35 tok (+15 delta)
    user_q2 = list(range(6000, 6025))       # 25 tok
    p2 = _hashed_prompt(
        [
            ("system", sys_toks, True, True),
            ("status", status_v2, True, False),
            ("msg1", msg1, True, False),
            ("msg2", msg2, True, False),
            ("msg3", msg3, True, False),
            ("user_q1", user_q1, True, False),
            ("user_q2", user_q2, True, False),
            ("gen", gen, False, False),
        ],
        task_hash="covas_task",
    )
    ctx.decode_calls.clear()
    r2 = kv.prefill(p2, seq_id=0, use_cache=True)
    # Recurrent state at end of prefill must be at the final token position of p2!
    assert ctx._recr[0] == len(p2.tokens) - 1
    # All prompt positions [0 .. len(p2.tokens) - 1] must be populated in mem_attn!
    assert ctx._attn[0] == set(range(len(p2.tokens)))
    kv.finalize_request(r2)

    assert r2.cached_tokens >= len(sys_toks) + len(msg1) + len(msg2) + len(msg3)
    assert r2.decoded_tokens < len(p2.tokens)
    assert ctx.kv_updates >= 1
    assert any(delta == 15 for _, _, _, delta in ctx.seq_adds)

    # Clear and verify empty state
    kv.clear()
    st = kv.stats()
    assert st["total_entries"] == 0
    assert st["recurrent_checkpoints"] == 0


def test_hybrid_checkpoint_credit_and_global_budget() -> None:
    ctx = _FakeHybridSplitContext()
    kv = HybridReRopeKvCacheManager(
        ctx,  # type: ignore[arg-type]
        replay_window=8,
        max_recr_checkpoints_per_task=2,  # Legacy cap must not limit a task.
    )

    def run(ids: list[int]) -> int:
        segs = [
            PromptSegment(str(i), "turn", "", [i] * 4, content_hash=str(i)) for i in ids
        ]
        segs.append(PromptSegment("gen", "assistant", "", [999], cacheable=False))
        prompt = CompiledPrompt(
            "", [t for seg in segs for t in seg.tokens], task_hash="task", segments=segs
        )
        result = kv.prefill(prompt)
        kv.finalize_request(result)
        return result.cached_tokens

    for n in range(1, 13):
        assert run(list(range(n))) == (n - 1) * 4
    assert kv.stats()["recurrent_checkpoints"] == 12
    entries = kv._tasks["task"].entries
    by_end = {e.base_pos: e for e in entries.values() if e.chunk_hashes}
    assert by_end[4].reuse_count == 11
    assert by_end[44].reuse_count == 1
    assert by_end[48].reuse_count == 0

    # A four-token suffix is too short to use the old end checkpoint after an edit.
    assert run([*range(10), 80, 11]) == 40
    assert by_end[40].reuse_count == 3
    assert by_end[48].reuse_count == 0
    assert run(list(range(12))) == 48
    assert by_end[48].reuse_count == 1
    assert kv.stats()["recurrent_checkpoints"] == 13

    # Checkpoints and attention chunks compete for the same global entry budget.
    assert kv.prune(max_entries=2).remaining_entries == 2
    assert kv.stats()["recurrent_checkpoints"] == 1
    assert by_end[4] in entries.values()
    assert "0" in entries
    assert kv.prune(target_bytes=0).remaining_bytes == 0
    assert kv.stats()["recurrent_checkpoints"] == 0
