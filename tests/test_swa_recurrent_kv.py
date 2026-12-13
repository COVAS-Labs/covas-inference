from __future__ import annotations

import math
from pathlib import Path

import pytest
from covas_inference import InferenceEngine, _native
from covas_inference.config import ServerSettings
from covas_inference.kv import (
    HybridReRopeKvCacheManager,
    PrefixKvCacheManager,
    ReRopeKvCacheManager,
    probe_recurrent_decay,
)
from covas_inference.prompt import CompiledPrompt, DefaultPromptPipeline, PromptSegment

from tests.helpers.tiny_gguf import write_tiny_gemma2_swa_gguf, write_tiny_llama_gguf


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


async def test_swa_model_introspection_and_auto_fallback(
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
    fallback_engine = InferenceEngine.from_settings(settings)
    try:
        st = await fallback_engine.kv_status()
        assert st["mode"] == "prefix"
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
    assert st1["checkpoints_captured"] >= 2  # first segment and prompt end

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
    # Must restore the FLIGHT prefix snapshot from RAM!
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


@pytest.fixture()
def hybrid_ctx(tmp_path: Path) -> _native.Context:
    path = write_tiny_llama_gguf(tmp_path / "lfm2.gguf", n_ctx=4096, hybrid=True)
    model = _native.Model.load(_native.ModelConfig(str(path), n_gpu_layers=0))
    return _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=4096,
            n_seq_max=2,
            kv_unified=True,
            n_batch=128,
            n_ubatch=64,
        ),
    )


def test_native_recurrent_decay_probe(hybrid_ctx: _native.Context) -> None:
    window, curve = probe_recurrent_decay(hybrid_ctx, distances=[0, 64, 128])
    assert window == 128
    assert set(curve) == {0, 64, 128}
    assert hybrid_ctx.kv_seq_bounds(0).empty


def test_rerope_rejects_hybrid_models(hybrid_ctx: _native.Context) -> None:
    assert hybrid_ctx.memory_can_shift()
    with pytest.raises(RuntimeError, match="recurrent or hybrid"):
        ReRopeKvCacheManager(hybrid_ctx)


def _hybrid_prompt(*chunks: tuple[int, int]) -> CompiledPrompt:
    segments = [
        PromptSegment(str(token), "turn", "", [token] * length, content_hash=f"{token}-{length}")
        for token, length in chunks
    ]
    segments.append(PromptSegment("gen", "assistant", "", [259, 250], cacheable=False))
    return CompiledPrompt(
        "", [t for seg in segments for t in seg.tokens], str(chunks[0][0]), segments
    )


def test_hybrid_append_rollback_and_mode_switch_with_checkpoints_and_snapshots(
    hybrid_ctx: _native.Context,
) -> None:
    kv = PrefixKvCacheManager(hybrid_ctx)

    def run(prompt: CompiledPrompt) -> int:
        result = kv.prefill(prompt)
        assert result.decoded_tokens + result.cached_tokens == len(prompt.tokens)
        kv.finalize_request(result)
        return result.cached_tokens

    first = _hybrid_prompt((10, 20), (11, 10))
    assert run(first) == 0
    cold_logits = hybrid_ctx.get_logits(-1)
    assert kv.stats()["checkpoints_captured"] >= 2
    assert kv.stats()["snapshots_stored"] == 1
    generated = [42] * 15
    assert hybrid_ctx.decode_tokens(generated, len(first.tokens), seq_id=0) == 0
    kv.commit_tokens(0, generated)
    appended = _hybrid_prompt((10, 20), (11, 10), (259, 1), (250, 1), (42, 15), (12, 8))
    assert run(appended) == 47
    assert kv.stats()["checkpoints_restored"] == 0
    assert run(first) == 30
    assert _max_abs_diff(cold_logits, hybrid_ctx.get_logits(-1)) < 1e-3
    assert kv.stats()["checkpoints_restored"] == 1
    assert run(_hybrid_prompt((20, 20), (13, 10))) == 0
    assert run(_hybrid_prompt((10, 20), (14, 10))) == 20
    assert kv.stats()["snapshots_restored"] == 1
    assert kv.prune(max_entries=1, task_hash="20").evicted_entries == 1
    kv.clear(0)
    assert hybrid_ctx.kv_seq_bounds(0).empty
    assert [s["task_hash"] for s in kv.stats()["snapshots"]] == ["10"]
    kv.clear()
    assert not kv.stats()["snapshots"]
    assert not kv.stats()["active_slots"]


def test_hybrid_rerope_split_restore_with_early_edit_and_shift(hybrid_ctx: _native.Context) -> None:
    kv = HybridReRopeKvCacheManager(hybrid_ctx, replay_window=16)
    history = [(30, 200), (40, 200), (50, 200), (60, 30)]
    first = _hybrid_prompt((10, 100), (20, 20), *history)
    cold = kv.prefill(first)
    assert cold.mode == "hybrid_rerope"
    assert cold.cached_tokens == 0
    assert cold.decoded_tokens == len(first.tokens)
    kv.finalize_request(cold)
    edited = _hybrid_prompt((10, 100), (21, 35), *history, (70, 25))
    result = kv.prefill(edited)
    assert hybrid_ctx.kv_seq_bounds(0).pos_max == len(edited.tokens) - 1
    assert all(map(math.isfinite, hybrid_ctx.get_logits(-1)))
    kv.finalize_request(result)
    assert result.cached_tokens >= 700
    assert result.decoded_tokens < len(edited.tokens)
    assert any(seg.rerope_shift == 15 for seg in result.segments)
    assert kv.stats()["split_restores"] == 1
    kv.clear()
    assert kv.stats()["total_entries"] == kv.stats()["recurrent_checkpoints"] == 0


def test_hybrid_checkpoint_credit_and_global_budget(hybrid_ctx: _native.Context) -> None:
    kv = HybridReRopeKvCacheManager(
        hybrid_ctx,
        replay_window=8,
        max_recr_checkpoints_per_task=2,  # Legacy cap must not limit a task.
    )

    def run(ids: list[int]) -> int:
        segs = [PromptSegment(str(i), "turn", "", [i] * 4, content_hash=str(i)) for i in ids]
        segs.append(PromptSegment("gen", "assistant", "", [259], cacheable=False))
        prompt = CompiledPrompt(
            "", [t for seg in segs for t in seg.tokens], task_hash="task", segments=segs
        )
        result = kv.prefill(prompt)
        kv.finalize_request(result)
        return result.cached_tokens

    for n in range(1, 13):
        assert run(list(range(n))) == (n - 1) * 4
    assert kv.stats()["recurrent_checkpoints"] == 12

    def by_end() -> dict[int, int]:
        counts = {}
        for checkpoint in kv.stats()["checkpoints"]:
            end = checkpoint["end_pos"]
            counts[end] = counts.get(end, 0) + checkpoint["reuse_count"]
        return counts

    assert by_end()[4] == 11
    assert by_end()[44] == 1
    assert by_end()[48] == 0

    # A four-token suffix is too short to use the old end checkpoint after an edit.
    assert run([*range(10), 80, 11]) == 40
    assert by_end()[40] == 3
    assert by_end()[48] == 0
    assert run(list(range(12))) == 48
    assert by_end()[48] == 1
    assert kv.stats()["recurrent_checkpoints"] == 13

    # Checkpoints and attention chunks compete for the same global entry budget.
    assert kv.prune(max_entries=2).remaining_entries == 2
    assert kv.stats()["recurrent_checkpoints"] == 1
    assert set(by_end()) == {4}
    assert any(b["msg_hash"] == "0" for b in kv.stats()["blocks"])
    assert kv.prune(target_bytes=0).remaining_bytes == 0
    assert kv.stats()["recurrent_checkpoints"] == 0
