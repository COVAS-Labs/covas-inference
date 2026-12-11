from __future__ import annotations

from pathlib import Path

from covas_inference import _native
from covas_inference.api.app import _build_engine_from_settings
from covas_inference.cli import _build_parser, _settings_from_args
from covas_inference.config import ServerSettings
from covas_inference.kv import PrefixKvCacheManager, ReRopeKvCacheManager
from covas_inference.prompt import DefaultPromptPipeline

from tests.helpers.tiny_gguf import write_tiny_gemma2_swa_gguf, write_tiny_llama_gguf


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)


def test_rerope_vram_storage_mixed_migration_and_exact_logits(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_vram.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_unified=True,
            type_k="q8_0",
            type_v="q8_0",
        ),
    )
    pipeline = DefaultPromptPipeline(model)
    kv = ReRopeKvCacheManager(ctx, storage="vram")

    sys_msg = {"role": "system", "content": "You are a helpful navigation assistant."}
    msg_a = {"role": "user", "content": "Alpha sector telemetry nominal."}
    msg_b = {"role": "user", "content": "Bravo sector asteroid belt detected."}
    msg_c = {"role": "user", "content": "Charlie sector docking cleared."}

    # Turn 1: populate VRAM cache
    p1 = pipeline.compile_chat([sys_msg, msg_a, msg_b], add_generation_prompt=True)
    r1 = kv.prefill(p1, seq_id=0, use_cache=True)
    kv.finalize_request(r1)

    st1 = kv.stats()
    assert st1["storage"] == "vram"
    assert st1["vram_bytes"] > 0
    assert st1["total_entries"] >= 3
    assert all(b["storage"] == "vram" for b in st1["blocks"])

    # Turn 2: shift msg_b by inserting msg_c before it -> pure VRAM restore + delta Re-RoPE
    p2 = pipeline.compile_chat([sys_msg, msg_c, msg_b], add_generation_prompt=True)
    r2 = kv.prefill(p2, seq_id=0, use_cache=True)
    logits_vram = ctx.get_logits(-1)
    kv.finalize_request(r2)
    assert r2.cache_hits >= 2

    # Compare against cold prefill on seq 1
    kv.prefill(p2, seq_id=1, use_cache=False)
    logits_cold = ctx.get_logits(-1)
    assert _max_abs_diff(logits_vram, logits_cold) < 5e-2

    # Mixed-tier test: demote msg_b to host RAM while keeping sys_msg in VRAM!
    task = next(iter(kv._tasks.values()))
    entries = list(task.entries.values())
    target_entry = next(e for e in entries if e.base_pos > 0)
    assert target_entry.storage == "vram"
    assert target_entry.vram_bytes > 0

    assert target_entry.move_to_ram() is True
    assert target_entry.storage == "ram"
    assert target_entry.vram_bytes == 0
    assert target_entry.ram_bytes > 0

    st_mixed = kv.stats()
    storages = {b["storage"] for b in st_mixed["blocks"]}
    assert storages == {"ram", "vram"}
    assert st_mixed["ram_bytes"] > 0
    assert st_mixed["vram_bytes"] > 0

    # Prefill p2 again using mixed (VRAM sys_msg + RAM demoted chunk) -> exact match!
    r3 = kv.prefill(p2, seq_id=0, use_cache=True)
    logits_mixed = ctx.get_logits(-1)
    kv.finalize_request(r3)
    assert _max_abs_diff(logits_mixed, logits_vram) < 1e-4

    # Promote the demoted chunk back to VRAM without needing a staging slot!
    assert target_entry.move_to_vram() is True
    assert target_entry.storage == "vram"
    assert target_entry.vram_bytes > 0

    r4 = kv.prefill(p2, seq_id=0, use_cache=True)
    logits_repromoted = ctx.get_logits(-1)
    kv.finalize_request(r4)
    assert _max_abs_diff(logits_repromoted, logits_vram) < 1e-4

    # Clear releases all VRAM blobs cleanly
    kv.clear()
    st_empty = kv.stats()
    assert st_empty["total_entries"] == 0
    assert st_empty["vram_bytes"] == 0


def test_rerope_ram_chunk_promotion_to_vram(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_promote.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    kv = ReRopeKvCacheManager(ctx, storage="ram")

    p1 = pipeline.compile_chat(
        [{"role": "system", "content": "System prompt."}, {"role": "user", "content": "Hello."}],
        add_generation_prompt=True,
    )
    r1 = kv.prefill(p1, seq_id=0, use_cache=True)
    logits_orig = ctx.get_logits(-1)
    kv.finalize_request(r1)

    task = next(iter(kv._tasks.values()))
    for entry in task.entries.values():
        assert entry.storage == "ram"
        assert entry.move_to_vram(ctx, staging_seq_id=1) is True
        assert entry.storage == "vram"
        assert entry.vram_bytes > 0

    r2 = kv.prefill(p1, seq_id=0, use_cache=True)
    logits_vram = ctx.get_logits(-1)
    kv.finalize_request(r2)
    assert _max_abs_diff(logits_vram, logits_orig) < 1e-4
    kv.clear()


def test_prefix_vram_checkpoints_and_snapshots_exact_logits(tmp_path: Path) -> None:
    gguf_path = write_tiny_gemma2_swa_gguf(tmp_path / "tiny_swa_vram.gguf", n_ctx=1024, n_swa=8)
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
    pipeline = DefaultPromptPipeline(model)
    kv = PrefixKvCacheManager(
        ctx,
        storage="vram",
        enable_checkpoints=True,
        enable_prefix_snapshots=True,
    )

    flight_sys = {"role": "system", "content": "MODE: FLIGHT. Tools: throttle, jump, dock."}
    srv_sys = {"role": "system", "content": "MODE: SRV. Tools: drive, turret, cargo_scoop."}

    p_f1 = pipeline.compile_chat(
        [flight_sys, {"role": "user", "content": "Request docking."}],
        add_generation_prompt=True,
    )
    r1 = kv.prefill(p_f1, seq_id=0, use_cache=True)
    kv.finalize_request(r1)
    st1 = kv.stats()
    assert st1["storage"] == "vram"
    assert st1["vram_bytes"] > 0
    assert all(b["storage"] == "vram" for b in st1["blocks"])

    # Overwrite slot 0 with SRV mode
    p_s1 = pipeline.compile_chat(
        [srv_sys, {"role": "user", "content": "Deploy turret."}],
        add_generation_prompt=True,
    )
    r2 = kv.prefill(p_s1, seq_id=0, use_cache=True)
    kv.finalize_request(r2)

    # Restore FLIGHT snapshot from VRAM and verify exact logits against cold prefill
    p_f2 = pipeline.compile_chat(
        [flight_sys, {"role": "user", "content": "Engage frameshift drive."}],
        add_generation_prompt=True,
    )
    r3 = kv.prefill(p_f2, seq_id=0, use_cache=True)
    logits_vram = ctx.get_logits(-1)
    kv.finalize_request(r3)
    assert r3.cached_tokens > 0
    assert kv.stats()["snapshots_restored"] >= 1

    kv.prefill(p_f2, seq_id=1, use_cache=False)
    logits_cold = ctx.get_logits(-1)
    assert _max_abs_diff(logits_vram, logits_cold) < 5e-3

    # Test snapshot demotion RAM -> VRAM
    snap = next(iter(kv._snapshots.values()))
    assert snap.storage == "vram"
    assert snap.move_to_ram() is True
    assert snap.storage == "ram"
    assert snap.move_to_vram() is True
    assert snap.storage == "vram"
    kv.clear()
    assert kv.stats()["vram_bytes"] == 0


def test_cli_and_settings_kv_cache_storage(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_cli_vram.gguf")
    parser = _build_parser()
    args = parser.parse_args(
        ["--model", str(gguf_path), "--kv-cache-storage", "vram", "--n-ctx", "256"]
    )
    settings = _settings_from_args(args)
    assert settings.kv_cache_storage == "vram"

    engine = _build_engine_from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=2,
            kv_cache_mode="rerope",
            kv_cache_storage="vram",
        )
    )
    try:
        assert engine.kv_manager.stats()["storage"] == "vram"
    finally:
        engine.close()
