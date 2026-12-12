from __future__ import annotations

from pathlib import Path

from covas_inference import _native
from covas_inference.api.app import _build_engine_from_settings
from covas_inference.config import ServerSettings
from covas_inference.kv import (
    KvMemoryProfile,
    probe_kv_memory_profile,
    recommend_kv_cache_bytes,
)

from tests.helpers.tiny_gguf import write_tiny_llama_gguf

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


def test_probe_kv_memory_profile_and_auto_sizing_on_tiny_model(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_sizing.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=512,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=2,
            kv_unified=True,
            type_k="q8_0",
            type_v="q8_0",
        ),
    )

    prof = probe_kv_memory_profile(ctx)
    assert prof.attn_bytes_per_token > 0
    assert prof.recr_checkpoint_bytes == 0
    assert prof.n_ctx == 512
    assert prof.is_hybrid is False
    assert ctx.kv_seq_bounds(0).empty  # probe must leave KV cache completely clean

    rec = recommend_kv_cache_bytes(ctx, storage="ram", profile=prof)
    assert rec.recommended_bytes >= 64 * _MIB
    assert rec.target_tokens == int(512 * 2.0)

    # ServerSettings default (kv_cache_max_bytes=None) triggers auto-sizing
    engine = _build_engine_from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            n_ctx=512,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=2,
        )
    )
    try:
        assert engine.kv_manager.stats()["max_bytes"] >= 64 * _MIB
    finally:
        engine.close()

    # Explicit kv_cache_max_bytes=0 preserves unlimited mode
    engine_unlim = _build_engine_from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            n_ctx=512,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=2,
            kv_cache_max_bytes=0,
        )
    )
    try:
        assert engine_unlim.kv_manager.stats()["max_bytes"] == 0
    finally:
        engine_unlim.close()


def test_recommend_kv_cache_bytes_matches_empirical_model_profiles() -> None:
    # Gemma 4 E4B (29.8 KiB/tok, n_ctx=16384) -> ~768 MiB in RAM
    gemma_e4b = KvMemoryProfile(
        attn_bytes_per_token=29.78 * 1024,
        recr_checkpoint_bytes=0,
        n_ctx=16384,
        is_hybrid=False,
        is_recurrent=False,
        n_swa=512,
        swa_full=True,
    )
    r_e4b = recommend_kv_cache_bytes(
        None, storage="ram", profile=gemma_e4b, available_ram_bytes=32 * _GIB
    )
    assert 640 * _MIB <= r_e4b.recommended_bytes <= 1024 * _MIB

    # Qwen3.5-9B Hybrid (17.03 KiB/tok attn + 50.3 MiB DeltaNet checkpoint) -> ~1.6-1.7 GiB in RAM
    qwen35_9b = KvMemoryProfile(
        attn_bytes_per_token=17.03 * 1024,
        recr_checkpoint_bytes=int(50.3 * _MIB),
        n_ctx=16384,
        is_hybrid=True,
        is_recurrent=False,
        n_swa=0,
        swa_full=True,
    )
    r_q35 = recommend_kv_cache_bytes(
        None, storage="ram", profile=qwen35_9b, available_ram_bytes=32 * _GIB
    )
    assert 1400 * _MIB <= r_q35.recommended_bytes <= 2048 * _MIB
    assert r_q35.recr_budget_bytes > r_q35.attn_budget_bytes

    # Gemma 4 12B QAT (178.5 KiB/tok) in VRAM on 12 GiB card (~2 GiB free after load):
    # Must cap safely below free VRAM to prevent GTT paging!
    gemma_12b = KvMemoryProfile(
        attn_bytes_per_token=178.54 * 1024,
        recr_checkpoint_bytes=0,
        n_ctx=16384,
        is_hybrid=False,
        is_recurrent=False,
        n_swa=1024,
        swa_full=True,
    )
    r_12b_vram_tight = recommend_kv_cache_bytes(
        None, storage="vram", profile=gemma_12b, free_vram_bytes=2 * _GIB
    )
    assert r_12b_vram_tight.capped is True
    assert r_12b_vram_tight.recommended_bytes <= 1024 * _MIB

    # Same model on 24 GiB card (~14 GiB free) gets full ~4.2 GiB RAM-equivalent budget in VRAM!
    r_12b_vram_big = recommend_kv_cache_bytes(
        None, storage="vram", profile=gemma_12b, free_vram_bytes=14 * _GIB
    )
    assert r_12b_vram_big.capped is False
    assert r_12b_vram_big.recommended_bytes >= 4096 * _MIB


def test_shipped_model_profiles_catalog_round_trip() -> None:
    import json

    catalog_path = (
        Path(__file__).resolve().parents[1]
        / "python"
        / "covas_inference"
        / "data"
        / "model_profiles.json"
    )
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert len(data["models"]) >= 6

    for filename, raw in data["models"].items():
        prof = KvMemoryProfile.from_dict(raw, n_ctx=16384)
        assert prof.architecture
        assert prof.n_params > 0
        assert prof.weights_bytes > 0
        assert prof.flops_per_token == 2 * prof.n_params_active
        assert prof.attn_bytes_per_token > 0
        assert raw.get("url", "").startswith("https://huggingface.co/")
        assert "/resolve/main/" in raw.get("url", "")
        assert prof.to_dict()["architecture"] == prof.architecture
        rec = recommend_kv_cache_bytes(
            None, storage="ram", profile=prof, available_ram_bytes=32 * _GIB
        )
        assert rec.recommended_bytes >= 64 * _MIB
        if "Qwen3.5-9B" in filename:
            assert prof.is_hybrid is True
            assert prof.recr_checkpoint_bytes > 40 * _MIB
            assert prof.recommended_kv_mode == "hybrid_rerope"
            assert prof.replay_window is not None
