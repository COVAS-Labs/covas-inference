from __future__ import annotations

from pathlib import Path

import pytest
from covas_inference import _native
from covas_inference.kv import PrefixKvCacheManager
from covas_inference.prompt import DefaultPromptPipeline, hash_message

from tests.helpers.tiny_gguf import write_tiny_llama_gguf


@pytest.fixture()
def tiny_model_and_ctx(tmp_path: Path) -> tuple[_native.Model, _native.Context]:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=128, n_batch=64, n_ubatch=32, n_seq_max=4),
    )
    return model, ctx


def test_default_prompt_pipeline_segmentation(
    tiny_model_and_ctx: tuple[_native.Model, _native.Context],
) -> None:
    model, _ = tiny_model_and_ctx
    pipeline = DefaultPromptPipeline(model)

    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi there!"},
    ]
    compiled = pipeline.compile_chat(messages, add_generation_prompt=True)

    assert "<|im_start|>system" in compiled.formatted_text
    assert "<|im_start|>assistant" in compiled.formatted_text
    assert len(compiled.tokens) > 0
    assert len(compiled.segments) == 3
    assert compiled.segments[0].pinned is False
    assert compiled.segments[-1].cacheable is False

    reconstructed = [tok for seg in compiled.segments for tok in seg.tokens]
    assert reconstructed == compiled.tokens

    raw = pipeline.compile_text("hello raw", add_special=True)
    assert raw.mode == "text"
    assert len(raw.tokens) > 0


def test_task_identity_uses_source_message_before_rendering(
    tiny_model_and_ctx: tuple[_native.Model, _native.Context],
) -> None:
    model, _ = tiny_model_and_ctx
    pipeline = DefaultPromptPipeline(model)
    user = {"role": "user", "content": "Help"}
    system = {"role": "system", "content": "Navigate"}
    first = pipeline.compile_chat([system, user])
    alternate = pipeline.compile_chat(
        [system, user],
        custom_template="Other template {{ messages[-1].content }}",
    )
    assert first.tokens != alternate.tokens
    assert first.task_hash == alternate.task_hash == hash_message("system", "Navigate")
    assert pipeline.compile_chat([user]).task_hash == hash_message("user", "Help")


def test_prefix_kv_cache_manager_lifecycle(
    tiny_model_and_ctx: tuple[_native.Model, _native.Context],
    tmp_path: Path,
) -> None:
    model, ctx = tiny_model_and_ctx
    pipeline = DefaultPromptPipeline(model)
    kv = PrefixKvCacheManager(ctx)

    p1 = pipeline.compile_text("abcdefg")
    p2 = pipeline.compile_text("abcdefghijk")
    p3 = pipeline.compile_text("abcdXYZ")
    for prompt, expected in [
        (p1, 0),
        (p2, len(p1.tokens)),
        (p2, len(p2.tokens) - 1),
        (p3, len(pipeline.compile_text("abcd").tokens)),
    ]:
        result = kv.prefill(prompt)
        assert result.cached_tokens == expected
        assert result.decoded_tokens == len(prompt.tokens) - expected
        assert ctx.get_logits(-1)
        kv.finalize_request(result)

    # 5. Copy seq 0 -> seq 1
    ctx.kv_seq_cp(0, 1)
    assert ctx.kv_seq_bounds(1).pos_max == len(p3.tokens) - 1

    # 6. Sliding window shift on seq 1
    if ctx.memory_can_shift():
        ctx.kv_seq_rm(1, 1, 3)
        ctx.kv_seq_add(1, 3, -1, -2)
        ctx.kv_update(False)
        assert ctx.kv_seq_bounds(1).pos_max == len(p3.tokens) - 3

    # 7. Snapshot & restore RAM + file
    snap = ctx.state_seq_get_bytes(0)
    ctx.state_seq_set_bytes(2, snap)
    assert ctx.kv_seq_bounds(2).pos_max == len(p3.tokens) - 1

    state_file = tmp_path / "kv_slot0.bin"
    assert ctx.state_seq_save_file(str(state_file), 0, p3.tokens) > 0
    restored_tokens = ctx.state_seq_load_file(str(state_file), 3)
    assert restored_tokens == p3.tokens

    st = kv.stats()
    assert st["requests_prepared"] == 4
    assert st["total_cached_tokens"] > 0

    kv.clear(0)
    assert ctx.kv_seq_bounds(0).empty
    kv.clear()
    assert kv.stats()["active_slots"] == []
