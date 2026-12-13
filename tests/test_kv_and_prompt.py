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
    assert raw.metadata["mode"] == "completion"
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

    # 1. Cold start: 0 cached tokens
    p1 = pipeline.compile_text("abcdefg", add_special=True)
    plan1 = kv.prepare(p1, seq_id=0, use_cache=True)
    assert plan1.matched_prefix_tokens == 0
    assert plan1.start_pos == 0
    assert plan1.tokens_to_decode == p1.tokens
    assert ctx.decode_tokens(plan1.tokens_to_decode, plan1.start_pos, seq_id=0) == 0
    kv.commit_tokens(0, plan1.tokens_to_decode)

    # 2. Extended prompt with shared prefix: reuses all of p1
    p2 = pipeline.compile_text("abcdefghijk", add_special=True)
    plan2 = kv.prepare(p2, seq_id=0, use_cache=True)
    assert plan2.matched_prefix_tokens == len(p1.tokens)
    assert plan2.start_pos == len(p1.tokens)
    assert plan2.tokens_to_decode == p2.tokens[len(p1.tokens) :]
    assert ctx.decode_tokens(plan2.tokens_to_decode, plan2.start_pos, seq_id=0) == 0
    kv.commit_tokens(0, plan2.tokens_to_decode)

    # 3. Exact 100% repeat: must back off by 1 token so logits are recalculated
    plan3 = kv.prepare(p2, seq_id=0, use_cache=True)
    assert plan3.matched_prefix_tokens == len(p2.tokens) - 1
    assert len(plan3.tokens_to_decode) == 1
    assert ctx.decode_tokens(plan3.tokens_to_decode, plan3.start_pos, seq_id=0) == 0
    kv.commit_tokens(0, plan3.tokens_to_decode)

    # 4. Diverging suffix: trims tail back to common prefix
    p3 = pipeline.compile_text("abcdXYZ", add_special=True)
    plan4 = kv.prepare(p3, seq_id=0, use_cache=True)
    assert plan4.matched_prefix_tokens < len(p1.tokens)
    assert plan4.evicted_tokens > 0
    assert ctx.decode_tokens(plan4.tokens_to_decode, plan4.start_pos, seq_id=0) == 0
    kv.commit_tokens(0, plan4.tokens_to_decode)

    # 5. Copy seq 0 -> seq 1
    kv.copy_seq(0, 1)
    assert ctx.kv_seq_bounds(1).pos_max == len(p3.tokens) - 1

    # 6. Sliding window shift on seq 1
    if ctx.memory_can_shift():
        kv.shift_window(1, keep_prefix=1, discard_count=2)
        assert ctx.kv_seq_bounds(1).pos_max == len(p3.tokens) - 3

    # 7. Snapshot & restore RAM + file
    snap = kv.snapshot_seq(0)
    kv.restore_seq(2, snap, p3.tokens)
    assert ctx.kv_seq_bounds(2).pos_max == len(p3.tokens) - 1

    state_file = tmp_path / "kv_slot0.bin"
    assert kv.save_seq_file(str(state_file), 0) > 0
    restored_tokens = kv.load_seq_file(str(state_file), 3)
    assert restored_tokens == p3.tokens

    st = kv.stats()
    assert st["requests_prepared"] == 4
    assert st["total_cached_tokens"] > 0

    kv.clear(0)
    assert ctx.kv_seq_bounds(0).empty
    kv.clear()
    assert kv.stats()["active_slots"] == []
