from __future__ import annotations

import math
from pathlib import Path

import pytest
from covas_inference import _native
from covas_inference.kv import CachePruningConfig, ReRopeKvCacheManager
from covas_inference.prompt import CompiledPrompt, DefaultPromptPipeline, hash_message

from tests.helpers.tiny_gguf import write_tiny_llama_gguf


def _entries(mgr: ReRopeKvCacheManager, task_hash: str) -> dict[str, dict]:
    return {b["msg_hash"]: b for b in mgr.stats()["blocks"] if b["task_hash"] == task_hash}


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda i: values[i])


def test_rerope_requires_unified_kv_and_multiple_seqs(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))

    non_unified = _native.Context(
        model,
        _native.ContextConfig(n_ctx=512, n_batch=64, n_ubatch=32, n_seq_max=2, kv_unified=False),
    )
    assert non_unified.kv_unified is False
    with pytest.raises(ValueError, match="kv_unified=True"):
        ReRopeKvCacheManager(non_unified)

    single_seq = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=1, kv_unified=True),
    )
    assert single_seq.kv_unified is True
    with pytest.raises(ValueError, match="n_seq_max >= 2"):
        ReRopeKvCacheManager(single_seq)


@pytest.mark.parametrize("kv_type", ["f16", "q8_0"])
def test_rerope_exact_logit_equivalence(tmp_path: Path, kv_type: str) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / f"tiny-{kv_type}.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_unified=True,
            type_k=kv_type,
            type_v=kv_type,
        ),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    messages = [
        {"role": "system", "content": "You are a helpful task solver."},
        {"role": "user", "content": "First message payload."},
        {"role": "assistant", "content": "First reply payload."},
    ]
    compiled = pipeline.compile_chat(messages, add_generation_prompt=True)

    # Cold pass
    res1 = mgr.prefill(compiled, seq_id=0)
    assert res1.cached_tokens == 0
    assert res1.cache_hits == 0
    assert res1.cache_misses == 3
    logits_cold = ctx.get_logits(-1)
    fin1 = mgr.finalize_request(res1)
    assert fin1.stored_entries == 3

    task_stats = _entries(mgr, compiled.task_hash)
    assert len(task_stats) == 3
    assert all(e["reuse_count"] == 0 for e in task_stats.values())
    expected_starts = [0]
    for seg in compiled.segments[:2]:
        expected_starts.append(expected_starts[-1] + len(seg.tokens))
    assert [e["base_pos"] for e in task_stats.values()] == expected_starts

    # Warm pass: exact position match -> delta=0, zero Re-RoPE work at retrieval or store
    res2 = mgr.prefill(compiled, seq_id=0)
    expected_cached = sum(len(seg.tokens) for seg in compiled.segments if seg.cacheable)
    assert res2.cache_hits == 3
    assert res2.cache_misses == 0
    assert res2.cached_tokens == expected_cached
    assert res2.cache_rerope_ms == 0.0
    for seg_ev in res2.segments:
        if seg_ev.status == "hit":
            assert seg_ev.rerope_shift == 0
            assert seg_ev.cached_base_pos == seg_ev.start_pos
    logits_cached = ctx.get_logits(-1)
    mgr.finalize_request(res2)

    assert _argmax(logits_cached) == _argmax(logits_cold)
    max_diff = max(abs(a - b) for a, b in zip(logits_cold, logits_cached, strict=True))
    tol = 1e-3 if kv_type == "f16" else 1e-2
    assert max_diff < tol

    task_stats_after = _entries(mgr, compiled.task_hash)
    assert all(e["reuse_count"] == 1 for e in task_stats_after.values())


def test_rerope_interleaved_hit_miss_and_shifted_position(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    sys_msg = {"role": "system", "content": "Task alpha system instructions."}
    msg_a = {"role": "user", "content": "Short A"}
    msg_b = {"role": "user", "content": "Reusable block B"}

    c1 = pipeline.compile_chat([sys_msg, msg_a, msg_b], add_generation_prompt=True)
    r1 = mgr.prefill(c1, seq_id=0)
    assert r1.cache_misses == 3
    mgr.finalize_request(r1)

    # Replace msg_a with a longer message; msg_b shifts to a different position and still hits!
    msg_longer = {"role": "user", "content": "Much longer middle message replacing A!"}
    c2 = pipeline.compile_chat([sys_msg, msg_longer, msg_b], add_generation_prompt=True)
    r2 = mgr.prefill(c2, seq_id=0)

    expected_cached = len(c2.segments[0].tokens) + len(c2.segments[2].tokens)
    assert r2.cache_hits == 2
    assert r2.cache_misses == 1
    assert r2.cached_tokens == expected_cached

    logits = ctx.get_logits(-1)
    assert len(logits) == model.info().n_vocab
    assert all(math.isfinite(x) for x in logits)
    mgr.finalize_request(r2)

    entries = _entries(mgr, c1.task_hash)
    assert len(entries) == 4
    assert entries[c1.segments[0].content_hash]["reuse_count"] == 1
    assert entries[c1.segments[2].content_hash]["reuse_count"] == 1
    assert entries[c1.segments[1].content_hash]["reuse_count"] == 0
    assert entries[c2.segments[1].content_hash]["reuse_count"] == 0


def test_rerope_all_hits_without_generation_prompt(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    msgs = [
        {"role": "system", "content": "System root"},
        {"role": "user", "content": "ping"},
    ]
    compiled = pipeline.compile_chat(msgs, add_generation_prompt=False)

    r1 = mgr.prefill(compiled, seq_id=0)
    cold_logits = ctx.get_logits(-1)
    mgr.finalize_request(r1)

    r2 = mgr.prefill(compiled, seq_id=0)
    assert r2.cache_hits == 2
    assert r2.cached_tokens == len(compiled.tokens) - 1
    assert r2.decoded_tokens == 1
    warm_logits = ctx.get_logits(-1)
    mgr.finalize_request(r2)

    assert _argmax(warm_logits) == _argmax(cold_logits)


def test_rerope_duplicate_message_in_prompt(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    dup_msg = {"role": "user", "content": "Repeated chunk"}
    compiled = pipeline.compile_chat(
        [
            {"role": "system", "content": "Dup task"},
            dup_msg,
            {"role": "assistant", "content": "ack"},
            dup_msg,
        ],
        add_generation_prompt=True,
    )

    r1 = mgr.prefill(compiled, seq_id=0)
    mgr.finalize_request(r1)

    stats1 = _entries(mgr, compiled.task_hash)
    assert len(stats1) == 3

    r2 = mgr.prefill(compiled, seq_id=0)
    assert r2.cache_hits == 4
    mgr.finalize_request(r2)

    entries = _entries(mgr, compiled.task_hash)
    assert entries[compiled.segments[1].content_hash]["reuse_count"] == 1


def test_rerope_task_isolation_and_clear(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    shared = {"role": "user", "content": "Identical user query"}
    c_task1 = pipeline.compile_chat([{"role": "system", "content": "Task 1"}, shared])
    c_task2 = pipeline.compile_chat([{"role": "system", "content": "Task 2"}, shared])

    r1 = mgr.prefill(c_task1, seq_id=0)
    mgr.finalize_request(r1)

    # Task 2 must NOT hit Task 1's shared user message
    r2 = mgr.prefill(c_task2, seq_id=0)
    assert r2.cache_hits == 0
    assert r2.cached_tokens == 0
    mgr.finalize_request(r2)

    assert mgr.stats()["task_count"] == 2

    # Task 1 repeat hits both messages
    r1_again = mgr.prefill(c_task1, seq_id=0)
    assert r1_again.cache_hits == 2
    mgr.finalize_request(r1_again)

    mgr.clear(task_hash=c_task1.task_hash)
    assert mgr.stats()["task_count"] == 1
    assert _entries(mgr, c_task2.task_hash)

    mgr.clear()
    assert mgr.stats()["task_count"] == 0
    assert mgr.stats()["total_entries"] == 0


def test_rerope_batched_extraction_with_two_seq_slots(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=2, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    compiled = pipeline.compile_chat(
        [
            {"role": "system", "content": "Batch extraction system"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ],
        add_generation_prompt=True,
    )

    r1 = mgr.prefill(compiled, seq_id=0)
    cold_logits = ctx.get_logits(-1)
    mgr.finalize_request(r1)

    assert mgr.stats()["total_entries"] == 4

    r2 = mgr.prefill(compiled, seq_id=0)
    assert r2.cache_hits == 4
    warm_logits = ctx.get_logits(-1)
    mgr.finalize_request(r2)

    assert _argmax(warm_logits) == _argmax(cold_logits)


def test_rerope_timestamps_immutable_insert_vs_last_used(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-ts.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    sys_msg = {"role": "system", "content": "Timestamp task system"}
    msg_a = {"role": "user", "content": "First user message"}
    msg_b = {"role": "user", "content": "Second user message"}
    c1 = pipeline.compile_chat([sys_msg, msg_a])
    mgr.finalize_request(mgr.prefill(c1))
    original = _entries(mgr, c1.task_hash)
    assert len(original) == 2
    for entry in original.values():
        assert entry["first_inserted_at"] == entry["last_used_at"] > 0

    c2 = pipeline.compile_chat([sys_msg, msg_a, msg_b])
    r2 = mgr.prefill(c2)
    assert mgr.finalize_request(r2).cache_total_entries == 3
    entries = _entries(mgr, c1.task_hash)
    for event in r2.segments[:2]:
        assert event.first_inserted_at == original[event.msg_hash]["first_inserted_at"]
        assert event.last_used_at > event.first_inserted_at
        assert entries[event.msg_hash]["last_used_at"] == event.last_used_at
        assert entries[event.msg_hash]["first_inserted_at"] == event.first_inserted_at
    new = entries[c2.segments[2].content_hash]
    assert new["first_inserted_at"] == new["last_used_at"]


def test_rerope_pruning_prefers_keeping_frequently_reused(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-freq.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    cfg = CachePruningConfig(
        max_entries=3,
        target_ratio=1.0,
        recency_weight=1.0,
        frequency_weight=1.0,
        pin_task_root=False,
    )
    mgr = ReRopeKvCacheManager(
        ctx,
        pruning=cfg,
    )

    sys_msg = {"role": "system", "content": "Frequency pruning root"}
    msg_hot = {"role": "user", "content": "Frequently reused message"}
    msg_cold = {"role": "user", "content": "One-off unused message"}
    msg_new = {"role": "user", "content": "Newest incoming message"}

    c1 = pipeline.compile_chat([sys_msg, msg_hot, msg_cold])
    mgr.finalize_request(mgr.prefill(c1, seq_id=0))

    c_hot = pipeline.compile_chat([sys_msg, msg_hot])
    mgr.finalize_request(mgr.prefill(c_hot, seq_id=0))

    c_new = pipeline.compile_chat([sys_msg, msg_new])
    fin = mgr.finalize_request(mgr.prefill(c_new, seq_id=0))
    assert fin.evicted_entries == 1
    assert fin.cache_total_entries == 3

    kept = set(_entries(mgr, c1.task_hash).keys())
    assert c1.segments[2].content_hash not in kept
    assert c1.segments[1].content_hash in kept
    assert c_new.segments[1].content_hash in kept


def test_rerope_pruning_balances_recency_for_stale_frequent_entries(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-decay.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    cfg = CachePruningConfig(
        max_entries=3,
        target_ratio=1.0,
        recency_weight=1.0,
        frequency_weight=0.5,
        recency_half_life_seconds=0,
        recency_half_life_requests=1,
        pin_task_root=False,
    )
    mgr = ReRopeKvCacheManager(
        ctx,
        pruning=cfg,
    )

    sys_msg = {"role": "system", "content": "Decay root"}
    msg_stale = {"role": "user", "content": "Old hot topic"}
    msg_fresh1 = {"role": "user", "content": "Fresh topic one"}
    msg_fresh2 = {"role": "user", "content": "Fresh topic two"}

    c_stale = pipeline.compile_chat([sys_msg, msg_stale])
    for _ in range(6):
        mgr.finalize_request(mgr.prefill(c_stale, seq_id=0))

    # Ten half-lives later, msg_stale has negligible recency despite reuse_count=5.
    for _ in range(10):
        mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg])))
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_fresh1]), seq_id=0))
    fin = mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_fresh2]), seq_id=0))

    assert fin.evicted_entries == 1
    kept = set(_entries(mgr, c_stale.task_hash).keys())
    assert c_stale.segments[1].content_hash not in kept
    assert pipeline.compile_chat([sys_msg, msg_fresh1]).segments[1].content_hash in kept
    assert pipeline.compile_chat([sys_msg, msg_fresh2]).segments[1].content_hash in kept


def test_rerope_pruning_reuse_density_breaks_same_recency_ties(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-density.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    cfg = CachePruningConfig(
        max_entries=3,
        target_ratio=1.0,
        recency_weight=1.0,
        frequency_weight=1.0,
        recency_half_life_seconds=0,
        recency_half_life_requests=10,
        pin_task_root=False,
    )
    mgr = ReRopeKvCacheManager(
        ctx,
        pruning=cfg,
    )

    sys_msg = {"role": "system", "content": "Density root"}
    msg_old = {"role": "user", "content": "Old sparsely reused"}
    msg_young = {"role": "user", "content": "Young densely reused"}
    msg_trigger = {"role": "user", "content": "Fourth trigger entry"}

    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_old]), seq_id=0))
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_old]), seq_id=0))

    for _ in range(50):
        mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg])))
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_young]), seq_id=0))
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_young]), seq_id=0))
    # Same last_used timestamp and reuse_count=2 for both msg_old and msg_young:
    mgr.finalize_request(
        mgr.prefill(pipeline.compile_chat([sys_msg, msg_old, msg_young]), seq_id=0)
    )

    task_entries = _entries(mgr, pipeline.compile_chat([sys_msg]).task_hash)
    old_entry = task_entries[pipeline.compile_chat([sys_msg, msg_old]).segments[1].content_hash]
    young_entry = task_entries[pipeline.compile_chat([sys_msg, msg_young]).segments[1].content_hash]
    assert old_entry["reuse_count"] == young_entry["reuse_count"] == 2
    assert old_entry["last_used_at"] == young_entry["last_used_at"]
    assert old_entry["first_inserted_at"] < young_entry["first_inserted_at"]
    assert young_entry["retention_score"] > old_entry["retention_score"]

    fin = mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_trigger]), seq_id=0))
    # One sighting loses to both proven entries. A second sighting inherits the
    # rejected entry's history and displaces the less frequently reused chunk.
    assert fin.evicted_entries == fin.stored_entries == 0
    assert mgr.stats()["ghost_entries"] == 1
    fin = mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, msg_trigger]), seq_id=0))
    assert fin.evicted_entries == fin.stored_entries == 1
    task_entries = _entries(mgr, pipeline.compile_chat([sys_msg]).task_hash)
    trigger = task_entries[pipeline.compile_chat([sys_msg, msg_trigger]).segments[1].content_hash]
    assert trigger["reuse_count"] == 1
    assert trigger["first_inserted_at"] < trigger["last_used_at"]
    assert pipeline.compile_chat([sys_msg, msg_old]).segments[1].content_hash not in task_entries
    assert pipeline.compile_chat([sys_msg, msg_young]).segments[1].content_hash in task_entries


def test_rerope_global_budget_oversized_and_manual_prune(
    tmp_path: Path,
) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-policy.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)

    # 1. Config validation
    with pytest.raises(ValueError, match="max_bytes"):
        CachePruningConfig(max_bytes=-1)
    with pytest.raises(ValueError, match="target_ratio"):
        CachePruningConfig(target_ratio=0.0)
    with pytest.raises(ValueError, match="target_ratio"):
        CachePruningConfig(target_ratio=1.2)
    with pytest.raises(ValueError, match="cannot both be 0"):
        CachePruningConfig(recency_weight=0.0, frequency_weight=0.0)

    # 2. Legacy pin and watermark settings do not reserve any capacity.
    cfg = CachePruningConfig(
        max_entries=4,
        target_ratio=0.5,  # soft_entries=2, hard_entries=4
        pin_task_root=True,
    )
    mgr = ReRopeKvCacheManager(
        ctx,
        pruning=cfg,
    )
    sys_msg = {"role": "system", "content": "Pinned system root"}
    m1 = {"role": "user", "content": "Msg one"}
    m2 = {"role": "user", "content": "Msg two"}
    m3 = {"role": "user", "content": "Msg three"}
    m4 = {"role": "user", "content": "Msg four"}
    task_hash = hash_message(sys_msg["role"], sys_msg["content"])

    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, m1, m2, m3]), seq_id=0))
    fin = mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_msg, m3, m4]), seq_id=0))
    assert fin.evicted_entries == 1
    assert fin.cache_total_entries == 4
    kept = _entries(mgr, task_hash)
    assert kept[pipeline.compile_chat([sys_msg]).segments[0].content_hash]["pinned"] is False
    assert pipeline.compile_chat([sys_msg, m1]).segments[1].content_hash not in kept
    assert pipeline.compile_chat([sys_msg, m3]).segments[1].content_hash in kept
    assert pipeline.compile_chat([sys_msg, m4]).segments[1].content_hash in kept
    assert mgr.prune(max_entries=2, task_hash=task_hash).remaining_entries == 2

    # Add second task to test isolated manual prune + empty-task cleanup
    sys2 = {"role": "system", "content": "Task two root"}
    t2_hash = hash_message(sys2["role"], sys2["content"])
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys2, m1]), seq_id=0))
    assert mgr.stats()["task_count"] == 2
    p_task2 = mgr.prune(max_entries=0, task_hash=t2_hash, include_pinned=True)
    assert p_task2.evicted_entries == 2
    assert not _entries(mgr, t2_hash)
    assert _entries(mgr, task_hash)

    assert mgr.prune(max_entries=0, task_hash=task_hash).remaining_entries == 0

    # 3. Discard just enough state to fit the budget.
    ctx.kv_clear(False)
    age_mgr = ReRopeKvCacheManager(
        ctx,
        pruning=CachePruningConfig(
            max_entries=3,
            target_ratio=0.5,  # soft=1, hard=3
            min_age_seconds=50.0,
            pin_task_root=False,
        ),
    )
    age_mgr.finalize_request(age_mgr.prefill(pipeline.compile_chat([m1]), seq_id=0))
    age_mgr.finalize_request(age_mgr.prefill(pipeline.compile_chat([sys_msg, m2]), seq_id=0))
    fin_age = age_mgr.finalize_request(age_mgr.prefill(pipeline.compile_chat([m3]), seq_id=0))
    assert fin_age.evicted_entries == 1
    assert fin_age.cache_total_entries == 3

    # 4. Oversized single entry skip guard
    small_compiled = pipeline.compile_chat([sys_msg])
    probe_mgr = ReRopeKvCacheManager(ctx)
    probe_mgr.finalize_request(probe_mgr.prefill(small_compiled, seq_id=0))
    small_bytes = probe_mgr.stats()["total_bytes"]

    long_msg = {"role": "user", "content": " ".join(f"word{i}" for i in range(12))}
    capped_mgr = ReRopeKvCacheManager(
        ctx,
        pruning=CachePruningConfig(max_bytes=small_bytes + 32),
    )
    capped_mgr.finalize_request(capped_mgr.prefill(small_compiled, seq_id=0))
    fin_big = capped_mgr.finalize_request(
        capped_mgr.prefill(pipeline.compile_chat([sys_msg, long_msg]), seq_id=0)
    )
    assert fin_big.stored_entries == 0
    assert fin_big.cache_total_entries == 1
    assert small_compiled.segments[0].content_hash in _entries(capped_mgr, small_compiled.task_hash)


def test_rerope_negative_and_positive_delta_shift(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)
    mgr = ReRopeKvCacheManager(ctx)

    sys_msg = {"role": "system", "content": "Delta shift task system."}
    doc_a = {"role": "user", "content": "Alpha document with several extra words inside."}
    doc_b = {"role": "user", "content": "Beta doc."}

    c1 = pipeline.compile_chat([sys_msg, doc_a, doc_b], add_generation_prompt=True)
    r1 = mgr.prefill(c1, seq_id=0)
    mgr.finalize_request(r1)

    # Swap doc_b before doc_a: doc_b needs negative delta, doc_a needs positive delta
    c2 = pipeline.compile_chat([sys_msg, doc_b, doc_a], add_generation_prompt=True)
    r2 = mgr.prefill(c2, seq_id=0)
    assert r2.cache_hits == 3
    assert r2.cache_misses == 0
    assert r2.cache_rerope_ms > 0.0
    assert r2.segments[0].rerope_shift == 0
    assert r2.segments[1].rerope_shift < 0
    assert r2.segments[1].cached_base_pos == len(c1.segments[0].tokens) + len(c1.segments[1].tokens)
    assert r2.segments[2].rerope_shift > 0
    assert r2.segments[2].cached_base_pos == len(c1.segments[0].tokens)
    logits = ctx.get_logits(-1)
    assert all(math.isfinite(x) for x in logits)
    mgr.finalize_request(r2)

    # Attention-sink guard: a non-zero base_pos entry must NOT be shifted down to position 0,
    # while the subsequent segment (pos > 0) still shifts cleanly with a negative delta.
    c_zero = CompiledPrompt(
        formatted_text=c1.segments[2].text + c1.segments[1].text + c1.segments[3].text,
        tokens=[
            *c1.segments[2].tokens,
            *c1.segments[1].tokens,
            *c1.segments[3].tokens,
        ],
        task_hash=c1.task_hash,
        segments=[c1.segments[2], c1.segments[1], c1.segments[3]],
    )
    r3 = mgr.prefill(c_zero, seq_id=0)
    assert r3.cache_hits == 1
    assert r3.segments[0].start_pos == 0
    assert r3.segments[0].status == "miss"
    assert r3.segments[1].status == "hit"
    assert r3.segments[1].rerope_shift < 0
    logits_zero = ctx.get_logits(-1)
    assert all(math.isfinite(x) for x in logits_zero)
    mgr.finalize_request(r3)


def test_rerope_max_tokens_per_chunk_splitting_and_partial_reuse(
    tmp_path: Path,
) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_chunk.gguf", n_ctx=512)
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path)))
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=512,
            n_batch=128,
            n_ubatch=64,
            n_seq_max=4,
            kv_unified=True,
        ),
    )
    pipeline = DefaultPromptPipeline(model)

    # Default is 256; negative raises ValueError
    default_mgr = ReRopeKvCacheManager(ctx)
    assert default_mgr.stats()["max_tokens_per_chunk"] == 256
    with pytest.raises(ValueError, match="max_tokens_per_chunk"):
        ReRopeKvCacheManager(ctx, max_tokens_per_chunk=-1)

    # Use a small chunk limit (24) to force splitting on a ~70-token message
    mgr = ReRopeKvCacheManager(ctx, max_tokens_per_chunk=24)
    assert mgr.stats()["max_tokens_per_chunk"] == 24

    sys_msg = {"role": "system", "content": "Be brief."}
    long_prefix = "Alpha beta gamma delta epsilon zeta eta theta. "
    long_msg_v1 = {"role": "user", "content": long_prefix + "Ending version one."}
    long_msg_v2 = {"role": "user", "content": long_prefix + "Ending version TWO!"}

    c1 = pipeline.compile_chat([sys_msg, long_msg_v1], add_generation_prompt=True)
    user_len = len(c1.segments[1].tokens)
    assert user_len > 48
    expected_chunks = math.ceil(user_len / 24)

    r1 = mgr.prefill(c1, seq_id=0)
    f1 = mgr.finalize_request(r1)
    logits_cold = ctx.get_logits(-1)

    # Stored entries = 1 (system) + expected_chunks (split user message)
    assert f1.stored_entries == 1 + expected_chunks
    task_entries = _entries(mgr, c1.task_hash).values()
    assert len(task_entries) == 1 + expected_chunks
    assert all(e["n_tokens"] <= 24 for e in task_entries)
    chunk_events = [s for s in r1.segments if "#chunk" in s.name]
    assert len(chunk_events) == expected_chunks
    assert all(s.n_tokens <= 24 for s in chunk_events)

    # Exact repeat: all chunks hit and logits match cold prefill
    r2 = mgr.prefill(c1, seq_id=0)
    assert r2.cache_hits == 1 + expected_chunks
    assert r2.cache_misses == 0
    logits_cached = ctx.get_logits(-1)
    assert max(abs(a - b) for a, b in zip(logits_cold, logits_cached, strict=True)) < 1e-3
    mgr.finalize_request(r2)

    # Edit only the tail of the long message: unchanged chunks hit, only the edited chunk misses!
    c2 = pipeline.compile_chat([sys_msg, long_msg_v2], add_generation_prompt=True)
    r3 = mgr.prefill(c2, seq_id=0)
    assert r3.cache_hits == 1 + (expected_chunks - 1)
    assert r3.cache_misses == 1
    assert r3.cached_tokens >= len(c1.segments[0].tokens) + 48
    logits_edited = ctx.get_logits(-1)
    assert all(math.isfinite(x) for x in logits_edited)
    mgr.finalize_request(r3)

    # max_tokens_per_chunk=0 disables splitting
    mgr_no_split = ReRopeKvCacheManager(ctx, max_tokens_per_chunk=0)
    r_nosplit = mgr_no_split.prefill(c1, seq_id=0)
    f_nosplit = mgr_no_split.finalize_request(r_nosplit)
    assert f_nosplit.stored_entries == 2  # 1 system + 1 unsplit user message

    # CLI flag wiring check
    from covas_inference.cli import _build_parser, _settings_from_args

    args = _build_parser().parse_args(["--kv-cache-max-tokens-per-chunk", "128"])
    settings = _settings_from_args(args)
    assert settings.kv_cache_max_tokens_per_chunk == 128


def test_rerope_eviction_ranks_all_tasks_together(
    tmp_path: Path,
) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_task_evict.gguf", n_ctx=256)
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    pipeline = DefaultPromptPipeline(model)

    # Budget allows 5 entries (target_ratio=1.0 so we test exact eviction priority).
    mgr = ReRopeKvCacheManager(
        ctx,
        pruning=CachePruningConfig(max_entries=5, target_ratio=1.0, pin_task_root=True),
    )

    sys_a = {"role": "system", "content": "Task A system"}
    sys_b = {"role": "system", "content": "Task B system"}
    a_oneshot = {"role": "user", "content": "One-shot telemetry A"}
    a_keep = {"role": "user", "content": "Active turn A"}
    b_live = {"role": "user", "content": "Active turn B"}
    a_new = {"role": "user", "content": "Next turn A"}

    # 1. Task B runs with [sys_b, b_live] (2 entries, both live on Task B)
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_b, b_live]), seq_id=0))

    # 2. Task A runs with [sys_a, a_oneshot, a_keep] (total 5 entries)
    mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_a, a_oneshot, a_keep]), seq_id=0))

    # The oldest item is B's system message, even though A introduced the new chunk.
    fin = mgr.finalize_request(mgr.prefill(pipeline.compile_chat([sys_a, a_keep, a_new]), seq_id=0))
    assert fin.evicted_entries == 1
    tb_hash = hash_message(sys_b["role"], sys_b["content"])
    ta_hash = hash_message(sys_a["role"], sys_a["content"])
    assert pipeline.compile_chat([sys_b, b_live]).segments[1].content_hash in _entries(mgr, tb_hash)
    assert pipeline.compile_chat([sys_b]).segments[0].content_hash not in _entries(mgr, tb_hash)
    assert pipeline.compile_chat([sys_a, a_oneshot]).segments[1].content_hash in _entries(
        mgr, ta_hash
    )


def test_find_gemma4_tool_spans(tmp_path: Path) -> None:
    path = write_tiny_llama_gguf(tmp_path / "gemma-template.gguf")
    pipeline = DefaultPromptPipeline(_native.Model.load(_native.ModelConfig(str(path))))
    text = (
        "<bos><|turn>system\nYou are COVAS."
        '<|tool>declaration:fire{description:<|"|>shoot<|"|>}<tool|>'
        '<|tool>declaration:holdFire{description:<|"|>stop<|"|>}<tool|>'
        "<turn|>\n"
    )

    def tool_segments(names: list[str]) -> list[str]:
        tools = [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
            for n in names
        ]
        compiled = pipeline.compile_chat(
            [{"role": "system", "content": text}],
            tools=tools,
            custom_template="{{ messages[0].content }}",
            add_generation_prompt=False,
        )
        return [s.text for s in compiled.segments if s.role == "tool_def"]

    assert tool_segments(["fire", "holdFire"]) == [
        '<|tool>declaration:fire{description:<|"|>shoot<|"|>}<tool|>',
        '<|tool>declaration:holdFire{description:<|"|>stop<|"|>}<tool|>',
    ]
    assert not tool_segments(["fire", "wrongName"])


def test_rerope_never_shifts_later_chunks_into_pos0(tmp_path: Path) -> None:
    from covas_inference.prompt import PromptSegment

    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-pos0.gguf", n_ctx=256)
    model = _native.Model.load(_native.ModelConfig(model_path=str(gguf_path), n_gpu_layers=-1))
    ctx = _native.Context(
        model,
        _native.ContextConfig(n_ctx=256, n_batch=64, n_ubatch=32, n_seq_max=4, kv_unified=True),
    )
    mgr = ReRopeKvCacheManager(ctx, max_tokens_per_chunk=0)

    tok_a = model.tokenize("Alpha system sink", add_special=True)
    tok_b = model.tokenize("Beta follow up", add_special=False)
    hash_a = hash_message("system", "Alpha system sink")
    hash_b = hash_message("user", "Beta follow up")

    # Request 1: [A at pos=0, B at pos>0]
    p1 = CompiledPrompt(
        formatted_text="AB",
        tokens=tok_a + tok_b,
        task_hash="shared_task",
        segments=[
            PromptSegment(name="a", role="system", text="A", tokens=tok_a, content_hash=hash_a),
            PromptSegment(name="b", role="user", text="B", tokens=tok_b, content_hash=hash_b),
        ],
    )
    mgr.finalize_request(mgr.prefill(p1, seq_id=0))

    # Request 2: swapped order [B at pos=0, A at pos>0] under same task_hash.
    # B must be recomputed at zero. A can move forward.
    p2 = CompiledPrompt(
        formatted_text="BA",
        tokens=tok_b + tok_a,
        task_hash="shared_task",
        segments=[
            PromptSegment(name="b", role="user", text="B", tokens=tok_b, content_hash=hash_b),
            PromptSegment(name="a", role="system", text="A", tokens=tok_a, content_hash=hash_a),
        ],
    )
    res2 = mgr.prefill(p2, seq_id=0)
    assert res2.cache_hits == 1
    assert res2.cached_tokens == len(tok_a) - 1  # Last token generates logits.
    assert [s.status for s in res2.segments] == ["miss", "hit"]
    assert res2.segments[1].rerope_shift == len(tok_b)
    mgr.finalize_request(res2)
    assert _entries(mgr, "shared_task")[hash_b]["base_pos"] == 0
