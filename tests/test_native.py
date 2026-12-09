from __future__ import annotations

from pathlib import Path

import pytest
from covas_inference import _native

from tests.helpers.tiny_gguf import write_tiny_llama_gguf

REPO_ROOT = Path(__file__).resolve().parents[1]
VOCAB_GGUF = REPO_ROOT / "third_party" / "llama.cpp" / "models" / "ggml-vocab-llama-bpe.gguf"


def test_backend_info_and_vulkan_detection() -> None:
    _native.init_backend()
    _native.set_log_level(_native.LogLevel.WARN)

    info = _native.get_backend_info()
    assert info.llama_version
    assert info.max_devices >= 1
    assert len(info.devices) >= 1
    assert any(d.type == "cpu" for d in info.devices)
    if "Vulkan" in info.system_info:
        assert any(d.type in ("gpu", "igpu") for d in info.devices)


def test_missing_model_raises_runtime_error() -> None:
    with pytest.raises(RuntimeError):
        _native.Model.load(_native.ModelConfig(model_path="/does/not/exist/model.gguf"))


def test_vocab_only_tokenization_roundtrip() -> None:
    assert VOCAB_GGUF.exists(), f"Missing bundled vocab GGUF: {VOCAB_GGUF}"
    model = _native.Model.load(
        _native.ModelConfig(
            model_path=str(VOCAB_GGUF),
            n_gpu_layers=0,
            vocab_only=True,
        )
    )
    info = model.info()
    assert info.n_vocab > 1000

    sample = "Hello covas-inference native tokenizer!"
    tokens = model.tokenize(sample, add_special=False, parse_special=True)
    assert len(tokens) > 0
    assert model.detokenize(tokens, remove_special=False, unparse_special=False) == sample

    pieces = b"".join(model.token_to_piece_bytes(t, 0, False) for t in tokens)
    assert pieces.decode("utf-8") == sample


def test_tiny_gguf_decode_kv_state_and_sampler(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny.gguf")
    model = _native.Model.load(
        _native.ModelConfig(
            model_path=str(gguf_path),
            n_gpu_layers=-1,
        )
    )
    info = model.info()
    assert info.n_layer == 2
    assert info.n_embd == 64
    assert info.n_vocab == 262

    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=1024,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            flash_attn=-1,
        ),
    )
    assert ctx.n_ctx == 1024
    assert ctx.n_seq_max == 4

    tokens = model.tokenize("hello world", add_special=True, parse_special=True)
    assert len(tokens) >= 2

    rc = ctx.decode_tokens(tokens, start_pos=0, seq_id=0, output_last_logits=True)
    assert rc == 0

    bounds = ctx.kv_seq_bounds(0)
    assert not bounds.empty
    assert bounds.pos_min == 0
    assert bounds.pos_max == len(tokens) - 1

    logits = ctx.get_logits(-1)
    assert len(logits) == info.n_vocab

    top_lp = ctx.get_top_logprobs(-1, top_k=5)
    assert len(top_lp) == 5
    assert top_lp[0].logprob <= 0.0
    assert top_lp[0].logprob >= top_lp[-1].logprob

    # Greedy sampling must be deterministic and skip EOG on our synthetic weights
    sampler = _native.Sampler(model, _native.SamplerConfig(temperature=0.0))
    tok1 = sampler.sample(ctx, -1)
    assert not model.is_eog(tok1)

    # Copy sequence 0 -> 1 and verify identical next-token sample on seq 1
    ctx.kv_seq_cp(0, 1, 0, len(tokens) - 1)
    bounds_1 = ctx.kv_seq_bounds(1)
    assert not bounds_1.empty
    assert bounds_1.pos_max == len(tokens) - 2

    last_tok = tokens[-1]
    rc_last = ctx.decode_batch(
        [
            _native.BatchEntry(
                token=last_tok,
                pos=len(tokens) - 1,
                seq_ids=[1],
                output_logits=True,
            )
        ]
    )
    assert rc_last == 0
    sampler2 = sampler.clone()
    sampler2.reset()
    tok_from_seq1 = sampler2.sample(ctx, -1)
    assert tok_from_seq1 == tok1

    # State snapshot in RAM + restore to seq 2
    state_bytes = ctx.state_seq_get_bytes(0)
    assert len(state_bytes) > 0
    nread = ctx.state_seq_set_bytes(2, state_bytes)
    assert nread > 0
    bounds_2 = ctx.kv_seq_bounds(2)
    assert not bounds_2.empty
    assert bounds_2.pos_max == len(tokens) - 1

    # State snapshot to disk + load into seq 3
    state_file = tmp_path / "seq0.state"
    saved = ctx.state_seq_save_file(str(state_file), 0, tokens)
    assert saved > 0
    assert state_file.exists()

    ctx.kv_seq_rm(3, -1, -1)
    loaded_tokens = ctx.state_seq_load_file(str(state_file), 3)
    assert loaded_tokens == tokens
    assert ctx.kv_seq_bounds(3).pos_max == len(tokens) - 1

    # Shift positions via kv_seq_rm + kv_seq_add when memory supports shifting
    if ctx.memory_can_shift():
        assert ctx.kv_seq_rm(0, 1, 3)
        ctx.kv_seq_add(0, 3, -1, -2)
        assert ctx.kv_seq_bounds(0).pos_max == len(tokens) - 3

    ctx.kv_clear(True)
    assert ctx.kv_seq_bounds(0).empty
