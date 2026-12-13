from __future__ import annotations

import math
import struct
from pathlib import Path

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_ALIGNMENT = 32

# GGUF metadata value types
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9

# ggml_type::GGML_TYPE_F32
_GGML_TYPE_F32 = 0


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_uint32(key: str, val: int) -> bytes:
    return _pack_string(key) + struct.pack("<II", _TYPE_UINT32, val)


def _kv_float32(key: str, val: float) -> bytes:
    return _pack_string(key) + struct.pack("<If", _TYPE_FLOAT32, val)


def _kv_bool(key: str, val: bool) -> bytes:
    return _pack_string(key) + struct.pack("<I?", _TYPE_BOOL, val)


def _kv_string(key: str, val: str) -> bytes:
    return _pack_string(key) + struct.pack("<I", _TYPE_STRING) + _pack_string(val)


def _kv_array_str(key: str, items: list[str]) -> bytes:
    header = _pack_string(key) + struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_STRING, len(items))
    return header + b"".join(_pack_string(x) for x in items)


def _kv_array_f32(key: str, items: list[float]) -> bytes:
    header = _pack_string(key) + struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_FLOAT32, len(items))
    return header + struct.pack(f"<{len(items)}f", *items)


def _kv_array_i32(key: str, items: list[int]) -> bytes:
    header = _pack_string(key) + struct.pack("<IIQ", _TYPE_ARRAY, _TYPE_INT32, len(items))
    return header + struct.pack(f"<{len(items)}i", *items)


def _align_up(value: int, alignment: int = _ALIGNMENT) -> int:
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _f32_bytes(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def write_tiny_llama_gguf(
    path: Path,
    n_ctx: int = 256,
    chat_template: str = "chatml",
    extra_tokens: list[tuple[str, int]] | None = None,
    *,
    hybrid: bool = False,
) -> Path:
    """Create a two-layer Llama or hybrid LFM2 GGUF for real inference tests."""
    n_embd = 64
    n_head = 2
    n_head_kv = 2
    n_ff = 128
    n_layer = 2

    # SPM vocab: <unk>, <s>, </s>, 256 byte tokens (<0x00>..<0xFF>), <|im_start|>, <|im_end|>
    tokens: list[str] = ["<unk>", "<s>", "</s>"]
    scores: list[float] = [0.0, 0.0, 0.0]
    tok_types: list[int] = [2, 3, 3]  # UNKNOWN, CONTROL, CONTROL

    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(0.0)
        tok_types.append(6)  # BYTE

    tokens.extend(["<|im_start|>", "<|im_end|>", "\u2581"])
    scores.extend([0.0, 0.0, 0.0])
    tok_types.extend([3, 3, 1])  # CONTROL, CONTROL, NORMAL (sentencepiece space)

    if extra_tokens:
        for tok_str, tok_type in extra_tokens:
            tokens.append(tok_str)
            scores.append(0.0)
            tok_types.append(tok_type)

    n_vocab = len(tokens)

    arch = "lfm2" if hybrid else "llama"
    kvs = [
        _kv_string("general.architecture", arch),
        _kv_string("general.name", "covas-tiny-test"),
        _kv_uint32("general.file_type", 0),
        _kv_uint32("general.alignment", _ALIGNMENT),
        _kv_uint32(f"{arch}.vocab_size", n_vocab),
        _kv_uint32(f"{arch}.context_length", n_ctx),
        _kv_uint32(f"{arch}.embedding_length", n_embd),
        _kv_uint32(f"{arch}.block_count", n_layer),
        _kv_uint32(f"{arch}.feed_forward_length", n_ff),
        _kv_uint32(f"{arch}.attention.head_count", n_head),
        _kv_array_i32("lfm2.attention.head_count_kv", [n_head_kv, 0])
        if hybrid
        else _kv_uint32("llama.attention.head_count_kv", n_head_kv),
        _kv_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5),
        _kv_uint32(f"{arch}.rope.dimension_count", n_embd // n_head),
        _kv_float32(f"{arch}.rope.freq_base", 10000.0),
        _kv_string("tokenizer.ggml.model", "llama"),
        _kv_array_str("tokenizer.ggml.tokens", tokens),
        _kv_array_f32("tokenizer.ggml.scores", scores),
        _kv_array_i32("tokenizer.ggml.token_type", tok_types),
        _kv_uint32("tokenizer.ggml.bos_token_id", 1),
        _kv_uint32("tokenizer.ggml.eos_token_id", 2),
        _kv_uint32("tokenizer.ggml.unknown_token_id", 0),
        _kv_uint32("tokenizer.ggml.eot_token_id", 260),
        _kv_bool("tokenizer.ggml.add_bos_token", True),
        _kv_bool("tokenizer.ggml.add_eos_token", False),
        _kv_bool("tokenizer.ggml.add_space_prefix", False),
        _kv_string("tokenizer.chat_template", chat_template),
    ]

    if hybrid:
        # LFM2 uses a convolution in layers with zero KV heads.
        kvs.append(_kv_uint32("lfm2.shortconv.l_cache", 3))

    tensor_specs: list[tuple[str, tuple[int, ...], bytes]] = []

    def add_tensor(name: str, dims: tuple[int, ...], values: list[float]) -> None:
        tensor_specs.append((name, dims, _f32_bytes(values)))

    # token_embd.weight shape: [n_embd, n_vocab]
    tok_embd = []
    for tok_idx in range(n_vocab):
        for dim_idx in range(n_embd):
            if dim_idx == 0:
                tok_embd.append(1.0)
            else:
                tok_embd.append(0.05 * math.sin((tok_idx + 1) * 0.37 + dim_idx * 0.19))
    add_tensor("token_embd.weight", (n_embd, n_vocab), tok_embd)

    # output_norm.weight shape: [n_embd]
    add_tensor(
        "token_embd_norm.weight" if hybrid else "output_norm.weight", (n_embd,), [1.0] * n_embd
    )

    # output.weight shape: [n_embd, n_vocab]
    # Give printable ASCII byte tokens ('a'..'z', ' ') positive alignment with channel 0
    # and special tokens negative alignment so greedy sampling yields readable ASCII text.
    out_w = []
    printable_ascii = set(range(ord("a"), ord("z") + 1)) | {ord(" ")}
    for tok_idx in range(n_vocab):
        byte_val = tok_idx - 3
        is_special = tok_idx in (0, 1, 2, 259, 260)
        is_printable = (0 <= byte_val < 256 and byte_val in printable_ascii) or tok_idx == 261
        for dim_idx in range(n_embd):
            if dim_idx == 0:
                if is_special:
                    out_w.append(-5.0)
                elif is_printable:
                    out_w.append(2.0 + 0.005 * (byte_val % 13))
                else:
                    out_w.append(-1.0)
            else:
                out_w.append(0.15 * math.cos((tok_idx + 3) * 0.23 + dim_idx * 0.41))
    add_tensor("output.weight", (n_embd, n_vocab), out_w)

    def mat_values(rows: int, cols: int, seed: float) -> list[float]:
        return [
            0.02 * math.sin(seed + (r * 0.13) + (c * 0.07))
            for r in range(rows)
            for c in range(cols)
        ]

    for layer in range(n_layer):
        p = f"blk.{layer}"
        add_tensor(f"{p}.attn_norm.weight", (n_embd,), [1.0] * n_embd)
        if hybrid and layer == 1:
            add_tensor(f"{p}.shortconv.conv.weight", (3, n_embd), mat_values(3, n_embd, 1.0))
            add_tensor(
                f"{p}.shortconv.in_proj.weight",
                (n_embd, 3 * n_embd),
                mat_values(n_embd, 3 * n_embd, 2.0),
            )
            add_tensor(
                f"{p}.shortconv.out_proj.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 3.0)
            )
        else:
            if hybrid:
                for kind in ("q", "k"):
                    add_tensor(
                        f"{p}.attn_{kind}_norm.weight",
                        (n_embd // n_head,),
                        [1.0] * (n_embd // n_head),
                    )
            add_tensor(
                f"{p}.attn_q.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 1.0 + layer)
            )
            add_tensor(
                f"{p}.attn_k.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 2.0 + layer)
            )
            add_tensor(
                f"{p}.attn_v.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 3.0 + layer)
            )
            add_tensor(
                f"{p}.attn_output.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 4.0 + layer)
            )
        add_tensor(f"{p}.ffn_norm.weight", (n_embd,), [1.0] * n_embd)
        add_tensor(f"{p}.ffn_gate.weight", (n_embd, n_ff), mat_values(n_embd, n_ff, 5.0 + layer))
        add_tensor(f"{p}.ffn_down.weight", (n_ff, n_embd), mat_values(n_ff, n_embd, 6.0 + layer))
        add_tensor(f"{p}.ffn_up.weight", (n_embd, n_ff), mat_values(n_embd, n_ff, 7.0 + layer))

    header = bytearray()
    header.extend(_GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", _GGUF_VERSION, len(tensor_specs), len(kvs)))
    for kv in kvs:
        header.extend(kv)

    offset = 0
    tensor_info_buf = bytearray()
    tensor_data_buf = bytearray()
    for name, dims, raw_data in tensor_specs:
        offset = _align_up(offset, _ALIGNMENT)
        tensor_info_buf.extend(_pack_string(name))
        tensor_info_buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            tensor_info_buf.extend(struct.pack("<Q", d))
        tensor_info_buf.extend(struct.pack("<IQ", _GGML_TYPE_F32, offset))

        pad_len = offset - len(tensor_data_buf)
        if pad_len > 0:
            tensor_data_buf.extend(b"\x00" * pad_len)
        tensor_data_buf.extend(raw_data)
        offset += len(raw_data)

    meta_total = len(header) + len(tensor_info_buf)
    data_start = _align_up(meta_total, _ALIGNMENT)
    pre_data_pad = b"\x00" * (data_start - meta_total)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + bytes(tensor_info_buf) + pre_data_pad + bytes(tensor_data_buf))
    return path


def write_tiny_gemma2_swa_gguf(
    path: Path,
    n_ctx: int = 256,
    n_swa: int = 8,
    chat_template: str = "chatml",
) -> Path:
    """Create a tiny valid 2-layer Gemma2 ISWA F32 GGUF (~200 KB) for real SWA KV cache tests.

    Layer 0 uses Sliding Window Attention (`n_swa`), layer 1 uses full global attention,
    exercising `llama_kv_cache_iswa` and `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`.
    """
    n_embd = 64
    n_head = 2
    n_head_kv = 2
    n_ff = 128
    n_layer = 2
    head_dim = n_embd // n_head

    tokens: list[str] = ["<unk>", "<s>", "</s>"]
    scores: list[float] = [0.0, 0.0, 0.0]
    tok_types: list[int] = [2, 3, 3]

    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(0.0)
        tok_types.append(6)

    tokens.extend(["<|im_start|>", "<|im_end|>", "\u2581"])
    scores.extend([0.0, 0.0, 0.0])
    tok_types.extend([3, 3, 1])

    n_vocab = len(tokens)

    kvs = [
        _kv_string("general.architecture", "gemma2"),
        _kv_string("general.name", "covas-tiny-gemma2-swa-test"),
        _kv_uint32("general.file_type", 0),
        _kv_uint32("general.alignment", _ALIGNMENT),
        _kv_uint32("gemma2.vocab_size", n_vocab),
        _kv_uint32("gemma2.context_length", n_ctx),
        _kv_uint32("gemma2.embedding_length", n_embd),
        _kv_uint32("gemma2.block_count", n_layer),
        _kv_uint32("gemma2.feed_forward_length", n_ff),
        _kv_uint32("gemma2.attention.head_count", n_head),
        _kv_uint32("gemma2.attention.head_count_kv", n_head_kv),
        _kv_uint32("gemma2.attention.key_length", head_dim),
        _kv_uint32("gemma2.attention.value_length", head_dim),
        _kv_uint32("gemma2.attention.sliding_window", n_swa),
        _kv_float32("gemma2.attention.layer_norm_rms_epsilon", 1e-6),
        _kv_float32("gemma2.attn_logit_softcapping", 50.0),
        _kv_float32("gemma2.final_logit_softcapping", 30.0),
        _kv_uint32("gemma2.rope.dimension_count", head_dim),
        _kv_float32("gemma2.rope.freq_base", 10000.0),
        _kv_string("tokenizer.ggml.model", "llama"),
        _kv_array_str("tokenizer.ggml.tokens", tokens),
        _kv_array_f32("tokenizer.ggml.scores", scores),
        _kv_array_i32("tokenizer.ggml.token_type", tok_types),
        _kv_uint32("tokenizer.ggml.bos_token_id", 1),
        _kv_uint32("tokenizer.ggml.eos_token_id", 2),
        _kv_uint32("tokenizer.ggml.unknown_token_id", 0),
        _kv_uint32("tokenizer.ggml.eot_token_id", 260),
        _kv_bool("tokenizer.ggml.add_bos_token", True),
        _kv_bool("tokenizer.ggml.add_eos_token", False),
        _kv_bool("tokenizer.ggml.add_space_prefix", False),
        _kv_string("tokenizer.chat_template", chat_template),
    ]

    tensor_specs: list[tuple[str, tuple[int, ...], bytes]] = []

    def add_tensor(name: str, dims: tuple[int, ...], values: list[float]) -> None:
        tensor_specs.append((name, dims, _f32_bytes(values)))

    tok_embd = []
    for tok_idx in range(n_vocab):
        for dim_idx in range(n_embd):
            if dim_idx == 0:
                tok_embd.append(0.5)
            else:
                tok_embd.append(0.05 * math.sin((tok_idx + 1) * 0.37 + dim_idx * 0.19))
    add_tensor("token_embd.weight", (n_embd, n_vocab), tok_embd)
    add_tensor("output_norm.weight", (n_embd,), [1.0] * n_embd)

    def mat_values(rows: int, cols: int, seed: float) -> list[float]:
        return [
            0.02 * math.sin(seed + (r * 0.13) + (c * 0.07))
            for r in range(rows)
            for c in range(cols)
        ]

    for layer in range(n_layer):
        p = f"blk.{layer}"
        add_tensor(f"{p}.attn_norm.weight", (n_embd,), [1.0] * n_embd)
        add_tensor(f"{p}.attn_q.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 1.0 + layer))
        add_tensor(f"{p}.attn_k.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 2.0 + layer))
        add_tensor(f"{p}.attn_v.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 3.0 + layer))
        add_tensor(
            f"{p}.attn_output.weight", (n_embd, n_embd), mat_values(n_embd, n_embd, 4.0 + layer)
        )
        add_tensor(f"{p}.post_attention_norm.weight", (n_embd,), [1.0] * n_embd)
        add_tensor(f"{p}.ffn_norm.weight", (n_embd,), [1.0] * n_embd)
        add_tensor(f"{p}.ffn_gate.weight", (n_embd, n_ff), mat_values(n_embd, n_ff, 5.0 + layer))
        add_tensor(f"{p}.ffn_down.weight", (n_ff, n_embd), mat_values(n_ff, n_embd, 6.0 + layer))
        add_tensor(f"{p}.ffn_up.weight", (n_embd, n_ff), mat_values(n_embd, n_ff, 7.0 + layer))
        add_tensor(f"{p}.post_ffw_norm.weight", (n_embd,), [1.0] * n_embd)

    header = bytearray()
    header.extend(_GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", _GGUF_VERSION, len(tensor_specs), len(kvs)))
    for kv in kvs:
        header.extend(kv)

    offset = 0
    tensor_info_buf = bytearray()
    tensor_data_buf = bytearray()
    for name, dims, raw_data in tensor_specs:
        offset = _align_up(offset, _ALIGNMENT)
        tensor_info_buf.extend(_pack_string(name))
        tensor_info_buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            tensor_info_buf.extend(struct.pack("<Q", d))
        tensor_info_buf.extend(struct.pack("<IQ", _GGML_TYPE_F32, offset))

        pad_len = offset - len(tensor_data_buf)
        if pad_len > 0:
            tensor_data_buf.extend(b"\x00" * pad_len)
        tensor_data_buf.extend(raw_data)
        offset += len(raw_data)

    meta_total = len(header) + len(tensor_info_buf)
    data_start = _align_up(meta_total, _ALIGNMENT)
    pre_data_pad = b"\x00" * (data_start - meta_total)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + bytes(tensor_info_buf) + pre_data_pad + bytes(tensor_data_buf))
    return path
