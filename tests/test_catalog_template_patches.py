"""Tests for model-agnostic catalog chat_template_patches and split_tokens."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from covas_inference import _native

from tests.helpers.tiny_gguf import write_tiny_llama_gguf

_STRICT_MISTRAL_LIKE_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if loop.index0 > 0 and message.role == 'user' "
    "and messages[loop.index0 - 1].role == 'user' %}"
    "{{- raise_exception('Roles must alternate') }}"
    "{%- endif %}"
    "{%- if message.role == 'system' %}"
    "[SYS]{{ message.content }}[/SYS]"
    "{%- elif message.role == 'user' %}"
    "[U]{{ message.content }}[/U]"
    "{%- elif message.role == 'assistant' %}"
    "{{ message.content }}</s>"
    "{%- endif %}"
    "{%- endfor %}"
)


def _make_engine(tmp_path: Path, name: str, extra: dict) -> _native.NativeEngine:
    gguf_path = write_tiny_llama_gguf(tmp_path / f"{name}.gguf")
    cfg = {
        "model_path": str(gguf_path),
        "n_gpu_layers": 0,
        "n_ctx": 256,
        "n_batch": 64,
        "n_ubatch": 32,
        "n_seq_max": 2,
        "kv_cache_mode": "rerope",
        "kv_cache_storage": "ram",
        "chat_template": _STRICT_MISTRAL_LIKE_TEMPLATE,
    }
    cfg.update(extra)
    return _native.NativeEngine.from_json(json.dumps(cfg))


def test_chat_template_patches_removes_alternating_role_guard(tmp_path: Path) -> None:
    """chat_template_patches applies find/replace before Jinja rendering."""
    consecutive_user_req = json.dumps(
        {
            "messages": [
                {"role": "system", "content": "sys prompt"},
                {"role": "user", "content": "first user msg"},
                {"role": "user", "content": "second user msg"},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
        }
    )

    # Without patch, the strict template raises an exception.
    unpatched = _make_engine(tmp_path, "unpatched", {})
    with pytest.raises((RuntimeError, ValueError), match="Roles must alternate"):
        unpatched.chat_json(consecutive_user_req)

    # With chat_template_patches removing the raise_exception call, it succeeds.
    patched = _make_engine(
        tmp_path,
        "patched",
        {
            "chat_template_patches": [
                {
                    "find": "{{- raise_exception('Roles must alternate') }}",
                    "replace": "",
                }
            ],
        },
    )
    res = json.loads(patched.chat_json(consecutive_user_req))
    assert res["usage"]["prompt_tokens"] > 0


def test_split_tokens_segments_and_reuses_turns(tmp_path: Path) -> None:
    """split_tokens splits custom-delimited chat prompts into reusable KV blocks."""
    engine = _make_engine(
        tmp_path,
        "split_tokens",
        {
            "chat_template_patches": [
                {
                    "find": "{{- raise_exception('Roles must alternate') }}",
                    "replace": "",
                }
            ],
            "split_tokens": ["[SYS]", "[U]", "[/U]"],
        },
    )

    req1 = json.dumps(
        {
            "messages": [
                {"role": "system", "content": "alpha beta gamma delta"},
                {"role": "user", "content": "one two three four"},
                {"role": "user", "content": "five six seven"},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
        }
    )
    res1 = json.loads(engine.chat_json(req1))
    assert res1["usage"]["prompt_tokens"] > 0

    status1 = json.loads(engine.kv_status_json())
    blocks1 = status1["blocks"]
    # Should have split into multiple blocks: system + user1 + [/U] + user2 (+ [/U])
    assert len(blocks1) >= 3
    assert not any(block["pinned"] for block in blocks1)

    # Follow-up with same system + first user message, different second user message:
    # must reuse the cached system and first user blocks.
    req2 = json.dumps(
        {
            "messages": [
                {"role": "system", "content": "alpha beta gamma delta"},
                {"role": "user", "content": "one two three four"},
                {"role": "user", "content": "eight nine ten"},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
        }
    )
    res2 = json.loads(engine.chat_json(req2))
    cached = res2["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached > 0


def test_model_profiles_ministral_catalog_entry() -> None:
    """model_profiles.json defines chat_template_patches and split_tokens for Ministral 3 models."""
    profiles_path = (
        Path(__file__).resolve().parents[1]
        / "python"
        / "covas_inference"
        / "data"
        / "model_profiles.json"
    )
    data = json.loads(profiles_path.read_text(encoding="utf-8"))
    models = data["models"]
    for filename in (
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",
        "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
    ):
        assert filename in models
        entry = models[filename]

        patches = entry.get("chat_template_patches")
        assert isinstance(patches, list) and len(patches) >= 1
        for patch in patches:
            assert isinstance(patch.get("find"), str) and patch["find"]
            assert isinstance(patch.get("replace"), str)

        split_tokens = entry.get("split_tokens")
        assert isinstance(split_tokens, list) and len(split_tokens) >= 2
        assert all(isinstance(tok, str) and tok for tok in split_tokens)


@pytest.mark.parametrize("role", ["system", "user"])
def test_native_task_identity_survives_tool_template_changes(tmp_path: Path, role: str) -> None:
    from covas_inference.prompt.types import hash_message

    # The first rendered segment depends only on tools. A changed task must
    # still be isolated even when the entire rendered prompt is identical.
    engine = _make_engine(
        tmp_path,
        "tool_task",
        {
            "chat_template": (
                "{% if tools %}tools{% else %}plain{% endif %}"
                "[U]{{ messages[-1].content }}[/U]reply"
            ),
            "split_tokens": ["[U]", "[/U]"],
            "kv_cache_pin_task_root": True,
        },
    )

    def run(text: str, tools: bool) -> int:
        body = {
            "messages": [
                {"role": role, "content": text},
                {"role": "user", "content": "shared turn"},
            ],
            "temperature": 0.0,
            "max_tokens": 1,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        return json.loads(engine.chat_json(json.dumps(body)))["usage"]["prompt_tokens_details"][
            "cached_tokens"
        ]

    assert run("Pilöt", False) == 0
    first = json.loads(engine.kv_status_json())["blocks"]
    assert run("Pilöt", True) > 0
    state = json.loads(engine.kv_status_json())
    assert len(state["blocks"]) > len(first)
    assert state["task_count"] == 1
    assert {block["task_hash"] for block in state["blocks"]} == {hash_message(role, "Pilöt")}
    assert not any(block["pinned"] for block in state["blocks"])
    assert run("Other", True) == 0
    assert json.loads(engine.kv_status_json())["task_count"] == 2
    pruned = json.loads(
        engine.kv_prune_json(
            json.dumps(
                {
                    "max_entries": 0,
                    "task_hash": hash_message(role, "Pilöt"),
                }
            )
        )
    )
    assert pruned["evicted_entries"] == len(state["blocks"])
    assert json.loads(engine.kv_status_json())["task_count"] == 1
    assert run("Pilöt", False) == 0
    restored = json.loads(engine.kv_status_json())["blocks"]
    assert all(
        b["reuse_count"] > 0 for b in restored if b["task_hash"] == hash_message(role, "Pilöt")
    )
