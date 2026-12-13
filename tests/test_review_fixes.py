"""Regression tests covering all findings from REVIEW.md."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from covas_inference import _native
from covas_inference.api import create_app
from covas_inference.config import ServerSettings

from tests.helpers.tiny_gguf import write_tiny_llama_gguf


def _make_native_engine(
    tmp_path: Path,
    *,
    mode: str = "rerope",
    n_ctx: int = 256,
    n_batch: int = 64,
    n_ubatch: int = 32,
    extra: dict | None = None,
) -> tuple[_native.NativeEngine, Path]:
    gguf_path = write_tiny_llama_gguf(tmp_path / f"tiny_{mode}.gguf")
    cfg = {
        "model_path": str(gguf_path),
        "n_gpu_layers": 0,
        "n_ctx": n_ctx,
        "n_batch": n_batch,
        "n_ubatch": n_ubatch,
        "n_seq_max": 2,
        "kv_cache_mode": mode,
        "kv_cache_storage": "ram",
    }
    if extra:
        cfg.update(extra)
    return _native.NativeEngine.from_json(json.dumps(cfg)), gguf_path


def test_review_1_model_and_context_config_bindings() -> None:
    """#1: ModelConfig and ContextConfig preserve defaults and expose device & gpu_yield_ms."""
    mc = _native.ModelConfig("model.gguf", device="cpu")
    assert mc.model_path == "model.gguf"
    assert mc.device == "cpu"
    assert mc.vocab_only is False
    assert mc.check_tensors is False

    cc = _native.ContextConfig(n_ctx=512, n_ubatch=128, gpu_yield_ms=3)
    assert cc.n_ctx == 512
    assert cc.n_ubatch == 128
    assert cc.gpu_yield_ms == 3
    assert cc.type_k == "f16"


def test_review_2_concurrent_metrics_and_kv_status_no_deadlock(tmp_path: Path) -> None:
    """#2: Reading metrics/kv_status during a paused delta callback must not deadlock."""
    eng, _ = _make_native_engine(tmp_path)
    callback_entered = threading.Event()
    reader_done = threading.Event()
    reader_errors: list[Exception] = []

    def on_delta(_d: str) -> None:
        callback_entered.set()
        # Also test re-entrant read from inside the callback itself
        json.loads(eng.metrics_json())
        json.loads(eng.kv_status_json())
        time.sleep(0.15)

    def reader() -> None:
        try:
            assert callback_entered.wait(timeout=5.0)
            m = json.loads(eng.metrics_json())
            kv = json.loads(eng.kv_status_json())
            assert "requests" in m
            assert "mode" in kv
        except Exception as exc:  # pragma: no cover
            reader_errors.append(exc)
        finally:
            reader_done.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    out = json.loads(
        eng.complete_json(
            json.dumps({"prompt": "Hello", "max_tokens": 3, "temperature": 0.0}),
            on_delta=on_delta,
        )
    )
    t.join(timeout=5.0)
    assert reader_done.is_set(), "Concurrent metrics/kv_status reader deadlocked"
    assert not reader_errors
    assert out["usage"]["completion_tokens"] >= 1


def test_review_4_pinned_prompts_respect_max_bytes_budget(tmp_path: Path) -> None:
    """#4: Many distinct pinned prompts must never exceed kv_cache_max_bytes."""
    limit = 8192
    eng, _ = _make_native_engine(tmp_path, mode="rerope", extra={"kv_cache_max_bytes": limit})
    for i in range(10):
        eng.complete_json(json.dumps({"prompt": f"Hello-{i}", "max_tokens": 1, "temperature": 0.0}))
        kv = json.loads(eng.kv_status_json())
        assert kv["total_bytes"] <= limit, (
            f"Cache grew to {kv['total_bytes']} > {limit} on prompt {i}"
        )


def test_review_5_kv_cache_enabled_false_disables_caching(tmp_path: Path) -> None:
    """#5: kv_cache_enabled=False stores zero bytes and reuses zero tokens."""
    eng, _ = _make_native_engine(tmp_path, mode="rerope", extra={"kv_cache_enabled": False})
    for _ in range(2):
        out = json.loads(
            eng.complete_json(
                json.dumps({"prompt": "Hello world", "max_tokens": 2, "temperature": 0.0})
            )
        )
        assert out["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    kv = json.loads(eng.kv_status_json())
    assert kv["total_bytes"] == 0
    assert kv["total_entries"] == 0


def test_review_6_prefix_mode_does_not_commit_undecoded_final_token(tmp_path: Path) -> None:
    """#6: Prefix mode continuation after max_tokens=1 must not fail with decode error -1."""
    eng, _ = _make_native_engine(tmp_path, mode="prefix")
    r1 = json.loads(
        eng.complete_json(
            json.dumps(
                {
                    "prompt": "Hello",
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logit_bias": {"100": 100.0},
                }
            )
        )
    )
    assert r1["finish_reason"] == "length"
    # Continuation extending past the generated token must succeed cleanly
    r2 = json.loads(
        eng.complete_json(
            json.dumps({"prompt": "Hello" + r1["text"] + "b", "max_tokens": 2, "temperature": 0.0})
        )
    )
    assert r2["usage"]["completion_tokens"] >= 1


def test_review_7_prefix_overflow_does_not_corrupt_slot(tmp_path: Path) -> None:
    """#7: Prefix overflow raises cleanly and a subsequent valid prompt succeeds."""
    eng, _ = _make_native_engine(tmp_path, mode="prefix", n_ctx=256, n_batch=64, n_ubatch=32)
    with pytest.raises(Exception, match="exceeds context size|Context KV cache full"):
        eng.complete_json(json.dumps({"prompt": "x" * 320, "max_tokens": 1, "temperature": 0.0}))

    # Valid prompt immediately after overflow must succeed cleanly
    ok = json.loads(
        eng.complete_json(json.dumps({"prompt": "Hello", "max_tokens": 2, "temperature": 0.0}))
    )
    assert ok["usage"]["completion_tokens"] >= 1


def test_review_9_stop_strings_stripped_from_final_and_streamed_output(tmp_path: Path) -> None:
    """#9: Stop strings must not appear in final or streamed output for text or chat."""
    eng, _ = _make_native_engine(tmp_path, mode="rerope")
    deltas: list[str] = []

    def on_delta(d: str) -> None:
        obj = json.loads(d)
        deltas.append(obj.get("text", obj.get("content", "")))

    r_text = json.loads(
        eng.complete_json(
            json.dumps(
                {
                    "prompt": "Hello",
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "logit_bias": {"100": 100.0},
                    "stop": "aa",
                }
            ),
            on_delta=on_delta,
        )
    )
    assert r_text["finish_reason"] == "stop"
    assert "aa" not in r_text["text"]
    assert "".join(deltas) == r_text["text"]

    chat_deltas: list[str] = []

    def on_chat_delta(d: str) -> None:
        obj = json.loads(d)
        chat_deltas.append(obj.get("content", ""))

    r_chat = json.loads(
        eng.chat_json(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "logit_bias": {"100": 100.0},
                    "stop": "aa",
                }
            ),
            on_delta=on_chat_delta,
        )
    )
    assert r_chat["finish_reason"] == "stop"
    assert "aa" not in r_chat["message"]["content"]
    assert "".join(chat_deltas) == r_chat["message"]["content"]


def test_review_10_multibyte_utf8_streaming_buffers_cleanly(tmp_path: Path) -> None:
    """#10: Multi-byte UTF-8 split across byte tokens must stream cleanly without JSON errors."""
    eng, _ = _make_native_engine(tmp_path, mode="rerope")
    deltas: list[str] = []

    def on_delta(d: str) -> None:
        deltas.append(json.loads(d).get("text", ""))

    out = json.loads(
        eng.complete_json(
            json.dumps(
                {
                    "prompt": "Hello",
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "presence_penalty": 2.0,
                    "logit_bias": {"198": 90.0, "172": 89.5},
                }
            ),
            on_delta=on_delta,
        )
    )
    assert out["text"] == "é"
    assert "".join(deltas) == out["text"]


@pytest.mark.asyncio
async def test_review_12_and_13_fastapi_native_adapter_controls_and_metrics(tmp_path: Path) -> None:
    """#12 & #13: FastAPI native adapter honors grammar, logprobs, pruning, and metrics schema."""
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_review12.gguf")
    settings = ServerSettings(
        model_path=str(gguf_path),
        model_alias="tiny-review12",
        n_ctx=256,
        n_batch=64,
        n_ubatch=32,
        n_seq_max=2,
        kv_cache_max_entries=1,
        kv_cache_pin_task_root=False,
        kv_cache_target_ratio=0.6,
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        r = await client.post(
            "/v1/completions",
            json={
                "model": "tiny-review12",
                "prompt": "Hello",
                "max_tokens": 4,
                "temperature": 0.0,
                "grammar": 'root ::= "ZZ"',
                "logprobs": 3,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["choices"][0]["text"] == "ZZ"
        lp = body["choices"][0]["logprobs"]
        assert lp is not None
        assert len(lp["tokens"]) >= 1
        assert len(lp["top_logprobs"]) == len(lp["tokens"])

        # Check normalized metrics schema (#13)
        m = (await client.get("/v1/metrics?recent=5")).json()
        assert m["requests"]["total"] == 1
        assert m["requests"]["completed"] == 1
        assert "ttfb" in m["latency_ms"] and "p50" in m["latency_ms"]["ttfb"]
        assert "current_mib" in m["cache"]
        assert "max_mib" in m["cache"]
        assert len(m["recent"]) == 1
