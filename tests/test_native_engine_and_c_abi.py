from __future__ import annotations

import ctypes
import json
from pathlib import Path

from covas_inference import _native

from tests.helpers.tiny_gguf import write_tiny_llama_gguf


def test_native_engine_chat_streaming_cache_and_metrics(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_native_eng.gguf")
    cfg = {
        "model_path": str(gguf_path),
        "model_alias": "tiny-native",
        "n_ctx": 256,
        "n_batch": 64,
        "n_ubatch": 32,
        "n_seq_max": 2,
        "kv_cache_mode": "auto",
        "kv_cache_storage": "vram",
        "type_k": "q8_0",
        "type_v": "q8_0",
    }
    eng = _native.NativeEngine.from_json(json.dumps(cfg))
    assert eng.model_id == "tiny-native"

    info = json.loads(eng.model_info_json())
    assert info["kv_mode"] == "rerope"

    prof = json.loads(eng.profile_json())
    assert prof["attn_bytes_per_token"] > 0
    assert prof["recommended_kv_mode"] == "rerope"

    sys_msg = {"role": "system", "content": "You are a concise assistant."}
    u1 = {"role": "user", "content": "Hello native engine!"}

    deltas: list[dict] = []
    events: list[dict] = []
    req1 = {
        "messages": [sys_msg, u1],
        "max_tokens": 6,
        "temperature": 0.0,
    }
    r1 = json.loads(
        eng.chat_json(
            json.dumps(req1),
            on_delta=lambda s: deltas.append(json.loads(s)),
            on_event=lambda s: events.append(json.loads(s)),
        )
    )
    assert r1["model"] == "tiny-native"
    assert r1["usage"]["prompt_tokens"] > 0
    assert r1["usage"]["completion_tokens"] > 0
    assert any(ev.get("type") == "kv_plan" for ev in events)
    assert any(ev.get("type") == "cache_admit" for ev in events)

    # Turn 2: reuse sys_msg from VRAM cache!
    req2 = {
        "messages": [sys_msg, {"role": "user", "content": "Second turn message."}],
        "max_tokens": 4,
        "temperature": 0.0,
    }
    r2 = json.loads(eng.chat_json(json.dumps(req2)))
    assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

    kv_st = json.loads(eng.kv_status_json())
    assert kv_st["mode"] == "rerope"
    assert kv_st["storage"] == "vram"
    assert kv_st["vram_bytes"] > 0

    metrics = json.loads(eng.metrics_json())
    assert metrics["requests_total"] == 2
    assert metrics["tokens"]["cached_tokens"] > 0

    # Raw text completion + tokenize/detokenize
    comp = json.loads(eng.complete_json(json.dumps({"prompt": "Hi", "max_tokens": 3})))
    assert comp["usage"]["completion_tokens"] > 0

    toks = json.loads(eng.tokenize_json(json.dumps({"content": "hello"})))["tokens"]
    assert len(toks) > 0
    detok = json.loads(eng.detokenize_json(json.dumps({"tokens": toks})))["content"]
    assert "hello" in detok.lower()

    # CancelToken aborts immediately when triggered
    tok = _native.CancelToken()
    tok.trigger()
    r_cancel = json.loads(eng.chat_json(json.dumps(req2), cancel_token=tok))
    assert r_cancel["finish_reason"] == "cancelled"

    eng.kv_clear()
    assert json.loads(eng.kv_status_json())["total_entries"] == 0
    eng.metrics_reset()
    assert json.loads(eng.metrics_json())["requests_total"] == 0


def test_c_abi_direct_ctypes_interface(tmp_path: Path) -> None:
    """Exercise the Electron-ready C ABI (`covas_c.h`) directly via ctypes."""
    lib_dir = Path(_native.__file__).resolve().parent / "_lib"
    lib_candidates = list(lib_dir.glob("libcovas_native.*")) + list(
        lib_dir.glob("covas_native.dll")
    )
    assert lib_candidates, f"libcovas_native not found in {lib_dir}"
    lib = ctypes.CDLL(str(lib_candidates[0]))

    lib.covas_string_free.argtypes = [ctypes.c_void_p]
    lib.covas_backend_info_json.restype = ctypes.c_void_p
    lib.covas_probe_model_json.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.covas_probe_model_json.restype = ctypes.c_void_p
    lib.covas_engine_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.covas_engine_create.restype = ctypes.c_void_p
    lib.covas_engine_destroy.argtypes = [ctypes.c_void_p]

    DELTA_CB = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)
    EVENT_CB = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)
    lib.covas_engine_chat.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        DELTA_CB,
        EVENT_CB,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.covas_engine_chat.restype = ctypes.c_void_p
    lib.covas_engine_metrics_json.argtypes = [ctypes.c_void_p]
    lib.covas_engine_metrics_json.restype = ctypes.c_void_p

    def take_json(ptr: int) -> dict:
        assert ptr
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            assert raw is not None
            return json.loads(raw.decode("utf-8"))
        finally:
            lib.covas_string_free(ptr)

    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_c_abi.gguf")

    binfo = take_json(lib.covas_backend_info_json())
    assert "devices" in binfo

    err = ctypes.c_void_p()
    probe = take_json(
        lib.covas_probe_model_json(
            json.dumps({"model_path": str(gguf_path)}).encode(),
            ctypes.byref(err),
        )
    )
    assert probe["attn_bytes_per_token"] > 0

    eng_cfg = {"model_path": str(gguf_path), "n_ctx": 256, "n_batch": 64, "n_ubatch": 32}
    eng_ptr = lib.covas_engine_create(
        json.dumps(eng_cfg).encode(),
        ctypes.byref(err),
    )
    assert eng_ptr, f"covas_engine_create failed: {ctypes.cast(err, ctypes.c_char_p).value}"
    try:
        seen_events: list[str] = []
        delta_cb = DELTA_CB(lambda s, _: None)
        event_cb = EVENT_CB(lambda s, _: seen_events.append(s.decode("utf-8")))
        resp = take_json(
            lib.covas_engine_chat(
                eng_ptr,
                json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "C ABI test."},
                            {"role": "user", "content": "Ping."},
                        ],
                        "max_tokens": 4,
                        "temperature": 0.0,
                    }
                ).encode(),
                delta_cb,
                event_cb,
                None,
                None,
                ctypes.byref(err),
            )
        )
        assert resp["usage"]["completion_tokens"] > 0
        assert len(seen_events) >= 1

        metrics = take_json(lib.covas_engine_metrics_json(eng_ptr))
        assert metrics["requests_total"] == 1
    finally:
        lib.covas_engine_destroy(eng_ptr)


async def test_fastapi_server_runs_on_native_cpp_engine(tmp_path: Path) -> None:
    """Verify FastAPI create_app(settings=...) delegates all endpoints to C++ NativeEngine."""
    import httpx
    from covas_inference.api import create_app
    from covas_inference.config import ServerSettings
    from covas_inference.native_adapter import NativeEngineAdapter

    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny_http_native.gguf")
    settings = ServerSettings(
        model_path=str(gguf_path),
        model_alias="tiny-http-native",
        n_ctx=256,
        n_batch=64,
        n_ubatch=32,
        n_seq_max=2,
        kv_cache_storage="vram",
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        assert isinstance(app.state.engine, NativeEngineAdapter)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["model_id"] == "tiny-http-native"

            prof = await client.get("/v1/models/profile")
            assert prof.status_code == 200
            assert prof.json()["attn_bytes_per_token"] > 0

            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-http-native",
                    "messages": [
                        {"role": "system", "content": "Native HTTP test."},
                        {"role": "user", "content": "Hello."},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            assert r1.json()["usage"]["completion_tokens"] > 0

            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-http-native",
                    "messages": [
                        {"role": "system", "content": "Native HTTP test."},
                        {"role": "user", "content": "Second turn."},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200
            assert r2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

            kv = await client.get("/v1/kv/status")
            assert kv.status_code == 200
            assert kv.json()["storage"] == "vram"

            m = await client.get("/v1/metrics")
            assert m.status_code == 200
            assert m.json()["requests_total"] == 2
