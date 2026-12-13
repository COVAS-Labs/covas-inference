from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from covas_inference import InferenceEngine
from covas_inference.api import create_app
from covas_inference.cli import _build_parser, _settings_from_args
from covas_inference.config import ServerSettings
from covas_inference.prompt import hash_message

from tests.helpers.tiny_gguf import write_tiny_llama_gguf


@pytest.fixture()
def loaded_engine(tmp_path: Path) -> InferenceEngine:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-chat.gguf")
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            model_alias="tiny-test",
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_cache_mode="prefix",
            kv_cache_max_entries=0,
        )
    )
    try:
        yield engine
    finally:
        engine.close()


async def test_unloaded_app_health_and_503() -> None:
    app = create_app(settings=ServerSettings(model_path=None))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "no_model"
        assert hdata["model_loaded"] is False
        assert hdata["backend"]["llama_version"]

        models = await client.get("/v1/models")
        assert models.status_code == 200
        assert models.json()["data"] == []

        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 503
        assert "error" in resp.json()


async def test_openai_chat_and_kv_prefix_reuse(loaded_engine: InferenceEngine) -> None:
    app = create_app(engine=loaded_engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        models = await client.get("/v1/models")
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "tiny-test"

        # Turn 1: cold KV cache
        r1 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "tiny-test",
                "messages": [
                    {"role": "system", "content": "You are a helpful test assistant."},
                    {"role": "user", "content": "hello"},
                ],
                "temperature": 0.0,
                "max_tokens": 6,
                "logprobs": True,
                "top_logprobs": 3,
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["object"] == "chat.completion"
        assert d1["choices"][0]["message"]["role"] == "assistant"
        assert len(d1["choices"][0]["message"]["content"]) > 0
        assert d1["usage"]["prompt_tokens"] > 0
        assert d1["usage"]["completion_tokens"] == 6
        assert len(d1["choices"][0]["logprobs"]["content"]) == 6
        assert d1["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        assert d1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

        # Turn 2: reuse system + turn 1 prefix
        r2 = await client.post(
            "/v1/chat/completions",
            json={
                "model": "tiny-test",
                "messages": [
                    {"role": "system", "content": "You are a helpful test assistant."},
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": d1["choices"][0]["message"]["content"]},
                    {"role": "user", "content": "next"},
                ],
                "temperature": 0.0,
                "max_tokens": 4,
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

        kv_stat = await client.get("/v1/kv/status")
        assert kv_stat.status_code == 200
        assert kv_stat.json()["total_cached_tokens"] > 0

        kv_clr = await client.post("/v1/kv/clear", json={"seq_id": 0})
        assert kv_clr.status_code == 200
        assert kv_clr.json()["active_slots"] == []


async def test_openai_streaming_and_completions(loaded_engine: InferenceEngine) -> None:
    app = create_app(engine=loaded_engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        # Streaming chat completions with include_usage=True
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "tiny-test",
                "messages": [{"role": "user", "content": "stream test"}],
                "temperature": 0.0,
                "max_tokens": 5,
                "logprobs": True,
                "top_logprobs": 2,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            events: list[str] = []
            async for line in stream_resp.aiter_lines():
                if line.startswith("data: "):
                    events.append(line[len("data: ") :])

        assert events[-1] == "[DONE]"
        parsed = [json.loads(e) for e in events[:-1]]
        assert parsed[0]["choices"][0]["delta"]["role"] == "assistant"
        assert parsed[-1]["choices"] == []
        assert parsed[-1]["usage"]["completion_tokens"] == 5
        assert (
            sum(
                len((e["choices"][0].get("logprobs") or {}).get("content", [])) for e in parsed[:-1]
            )
            == 5
        )
        assert parsed[-1]["covas_cache"]["mode"] == "prefix"
        assert parsed[-1]["timings"]["total_ms"] >= parsed[-1]["timings"]["ttft_ms"] > 0.0

        # Non-streaming text completion
        comp = await client.post(
            "/v1/completions",
            json={
                "model": "tiny-test",
                "prompt": "raw completion",
                "temperature": 0.0,
                "max_tokens": 4,
                "logprobs": 3,
            },
        )
        assert comp.status_code == 200
        cdata = comp.json()
        assert cdata["object"] == "text_completion"
        assert len(cdata["choices"][0]["text"]) > 0
        assert len(cdata["choices"][0]["logprobs"]["tokens"]) == 4
        assert cdata["covas_cache"]["mode"] == "prefix"
        assert cdata["timings"]["prefill_decode_ms"] > 0.0

        # Streaming text completion (without include_usage -> telemetry on finish_reason chunk)
        async with client.stream(
            "POST",
            "/v1/completions",
            json={
                "model": "tiny-test",
                "prompt": "raw completion stream",
                "logprobs": 2,
                "temperature": 0.0,
                "max_tokens": 4,
                "stream": True,
            },
        ) as cstream:
            assert cstream.status_code == 200
            cevents = [
                line[len("data: ") :]
                async for line in cstream.aiter_lines()
                if line.startswith("data: ")
            ]
        assert cevents[-1] == "[DONE]"
        assert (
            sum(
                len(json.loads(event)["choices"][0]["logprobs"]["tokens"]) for event in cevents[:-2]
            )
            == 4
        )
        finish_chunk = json.loads(cevents[-2])
        assert finish_chunk["choices"][0]["finish_reason"] is not None
        assert finish_chunk["covas_cache"]["mode"] == "prefix"
        assert finish_chunk["timings"]["total_ms"] > 0.0

        # Tokenize / detokenize
        tok_resp = await client.post("/v1/tokenize", json={"content": "hello world"})
        assert tok_resp.status_code == 200
        toks = tok_resp.json()["tokens"]
        assert len(toks) > 0

        detok_resp = await client.post("/v1/detokenize", json={"tokens": toks})
        assert detok_resp.status_code == 200
        assert detok_resp.json()["text"] == "hello world"


async def test_openai_rerope_kv_cache_end_to_end(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-rerope.gguf")
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            model_alias="tiny-rerope",
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_cache_mode="rerope",
            kv_cache_max_entries=0,
        )
    )
    assert (await engine.kv_status())["mode"] == "rerope"

    app = create_app(engine=engine)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            sys_msg = {"role": "system", "content": "Task router prompt"}
            user_old = {"role": "user", "content": "Reusable user segment"}

            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope",
                    "messages": [sys_msg, user_old],
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            c1 = d1["covas_cache"]
            t1 = d1["timings"]
            assert c1["mode"] == "rerope"
            assert c1["enabled"] is True
            assert c1["cache_hits"] == 0
            assert c1["cache_misses"] == 2
            assert c1["stored_entries"] == 2
            assert c1["stored_bytes"] > 0
            assert c1["segments"][0]["status"] == "miss"
            assert c1["segments"][0]["stored"] is True
            assert c1["segments"][0]["cached_base_pos"] == 0
            assert t1["prefill_decode_ms"] > 0.0
            assert t1["cache_rotate_ms"] == 0.0
            assert t1["cache_store_ms"] > 0.0
            assert t1["total_ms"] >= t1["ttft_ms"] > 0.0

            # Second request inserts a new message before user_old -> both sys_msg & user_old hit
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope",
                    "messages": [
                        sys_msg,
                        {"role": "user", "content": "Inserted middle prompt"},
                        user_old,
                    ],
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            c2 = d2["covas_cache"]
            t2 = d2["timings"]
            assert c2["cache_hits"] == 2
            assert c2["cache_misses"] == 1
            assert c2["stored_entries"] == 1
            assert c2["segments"][0]["status"] == "hit"
            assert c2["segments"][0]["rerope_shift"] == 0
            assert c2["segments"][0]["cached_base_pos"] == 0
            assert c2["segments"][0]["reuse_count"] == 1
            assert c2["segments"][1]["status"] == "miss"
            assert c2["segments"][1]["stored"] is True
            assert c2["segments"][2]["status"] == "hit"
            assert c2["segments"][2]["cached_base_pos"] < c2["segments"][2]["start_pos"]
            assert (
                c2["segments"][2]["rerope_shift"]
                == c2["segments"][2]["start_pos"] - c2["segments"][2]["cached_base_pos"]
            )
            assert c2["segments"][2]["rerope_shift"] > 0
            assert c2["segments"][2]["reuse_count"] == 1
            assert t2["cache_restore_ms"] >= 0.0
            assert t2["cache_rerope_ms"] >= 0.0
            assert t2["prefill_total_ms"] > 0.0

            # Streaming request with include_usage=True returns covas_cache + timings on usage chunk
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope",
                    "messages": [sys_msg, user_old],
                    "temperature": 0.0,
                    "max_tokens": 4,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as sresp:
                assert sresp.status_code == 200
                sevents = [
                    line[len("data: ") :]
                    async for line in sresp.aiter_lines()
                    if line.startswith("data: ")
                ]
            assert sevents[-1] == "[DONE]"
            usage_chunk = json.loads(sevents[-2])
            assert usage_chunk["choices"] == []
            assert usage_chunk["covas_cache"]["cache_hits"] == 2
            assert usage_chunk["covas_cache"]["segments"][0]["reuse_count"] == 2
            assert usage_chunk["covas_cache"]["segments"][1]["reuse_count"] == 2
            assert usage_chunk["timings"]["cache_rerope_ms"] == 0.0
            assert usage_chunk["timings"]["total_ms"] > 0.0

            status = (await client.get("/v1/kv/status")).json()
            assert status["mode"] == "rerope"
            assert status["task_count"] == 1
            task_hash = hash_message(sys_msg["role"], sys_msg["content"])
            entries = {e["msg_hash"]: e for e in status["blocks"] if e["task_hash"] == task_hash}
            assert len(entries) == 3
            assert entries[c1["segments"][0]["msg_hash"]]["reuse_count"] == 2
            assert entries[c1["segments"][1]["msg_hash"]]["reuse_count"] == 2

            cleared = (await client.post("/v1/kv/clear", json={"task_hash": task_hash})).json()
            assert cleared["task_count"] == 0
    finally:
        engine.close()


async def test_openai_rerope_timestamps_pressure_and_prune_endpoint(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-rerope-prune.gguf")
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            model_alias="tiny-rerope-prune",
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_cache_mode="rerope",
            kv_cache_max_entries=4,
        )
    )
    app = create_app(engine=engine)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            sys_msg = {"role": "system", "content": "Prune API task system"}
            u1 = {"role": "user", "content": "Message alpha"}
            u2 = {"role": "user", "content": "Message beta"}
            u3 = {"role": "user", "content": "Message gamma"}
            u4 = {"role": "user", "content": "Message delta"}

            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope-prune",
                    "messages": [sys_msg, u1],
                    "temperature": 0.0,
                    "max_tokens": 3,
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["covas_cache"]["cache_total_entries"] == 2
            assert d1["covas_cache"]["cache_pressure"] == pytest.approx(0.5)
            assert d1["covas_cache"]["evicted_entries"] == 0
            assert d1["timings"]["cache_prune_ms"] == 0.0
            inserted = d1["covas_cache"]["segments"][0]["first_inserted_at"]
            assert inserted > 0
            assert d1["covas_cache"]["segments"][1]["first_inserted_at"] == inserted

            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope-prune",
                    "messages": [sys_msg, u1, u2],
                    "temperature": 0.0,
                    "max_tokens": 3,
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["covas_cache"]["segments"][1]["status"] == "hit"
            assert d2["covas_cache"]["segments"][1]["first_inserted_at"] == inserted
            assert d2["covas_cache"]["segments"][1]["last_used_at"] >= inserted
            assert d2["covas_cache"]["segments"][2]["first_inserted_at"] >= inserted

            # Push past max_entries=4 to trigger size-pressure pruning automatically
            await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope-prune",
                    "messages": [sys_msg, u3],
                    "temperature": 0.0,
                    "max_tokens": 3,
                },
            )
            r4 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-rerope-prune",
                    "messages": [sys_msg, u4],
                    "temperature": 0.0,
                    "max_tokens": 3,
                },
            )
            assert r4.status_code == 200
            d4 = r4.json()
            assert d4["covas_cache"]["evicted_entries"] >= 1
            assert d4["covas_cache"]["cache_total_entries"] <= 4
            assert d4["timings"]["cache_prune_ms"] >= 0.0

            status = (await client.get("/v1/kv/status")).json()
            assert status["total_evicted_entries"] >= 1
            assert status["max_entries"] == 4
            task_hash = hash_message(sys_msg["role"], sys_msg["content"])
            task_entries = {
                e["msg_hash"]: e for e in status["blocks"] if e["task_hash"] == task_hash
            }
            assert task_entries[d1["covas_cache"]["segments"][0]["msg_hash"]]["pinned"] is False
            assert "retention_score" in task_entries[d1["covas_cache"]["segments"][0]["msg_hash"]]

            bad = await client.post("/v1/kv/prune", json={"max_entries": -1})
            assert bad.status_code == 422

            pruned = (await client.post("/v1/kv/prune", json={"max_entries": 1})).json()
            assert pruned["prune_result"]["evicted_entries"] >= 1
            assert pruned["prune_result"]["remaining_entries"] == 1
            assert pruned["total_entries"] == 1
    finally:
        engine.close()


def test_cli_pruning_flags_preserve_env_and_convert_mb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COVAS_KV_CACHE_PIN_TASK_ROOT", "false")
    parser = _build_parser()

    default_settings = _settings_from_args(parser.parse_args([]))
    assert default_settings.kv_cache_pin_task_root is False

    explicit = _settings_from_args(
        parser.parse_args(
            [
                "--kv-cache-max-mb",
                "2.5",
                "--kv-cache-max-entries",
                "50",
                "--kv-cache-target-ratio",
                "0.75",
                "--kv-cache-pin-task-root",
            ]
        )
    )
    assert explicit.kv_cache_max_bytes == int(2.5 * 1024 * 1024)
    assert explicit.kv_cache_max_entries == 50
    assert explicit.kv_cache_target_ratio == pytest.approx(0.75)
    assert explicit.kv_cache_pin_task_root is True


async def test_openai_metrics_endpoint_and_reset(tmp_path: Path) -> None:
    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-metrics.gguf", n_ctx=256)
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            model_alias="tiny-metrics",
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_cache_mode="rerope",
            kv_cache_max_entries=4,
        )
    )
    app = create_app(engine=engine)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Cold metrics before any requests
            m0 = (await client.get("/v1/metrics")).json()
            assert m0["requests"]["total"] == 0
            assert m0["model"]["model_id"] == "tiny-metrics"
            assert m0["cache"]["mode"] == "rerope"

            # Request 1 (Task A)
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-metrics",
                    "messages": [
                        {"role": "system", "content": "Task A system"},
                        {"role": "user", "content": "Hello A1"},
                    ],
                    "max_tokens": 3,
                    "temperature": 0.0,
                },
            )
            assert r1.status_code == 200
            task_a = r1.json()["covas_cache"]["task_hash"]

            # Request 2 (Task A repeat -> cache hit)
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-metrics",
                    "messages": [
                        {"role": "system", "content": "Task A system"},
                        {"role": "user", "content": "Hello A1"},
                        {"role": "user", "content": "Hello A2"},
                    ],
                    "max_tokens": 3,
                    "temperature": 0.0,
                },
            )
            assert r2.status_code == 200

            # Request 3 (Task B -> task switch)
            r3 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-metrics",
                    "messages": [
                        {"role": "system", "content": "Task B system"},
                        {"role": "user", "content": "Hello B1"},
                    ],
                    "max_tokens": 3,
                    "temperature": 0.0,
                },
            )
            assert r3.status_code == 200
            task_b = r3.json()["covas_cache"]["task_hash"]

            m = (await client.get("/v1/metrics?recent=5")).json()
            assert m["requests"]["total"] == 3
            assert m["requests"]["task_switches"] == 1
            assert m["requests"]["unique_tasks_seen"] == 2
            assert m["tokens"]["prompt_total"] > 0
            assert m["tokens"]["cached_total"] > 0
            assert m["tokens"]["cache_hit_pct"] > 0.0
            assert m["throughput"]["effective_prompt_tps"] > 0.0
            assert m["latency_ms"]["ttfb"]["p50"] > 0.0
            assert m["latency_ms"]["ttfb"]["p95"] >= m["latency_ms"]["ttfb"]["p50"]
            assert m["cache"]["stored_entries_total"] >= 4
            assert m["cache"]["evicted_entries_total"] >= 1
            assert task_a in m["by_task"]
            assert task_b in m["by_task"]
            assert len(m["recent_requests"]) == 3

            # Filtered by task_hash
            m_a = (await client.get(f"/v1/metrics?recent=5&task_hash={task_a}")).json()
            assert list(m_a["by_task"].keys()) == [task_a]
            assert len(m_a["recent_requests"]) == 2

            # Invalid recent param -> 400
            bad = await client.get("/v1/metrics?recent=-1")
            assert bad.status_code == 400

            # Reset clears counters without wiping KV cache
            m_reset = (await client.post("/v1/metrics/reset")).json()
            assert m_reset["requests"]["total"] == 0
            assert m_reset["tokens"]["prompt_total"] == 0
            assert m_reset["cache"]["current_entries"] > 0
    finally:
        app.state.log_broadcaster.detach()
        engine.close()


async def test_openai_logs_and_metrics_sse_streams(tmp_path: Path) -> None:
    import asyncio
    import contextlib
    from collections.abc import Callable

    gguf_path = write_tiny_llama_gguf(tmp_path / "tiny-sse.gguf", n_ctx=256)
    engine = InferenceEngine.from_settings(
        ServerSettings(
            model_path=str(gguf_path),
            model_alias="tiny-sse",
            n_ctx=256,
            n_batch=64,
            n_ubatch=32,
            n_seq_max=4,
            kv_cache_mode="rerope",
            kv_cache_max_entries=0,
        )
    )
    app = create_app(engine=engine)

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # Static visualizer UI endpoints
            ui_root = await client.get("/")
            assert ui_root.status_code == 200
            assert "text/html" in ui_root.headers["content-type"]
            assert "COVAS KV Visualizer" in ui_root.text
            ui_alt = await client.get("/ui")
            assert ui_alt.status_code == 200
            assert "COVAS KV Visualizer" in ui_alt.text

            # Parameter validation
            assert (await client.get("/v1/logs/stream?tail=-1")).status_code == 400
            assert (await client.get("/v1/logs/stream?level=BOGUS")).status_code == 400
            assert (await client.get("/v1/metrics/stream?recent=-1")).status_code == 400

            async def _collect_sse(
                path: str,
                query: str,
                stop_predicate: Callable[[list[dict[str, object]], dict[str, object]], bool],
                ready_ev: asyncio.Event | None = None,
            ) -> list[dict[str, object]]:
                events: list[dict[str, object]] = []
                disconnected = asyncio.Event()
                buf = ""

                async def receive() -> dict[str, object]:
                    await disconnected.wait()
                    return {"type": "http.disconnect"}

                async def send(msg: dict[str, object]) -> None:
                    nonlocal buf
                    if msg["type"] == "http.response.start":
                        assert msg["status"] == 200
                        hdrs = {k.lower(): v for k, v in msg["headers"]}  # type: ignore[union-attr]
                        assert b"text/event-stream" in hdrs[b"content-type"]
                        if ready_ev is not None:
                            ready_ev.set()
                    elif msg["type"] == "http.response.body":
                        body = msg.get("body", b"")
                        if isinstance(body, bytes) and body:
                            buf += body.decode("utf-8")
                            while "\n\n" in buf:
                                frame, buf = buf.split("\n\n", 1)
                                for line in frame.splitlines():
                                    if line.startswith("data: "):
                                        ev = json.loads(line[6:])
                                        events.append(ev)
                                        if stop_predicate(events, ev):
                                            disconnected.set()
                                            raise asyncio.CancelledError

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("ascii"),
                    "query_string": query.encode("ascii"),
                    "headers": [],
                    "client": ("127.0.0.1", 12345),
                    "server": ("testserver", 80),
                }
                with contextlib.suppress(asyncio.CancelledError):
                    await app(scope, receive, send)
                return events

            metrics_ready = asyncio.Event()
            logs_ready = asyncio.Event()

            t_metrics = asyncio.create_task(
                _collect_sse(
                    "/v1/metrics/stream",
                    "recent=5",
                    lambda evs, _ev: len(evs) >= 3,
                    metrics_ready,
                )
            )
            t_logs = asyncio.create_task(
                _collect_sse(
                    "/v1/logs/stream",
                    "level=INFO",
                    lambda _evs, ev: "[cache " in str(ev.get("message", "")),
                    logs_ready,
                )
            )
            await asyncio.wait_for(metrics_ready.wait(), timeout=5.0)
            await asyncio.wait_for(logs_ready.wait(), timeout=5.0)
            await asyncio.sleep(0.02)

            # Trigger a chat completion -> emits live log events + metrics update (event 1)
            r = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-sse",
                    "messages": [
                        {"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Hello SSE!"},
                    ],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert r.status_code == 200
            await asyncio.sleep(0.02)

            # Trigger metrics reset -> emits metrics update (event 2)
            r_reset = await client.post("/v1/metrics/reset")
            assert r_reset.status_code == 200

            metrics_events, log_events = await asyncio.wait_for(
                asyncio.gather(t_metrics, t_logs), timeout=5.0
            )

            # Metrics SSE pushed initial (0), post-request (1), and post-reset (0)
            assert len(metrics_events) == 3
            assert metrics_events[0]["requests"]["total"] == 0  # type: ignore[index]
            assert metrics_events[1]["requests"]["total"] == 1  # type: ignore[index]
            assert len(metrics_events[1]["recent_requests"]) == 1  # type: ignore[arg-type]
            blocks = metrics_events[1]["cache"]["blocks"]  # type: ignore[index]
            assert len(blocks) >= 2
            assert [b["insert_order"] for b in blocks] == sorted(b["insert_order"] for b in blocks)
            assert metrics_events[2]["requests"]["total"] == 0  # type: ignore[index]
            assert metrics_events[2]["version"] > metrics_events[1]["version"]  # type: ignore[operator]

            # Logs SSE captured live [kv], [pp], [tg], and [cache] messages + structured events
            msgs = [str(e["message"]) for e in log_events]
            assert any("[kv " in m for m in msgs)
            assert any("[pp " in m for m in msgs)
            assert any("[tg " in m for m in msgs)
            assert any("[cache " in m for m in msgs)
            ev_types = {
                e["event"]["type"]  # type: ignore[index]
                for e in log_events
                if isinstance(e.get("event"), dict)
            }
            assert {"kv_plan", "pp_done", "tg_first_token", "tg_done", "cache_admit"} <= ev_types
            kv_plan_ev = next(
                e["event"]  # type: ignore[index]
                for e in log_events
                if isinstance(e.get("event"), dict) and e["event"]["type"] == "kv_plan"  # type: ignore[index]
            )
            assert len(kv_plan_ev["segments"]) >= 2
            admit_ev = next(
                e["event"]  # type: ignore[index]
                for e in log_events
                if isinstance(e.get("event"), dict) and e["event"]["type"] == "cache_admit"  # type: ignore[index]
            )
            assert len(admit_ev["stored_items"]) >= 2

            # Tail replay on a fresh subscriber
            tail_events = await asyncio.wait_for(
                _collect_sse("/v1/logs/stream", "tail=3", lambda evs, _ev: len(evs) >= 3),
                timeout=5.0,
            )
            assert len(tail_events) == 3
    finally:
        app.state.log_broadcaster.detach()
        engine.close()
