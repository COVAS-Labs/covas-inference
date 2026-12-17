"""Sampling defaults and request precedence through the shared native engine."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from covas_inference import GenerationRequest, InferenceEngine, ServerSettings, _native, create_app
from covas_inference.cli import _build_parser, _settings_from_args

from tests.helpers.tiny_gguf import write_tiny_llama_gguf

CATALOG = json.loads(
    (Path(__file__).parents[1] / "python/covas_inference/data/model_profiles.json").read_text()
)["models"]
QWEN = "Qwen3.5-9B-UD-Q4_K_XL.gguf"
CHAT = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 1}


def _engine(tmp_path: Path, filename: str, **settings) -> _native.NativeEngine:
    path = write_tiny_llama_gguf(tmp_path / filename)
    return _native.NativeEngine.from_json(
        json.dumps(
            {
                "model_path": str(path),
                "model_alias": "test-alias",
                "device": "cpu",
                "n_ctx": 256,
                "n_batch": 64,
                "n_ubatch": 32,
                **settings,
            }
        )
    )


@pytest.mark.parametrize("filename", CATALOG)
def test_shipped_sampling_defaults(tmp_path: Path, filename: str) -> None:
    engine = _engine(tmp_path, filename)
    profile = json.loads(engine.profile_json())
    assert profile["normalize_requested_temperature"] is True
    assert profile["sampling_sources"] == CATALOG[filename]["sampling_sources"]
    assert profile["sampling_sources"]
    for enabled in (True, False):
        req = {**CHAT, "enable_thinking": enabled}
        actual = json.loads(engine.chat_json(json.dumps(req)))["sampling"]
        if filename.startswith("Qwen"):
            q35 = filename.startswith("Qwen3.5")
            temperature = (1.0 if q35 else 0.6) if enabled else 0.7
            expected = (temperature, 0.95 if enabled else 0.8, 20, 0, 1.5 if q35 else 0)
        elif filename.startswith("Ministral"):
            expected = (0.1, 1.0, 0, 0, 0)
        else:
            expected = (1.0, 0.95, 64, 0, 0)
        assert tuple(
            actual[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
        ) == pytest.approx(expected)
        assert actual["repeat_penalty"] == 1
        if enabled:
            assert actual == profile["sampling"]


def test_temperature_multiplier_and_explicit_overrides(tmp_path: Path) -> None:
    engine = _engine(tmp_path, QWEN, default_reasoning_effort="none")

    def chat(**kwargs):
        return json.loads(engine.chat_json(json.dumps({**CHAT, **kwargs})))["sampling"]

    assert chat()["temperature"] == pytest.approx(0.7)
    assert chat(temperature=1)["temperature"] == pytest.approx(0.7)
    assert chat(temperature=0.5)["temperature"] == pytest.approx(0.35)
    assert chat(temperature=0.5, reasoning_effort="low")["temperature"] == pytest.approx(0.5)
    assert (
        chat(temperature=0.5, chat_template_kwargs={"enable_thinking": True})["temperature"] == 0.5
    )
    assert chat(enable_thinking=False, chat_template_kwargs={"enable_thinking": True})[
        "top_p"
    ] == pytest.approx(0.8)
    custom = dict(
        temperature=0,
        top_p=1,
        top_k=0,
        min_p=0.12,
        presence_penalty=0,
        repeat_penalty=1.1,
        frequency_penalty=-0.2,
        typical_p=0.9,
        penalty_last_n=0,
    )
    assert chat(**custom) == pytest.approx(custom)
    assert chat()["presence_penalty"] == 1.5


@pytest.mark.parametrize(
    "normalize,base,expected", [(True, 0.4, 0.2), (False, 0.4, 0.5), (True, 0, 0)]
)
def test_startup_override_both_endpoints(
    tmp_path: Path, normalize: bool, base: float, expected: float
) -> None:
    engine = _engine(
        tmp_path, QWEN, default_temperature=base, normalize_requested_temperature=normalize
    )
    for send, body in [
        (engine.chat_json, CHAT),
        (engine.complete_json, {"prompt": "Hello", "max_tokens": 1}),
    ]:
        assert json.loads(send(json.dumps(body)))["sampling"]["temperature"] == pytest.approx(base)
        response = json.loads(send(json.dumps({**body, "temperature": 0.5})))
        assert response["sampling"]["temperature"] == pytest.approx(expected)
        assert response["sampling"]["top_k"] == 20


def test_unknown_model_and_cli(tmp_path: Path) -> None:
    engine = _engine(tmp_path, "other.gguf", model_alias=QWEN)
    actual = json.loads(engine.chat_json(json.dumps(CHAT)))["sampling"]
    assert actual["temperature"] == pytest.approx(0.7)
    assert actual["min_p"] == pytest.approx(0.05)
    assert actual["top_k"] == 40
    args = _build_parser().parse_args(
        ["--no-normalize-requested-temperature", "--default-temperature", "0"]
    )
    settings = _settings_from_args(args)
    assert settings.normalize_requested_temperature is False
    assert settings.default_temperature == 0
    with pytest.raises(ValueError, match="default_temperature"):
        _engine(tmp_path, "invalid.gguf", default_temperature=-1)


async def test_fastapi_omission_and_explicit_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = ServerSettings(
        model_path=str(write_tiny_llama_gguf(tmp_path / QWEN)),
        n_gpu_layers=0,
        n_ctx=256,
        n_batch=64,
        n_ubatch=32,
        default_enable_thinking=False,
    )
    payloads = []
    build = InferenceEngine._build_request_dict

    def capture(req: GenerationRequest):
        data = build(req)
        payloads.append(data)
        return data

    monkeypatch.setattr(InferenceEngine, "_build_request_dict", staticmethod(capture))
    app = create_app(settings=settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        profile = (await client.get("/v1/models/profile")).json()
        assert profile["sampling"]["temperature"] == pytest.approx(0.7)
        assert profile["sampling"]["presence_penalty"] == 1.5
        for route, body in [
            ("chat/completions", CHAT),
            ("completions", {"prompt": "Hi", "max_tokens": 1}),
        ]:
            url = "/v1/" + route
            (await client.post(url, json=body)).raise_for_status()
            assert not set(profile["sampling"]).intersection(payloads[-1])
            (
                await client.post(
                    url,
                    json={
                        **body,
                        "temperature": 0,
                        "presence_penalty": 0,
                        "top_k": 0,
                        "repetition_penalty": 1.2,
                        "stream": True,
                    },
                )
            ).raise_for_status()
            assert (
                payloads[-1]["temperature"]
                == payloads[-1]["top_k"]
                == payloads[-1]["presence_penalty"]
                == 0
            )
            assert payloads[-1]["repeat_penalty"] == 1.2
