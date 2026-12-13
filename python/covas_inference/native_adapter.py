from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from covas_inference import _native
from covas_inference.config import ServerSettings

logger = logging.getLogger(__name__)


class _MetricsPubSub:
    """Lightweight asyncio pub/sub so /v1/metrics/stream updates whenever NativeEngine mutates."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._version = 0
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[int]]] = set()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def bump(self) -> int:
        with self._lock:
            self._version += 1
            ver = self._version
            subs = list(self._subscribers)
        for loop, q in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(q.put_nowait, ver)
        return ver

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[int]:
        q: asyncio.Queue[int] = asyncio.Queue()
        with self._lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[int]) -> None:
        with self._lock:
            self._subscribers.discard((loop, q))


@dataclass(slots=True)
class GenerationRequest:
    """Normalized internal generation request independent of HTTP schemas."""

    messages: list[dict[str, Any]] | None = None
    prompt: str | None = None
    max_tokens: int = 512
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    typical_p: float = 1.0
    repeat_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    penalty_last_n: int = 64
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    logit_bias: dict[int, float] = field(default_factory=dict)
    grammar: str = ""
    grammar_root: str = "root"
    logprobs: bool = False
    top_logprobs: int = 0
    seq_id: int = 0
    cache_prompt: bool = True
    custom_template: str = ""
    reasoning_effort: str | None = None
    reasoning_budget_tokens: int | None = None
    enable_thinking: bool | None = None
    reasoning_format: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool = False
    chat_template_kwargs: dict[str, Any] | None = None


@dataclass(slots=True)
class TokenLogprobInfo:
    """Log-probability information for one sampled token."""

    token: int
    text: str
    raw_bytes: bytes
    logprob: float
    top_logprobs: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_native(
        cls, token_id: int, token: str, logprob: float, top_logprobs: dict[str, float]
    ) -> TokenLogprobInfo:
        return cls(
            token=token_id,
            text=token,
            raw_bytes=token.encode(),
            logprob=logprob,
            top_logprobs=[
                {"token": text, "logprob": value, "bytes": list(text.encode())}
                for text, value in sorted(top_logprobs.items(), key=lambda item: -item[1])
            ],
        )


@dataclass(slots=True)
class GenerationChunk:
    """Single streamed generation delta or terminal summary."""

    text: str
    token_id: int | None = None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    logprob: TokenLogprobInfo | None = None
    cache_detail: dict[str, Any] | None = None
    timings: dict[str, float] | None = None
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    final_message: dict[str, Any] | None = None


@dataclass(slots=True)
class GenerationResult:
    """Complete non-streaming generation output and token accounting."""

    text: str
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    logprobs: list[TokenLogprobInfo] = field(default_factory=list)
    cache_detail: dict[str, Any] | None = None
    timings: dict[str, float] | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class NativeEngineAdapter:
    """Async adapter connecting the FastAPI server + Visualizer UI to C++ `_native.NativeEngine`."""

    def __init__(self, native_engine: _native.NativeEngine) -> None:
        self._native = native_engine
        self.model_id = native_engine.model_id
        self.metrics = _MetricsPubSub()
        self.model = native_engine.model
        self.model_info = self.model.info()
        kv = json.loads(native_engine.kv_status_json())
        self.context_info = {key: kv[key] for key in ("n_ctx", "n_ctx_seq", "n_seq_max")}

    @classmethod
    def from_settings(cls, settings: ServerSettings) -> NativeEngineAdapter:
        if not settings.model_path:
            raise ValueError("model_path is required")
        cfg = settings.model_dump(
            exclude={"host", "port", "cors_origins", "log_level", "llama_log_level"},
            exclude_none=True,
        )
        # Auto-apply catalog chat_template_patches and split_tokens for known models
        try:
            from pathlib import Path

            catalog_path = Path(__file__).resolve().parent / "data" / "model_profiles.json"
            if catalog_path.is_file():
                cat = json.loads(catalog_path.read_text(encoding="utf-8"))
                entry = (cat.get("models") or {}).get(Path(settings.model_path).name)
                if isinstance(entry, dict):
                    if entry.get("chat_template_patches"):
                        cfg["chat_template_patches"] = entry["chat_template_patches"]
                    if entry.get("split_tokens"):
                        cfg["split_tokens"] = entry["split_tokens"]
        except Exception:
            pass
        return cls(_native.NativeEngine.from_json(json.dumps(cfg)))

    def _emit_native_event(self, ev_json: str) -> None:
        try:
            ev = json.loads(ev_json)
        except Exception:
            return
        ev_type = ev.get("type", "event")
        logger.info("[%s %s]", ev_type.partition("_")[0], ev_type, extra={"covas_event": ev})

    @staticmethod
    def _build_request_dict(req: GenerationRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "top_k": req.top_k,
            "top_p": req.top_p,
            "min_p": req.min_p,
            "typical_p": req.typical_p,
            "penalty_last_n": req.penalty_last_n,
            "grammar_root": req.grammar_root,
            "repeat_penalty": req.repeat_penalty,
            "frequency_penalty": req.frequency_penalty,
            "presence_penalty": req.presence_penalty,
            "seq_id": req.seq_id,
            "use_cache": req.cache_prompt,
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.stop:
            payload["stop"] = list(req.stop)
        if req.logit_bias:
            payload["logit_bias"] = {str(k): v for k, v in req.logit_bias.items()}
        if req.grammar:
            payload["grammar"] = req.grammar
        if req.logprobs or (req.top_logprobs and req.top_logprobs > 0):
            payload["logprobs"] = max(1, int(req.top_logprobs or 1))
        if req.messages is not None:
            payload["messages"] = list(req.messages)
            if req.tools:
                payload["tools"] = list(req.tools)
            if req.tool_choice is not None:
                payload["tool_choice"] = req.tool_choice
            payload["parallel_tool_calls"] = req.parallel_tool_calls
            if req.enable_thinking is not None:
                payload["enable_thinking"] = req.enable_thinking
            if req.reasoning_format is not None:
                payload["reasoning_format"] = req.reasoning_format
            if req.reasoning_effort is not None:
                payload["reasoning_effort"] = req.reasoning_effort
            if req.reasoning_budget_tokens is not None:
                payload["reasoning_budget"] = int(req.reasoning_budget_tokens)
            if req.custom_template:
                payload["chat_template"] = req.custom_template
            if req.chat_template_kwargs:
                payload["chat_template_kwargs"] = dict(req.chat_template_kwargs)
        else:
            payload["prompt"] = req.prompt or ""
        return payload

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        payload = json.dumps(self._build_request_dict(req))
        is_chat = req.messages is not None

        def _run() -> dict[str, Any]:
            raw = (
                self._native.chat_json(payload, on_event=self._emit_native_event)
                if is_chat
                else self._native.complete_json(payload, on_event=self._emit_native_event)
            )
            return json.loads(raw)

        data = await asyncio.to_thread(_run)
        self.metrics.bump()
        usage = data.get("usage") or {}
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        if is_chat:
            msg = data.get("message") or {}
            text = str(msg.get("content") or "")
            reasoning = msg.get("reasoning_content")
            tool_calls = msg.get("tool_calls")
        else:
            text = str(data.get("text") or "")
            reasoning = None
            tool_calls = None

        lp_list = []
        raw_lp = data.get("logprobs")
        if isinstance(raw_lp, dict):
            lp_list = [
                TokenLogprobInfo.from_native(*row)
                for row in zip(
                    raw_lp["token_ids"],
                    raw_lp["tokens"],
                    raw_lp["token_logprobs"],
                    raw_lp["top_logprobs"],
                    strict=True,
                )
            ]

        return GenerationResult(
            text=text,
            finish_reason=str(data.get("finish_reason", "stop")),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            cached_tokens=cached,
            completion_tokens=int(usage.get("completion_tokens", 0)),
            logprobs=lp_list,
            cache_detail=data.get("covas_cache"),
            timings=data.get("timings"),
            reasoning_content=reasoning,
            tool_calls=tool_calls,
        )

    async def stream_generate(self, req: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[GenerationChunk | Exception | None] = asyncio.Queue()
        cancel_tok = _native.CancelToken()
        payload = json.dumps(self._build_request_dict(req))
        is_chat = req.messages is not None

        def _on_delta(d_json: str) -> None:
            d = json.loads(d_json)
            tc_list = None
            if "tool_call" in d:
                tc = d["tool_call"]
                tc_list = [
                    {
                        "index": tc.get("index", 0),
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": tc.get("arguments", ""),
                        },
                    }
                ]
            info = TokenLogprobInfo.from_native(**d["logprob"]) if "logprob" in d else None
            chunk = GenerationChunk(
                logprob=info,
                token_id=info.token if info else None,
                text=str(d.get("content", d.get("text", ""))),
                reasoning_content=str(d.get("reasoning_content", "")),
                tool_calls=tc_list,
            )
            loop.call_soon_threadsafe(q.put_nowait, chunk)

        def _worker() -> None:
            try:
                raw = (
                    self._native.chat_json(
                        payload,
                        on_delta=_on_delta,
                        on_event=self._emit_native_event,
                        cancel_token=cancel_tok,
                    )
                    if is_chat
                    else self._native.complete_json(
                        payload,
                        on_delta=_on_delta,
                        on_event=self._emit_native_event,
                        cancel_token=cancel_tok,
                    )
                )
                data = json.loads(raw)
                usage = data.get("usage") or {}
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                final_chunk = GenerationChunk(
                    text="",
                    cache_detail=data.get("covas_cache"),
                    timings=data.get("timings"),
                    finish_reason=str(data.get("finish_reason", "stop")),
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    cached_tokens=cached,
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                )
                loop.call_soon_threadsafe(q.put_nowait, final_chunk)
                self.metrics.bump()
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancel_tok.trigger()

    async def tokenize(
        self,
        text: str,
        *,
        add_special: bool = False,
        parse_special: bool = True,
    ) -> list[int]:
        raw = await asyncio.to_thread(
            self._native.tokenize_json,
            json.dumps(
                {"content": text, "add_special": add_special, "parse_special": parse_special}
            ),
        )
        return list(json.loads(raw).get("tokens", []))

    async def detokenize(
        self,
        tokens: list[int],
        *,
        remove_special: bool = False,
        unparse_special: bool = False,
    ) -> str:
        raw = await asyncio.to_thread(
            self._native.detokenize_json,
            json.dumps(
                {
                    "tokens": tokens,
                    "remove_special": remove_special,
                    "unparse_special": unparse_special,
                }
            ),
        )
        return str(json.loads(raw).get("content", ""))

    async def kv_status(self) -> dict[str, Any]:
        return json.loads(await asyncio.to_thread(self._native.kv_status_json))

    async def kv_clear(
        self,
        seq_id: int | None = None,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        await asyncio.to_thread(self._native.kv_clear, seq_id, task_hash or "")
        self.metrics.bump()
        return await self.kv_status()

    async def kv_prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        req = {
            "target_bytes": target_bytes,
            "max_entries": max_entries,
            "task_hash": task_hash or "",
        }
        res = json.loads(await asyncio.to_thread(self._native.kv_prune_json, json.dumps(req)))
        self.metrics.bump()
        return {**await self.kv_status(), "prune_result": res}

    async def get_metrics(
        self,
        recent: int = 0,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        data = json.loads(await asyncio.to_thread(self._native.metrics_json))
        data["version"] = self.metrics.version
        rec_list = list(data.get("recent") or [])
        if task_hash:
            rec_list = [r for r in rec_list if r.get("task_hash") == task_hash]
        if recent > 0:
            data["recent"] = rec_list[-recent:]
        elif recent == 0:
            data["recent"] = rec_list
        if task_hash:
            data["by_task"] = {k: v for k, v in data["by_task"].items() if k == task_hash}
        data["recent_requests"] = data["recent"]
        data["model"] = {"model_id": self.model_id, **self.context_info}
        return data

    async def reset_metrics(self) -> dict[str, Any]:
        await asyncio.to_thread(self._native.metrics_reset)
        self.metrics.bump()
        return await self.get_metrics()

    async def get_profile(self) -> dict[str, Any]:
        return json.loads(await asyncio.to_thread(self._native.profile_json))

    def close(self) -> None:
        if self._native is not None:
            self._native.kv_clear(None, "")
            self._native = None
            self.model = None
