from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from covas_inference import _native
from covas_inference.config import ServerSettings
from covas_inference.engine import GenerationChunk, GenerationRequest, GenerationResult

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


class _KvManagerProxy:
    def __init__(self, native_engine: _native.NativeEngine) -> None:
        self._native = native_engine

    def stats(self) -> dict[str, Any]:
        return json.loads(self._native.kv_status_json())


@dataclass(slots=True)
class _ModelInfoProxy:
    description: str
    n_vocab: int
    n_ctx_train: int
    n_layer: int
    n_params: int


@dataclass(slots=True)
class _CtxProxy:
    n_ctx: int
    n_ctx_seq: int
    n_seq_max: int


class _ModelProxy:
    def chat_template_caps(self, _custom_template: str = "") -> _native.ChatTemplateCaps:
        return _native.ChatTemplateCaps()


class NativeEngineAdapter:
    """Async adapter connecting the FastAPI server + Visualizer UI to C++ `_native.NativeEngine`."""

    def __init__(self, native_engine: _native.NativeEngine) -> None:
        self._native = native_engine
        self.model_id = native_engine.model_id
        self.metrics = _MetricsPubSub()
        self.kv_manager = _KvManagerProxy(native_engine)
        self._closed = False

        info = json.loads(native_engine.model_info_json())
        kv = json.loads(native_engine.kv_status_json())
        self.model_info = _ModelInfoProxy(
            description=str(info.get("description", "")),
            n_vocab=int(info.get("n_vocab", 0)),
            n_ctx_train=int(info.get("n_ctx_train", 0)),
            n_layer=int(info.get("n_layer", 0)),
            n_params=int(info.get("n_params", 0)),
        )
        self.ctx = _CtxProxy(
            n_ctx=int(kv.get("n_ctx", info.get("n_ctx", 0))),
            n_ctx_seq=int(kv.get("n_ctx_seq", info.get("n_ctx", 0))),
            n_seq_max=int(kv.get("n_seq_max", 2)),
        )
        self.model = _ModelProxy()

    @classmethod
    def from_settings(cls, settings: ServerSettings) -> NativeEngineAdapter:
        assert settings.model_path is not None
        cfg: dict[str, Any] = {
            "model_path": settings.model_path,
            "n_gpu_layers": settings.n_gpu_layers,
            "main_gpu": settings.main_gpu,
            "split_mode": settings.split_mode,
            "n_ctx": settings.n_ctx,
            "n_batch": settings.n_batch,
            "n_ubatch": settings.n_ubatch,
            "n_seq_max": settings.n_seq_max,
            "n_threads": settings.n_threads,
            "n_threads_batch": settings.n_threads_batch,
            "flash_attn": settings.flash_attn,
            "offload_kqv": settings.offload_kqv,
            "kv_unified": settings.kv_unified,
            "swa_full": settings.swa_full,
            "type_k": settings.type_k,
            "type_v": settings.type_v,
            "kv_cache_mode": settings.kv_cache_mode,
            "kv_cache_storage": settings.kv_cache_storage,
            "kv_cache_max_bytes": settings.kv_cache_max_bytes,
            "kv_cache_max_entries": settings.kv_cache_max_entries,
            "kv_cache_pin_task_root": settings.kv_cache_pin_task_root,
            "kv_cache_target_ratio": settings.kv_cache_target_ratio,
            "kv_cache_recency_weight": settings.kv_cache_recency_weight,
            "kv_cache_frequency_weight": settings.kv_cache_frequency_weight,
            "kv_cache_recency_half_life_seconds": settings.kv_cache_recency_half_life_seconds,
            "kv_cache_recency_half_life_requests": settings.kv_cache_recency_half_life_requests,
            "kv_cache_target_ctx_multiplier": settings.kv_cache_target_ctx_multiplier,
            "kv_cache_max_tokens_per_chunk": settings.kv_cache_max_tokens_per_chunk,
            "chat_template": settings.chat_template,
            "default_max_tokens": settings.default_max_tokens,
            "default_enable_thinking": settings.default_enable_thinking,
            "default_reasoning_format": settings.default_reasoning_format,
        }
        if settings.model_alias:
            cfg["model_alias"] = settings.model_alias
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
        logger.info("[native %s]", ev_type, extra={"covas_event": ev})
        if ev_type in ("cache_admit", "tg_done"):
            self.metrics.bump()

    @staticmethod
    def _build_request_dict(req: GenerationRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "top_k": req.top_k,
            "top_p": req.top_p,
            "min_p": req.min_p,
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
            from covas_inference.engine import TokenLogprobInfo

            lp_toks = raw_lp.get("tokens") or []
            lp_vals = raw_lp.get("token_logprobs") or []
            lp_tops = raw_lp.get("top_logprobs") or []
            for idx, tok_txt in enumerate(lp_toks):
                s_txt = str(tok_txt)
                raw_top = (
                    lp_tops[idx]
                    if idx < len(lp_tops) and isinstance(lp_tops[idx], dict)
                    else {}
                )
                lp_list.append(
                    TokenLogprobInfo(
                        token=0,
                        text=s_txt,
                        raw_bytes=s_txt.encode("utf-8", errors="replace"),
                        logprob=float(lp_vals[idx]) if idx < len(lp_vals) else 0.0,
                        top_logprobs=[
                            {
                                "token": str(k),
                                "logprob": float(v),
                                "bytes": list(str(k).encode("utf-8", errors="replace")),
                            }
                            for k, v in raw_top.items()
                        ],
                    )
                )

        return GenerationResult(
            text=text,
            finish_reason=str(data.get("finish_reason", "stop")),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            cached_tokens=cached,
            completion_tokens=int(usage.get("completion_tokens", 0)),
            logprobs=lp_list,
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
            chunk = GenerationChunk(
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
        return res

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
        return data

    async def reset_metrics(self) -> dict[str, Any]:
        await asyncio.to_thread(self._native.metrics_reset)
        self.metrics.bump()
        return await self.get_metrics()

    async def get_profile(self) -> dict[str, Any]:
        return json.loads(await asyncio.to_thread(self._native.profile_json))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._native.kv_clear(None, "")
