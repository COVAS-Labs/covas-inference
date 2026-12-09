from __future__ import annotations

import asyncio
import codecs
import logging
import math
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from covas_inference import _native
from covas_inference.kv.manager import KvCacheManager, PrefixKvCacheManager
from covas_inference.kv.rerope import ReRopeKvCacheManager
from covas_inference.kv.types import FinalizeResult, PrefillResult
from covas_inference.metrics import MetricsTracker
from covas_inference.prompt.pipeline import DefaultPromptPipeline, PromptPipeline
from covas_inference.prompt.types import CompiledPrompt

logger = logging.getLogger(__name__)

_STANDARD_REASONING_EFFORTS = frozenset(
    {"none", "off", "minimal", "low", "medium", "high", "max"}
)


@dataclass(slots=True)
class ReasoningConfig:
    """Server defaults for thinking toggles, reasoning_format, and effort-to-budget mapping."""

    default_reasoning_format: str = "auto"
    default_enable_thinking: bool = True
    default_reasoning_effort: str | None = None
    budget_by_effort: dict[str, int] = field(
        default_factory=lambda: {
            "minimal": 64,
            "low": 256,
            "medium": 1024,
            "high": 4096,
        }
    )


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


class _StopSequenceBuffer:
    """Holds back trailing text/token pairs so multi-token stop strings never leak."""

    def __init__(self, stop_sequences: list[str]) -> None:
        self._stops = list(dict.fromkeys(s for s in stop_sequences if s))
        self._max_len = max((len(s) for s in self._stops), default=0)
        self._buf = ""
        self._items: deque[tuple[str, int | None]] = deque()

    def _consume_chars(self, count: int) -> list[tuple[str, int | None]]:
        if count <= 0:
            return []
        emitted: list[tuple[str, int | None]] = []
        remaining = count
        while remaining > 0 and self._items:
            piece, tok = self._items[0]
            if len(piece) <= remaining:
                self._items.popleft()
                if piece:
                    emitted.append((piece, tok))
                remaining -= len(piece)
            else:
                emitted.append((piece[:remaining], None))
                self._items[0] = (piece[remaining:], None)
                remaining = 0
        self._buf = self._buf[count:]
        return emitted

    def push(
        self,
        piece: str,
        token_id: int | None = None,
    ) -> tuple[list[tuple[str, int | None]], bool]:
        if not self._stops:
            return ([(piece, token_id)] if piece else []), False

        if piece:
            self._buf += piece
            self._items.append((piece, token_id))

        earliest: int | None = None
        for stop in self._stops:
            idx = self._buf.find(stop)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx

        if earliest is not None:
            emitted = self._consume_chars(earliest)
            self._buf = ""
            self._items.clear()
            return emitted, True

        hold = self._max_len - 1
        if hold <= 0:
            emitted = [item for item in self._items if item[0]]
            self._buf = ""
            self._items.clear()
            return emitted, False

        if len(self._buf) > hold:
            safe = len(self._buf) - hold
            emitted = self._consume_chars(safe)
            return emitted, False

        return [], False

    def flush(self) -> list[tuple[str, int | None]]:
        emitted = [item for item in self._items if item[0]]
        self._buf = ""
        self._items.clear()
        return emitted


def _format_tool_call_delta(delta: _native.ParsedChatDelta) -> list[dict[str, Any]] | None:
    if delta.tool_call_index < 0:
        return None
    tc = delta.tool_call_delta
    entry: dict[str, Any] = {"index": delta.tool_call_index}
    if tc.id:
        entry["id"] = tc.id
        entry["type"] = "function"
    fn: dict[str, Any] = {}
    if tc.name:
        fn["name"] = tc.name
    if tc.arguments:
        fn["arguments"] = tc.arguments
    if fn:
        entry["function"] = fn
    return [entry]


class InferenceEngine:
    """Thread-safe async orchestrator over Model, Context, PromptPipeline, and KvCacheManager."""

    def __init__(
        self,
        model: _native.Model,
        ctx: _native.Context,
        model_id: str,
        prompt_pipeline: PromptPipeline | None = None,
        kv_manager: KvCacheManager | None = None,
        reasoning_config: ReasoningConfig | None = None,
    ) -> None:
        self.model = model
        self.ctx = ctx
        self.model_id = model_id
        self.model_info = model.info()
        self.prompt_pipeline: PromptPipeline = prompt_pipeline or DefaultPromptPipeline(model)
        if kv_manager is not None:
            self.kv_manager: KvCacheManager = kv_manager
        elif (
            ctx.kv_unified
            and ctx.n_seq_max >= 2
            and ctx.memory_can_shift()
            and not self.model_info.is_recurrent
            and not self.model_info.is_hybrid
        ):
            self.kv_manager = ReRopeKvCacheManager(ctx)
        else:
            self.kv_manager = PrefixKvCacheManager(ctx)
        self.reasoning_config = reasoning_config or ReasoningConfig()
        self.metrics = MetricsTracker()
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="covas-infer")

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def _resolve_reasoning(
        self,
        req: GenerationRequest,
    ) -> tuple[bool, int, str, dict[str, Any]]:
        reasoning_format = (
            req.reasoning_format
            if req.reasoning_format is not None
            else self.reasoning_config.default_reasoning_format
        )
        template_kwargs = dict(req.chat_template_kwargs or {})

        raw_effort = (
            req.reasoning_effort
            if req.reasoning_effort is not None
            else self.reasoning_config.default_reasoning_effort
        )
        effort = raw_effort.strip() if isinstance(raw_effort, str) else None
        if effort == "":
            effort = None

        caps = self.model.chat_template_caps(req.custom_template)
        if effort is not None:
            effort_lc = effort.lower()
            if (
                effort in caps.reasoning_effort_rejected
                or effort_lc in caps.reasoning_effort_rejected
            ):
                supported = ", ".join(caps.reasoning_effort_levels) or "none"
                raise ValueError(
                    f"reasoning_effort {effort!r} is rejected by the chat template "
                    f"(supported template levels: {supported})"
                )
            if (
                effort_lc not in _STANDARD_REASONING_EFFORTS
                and effort not in caps.reasoning_effort_levels
            ):
                raise ValueError(
                    f"Unsupported reasoning_effort {effort!r}; expected one of "
                    f"{sorted(_STANDARD_REASONING_EFFORTS)} or {caps.reasoning_effort_levels}"
                )
        else:
            effort_lc = ""

        if req.enable_thinking is not None:
            enable_thinking = req.enable_thinking
        elif effort_lc in ("none", "off"):
            enable_thinking = False
        elif effort is not None:
            enable_thinking = True
        elif isinstance(template_kwargs.get("enable_thinking"), bool):
            enable_thinking = template_kwargs["enable_thinking"]
        else:
            enable_thinking = self.reasoning_config.default_enable_thinking

        if effort_lc in ("none", "off"):
            if effort in caps.reasoning_effort_levels:
                template_kwargs.setdefault("reasoning_effort", effort)
            else:
                template_kwargs.pop("reasoning_effort", None)

            if req.reasoning_budget_tokens is not None:
                budget_tokens = req.reasoning_budget_tokens
            elif not caps.supports_enable_thinking and caps.supports_thinking:
                budget_tokens = 0
            else:
                budget_tokens = -1
        elif effort is not None:
            if caps.supports_reasoning_effort:
                template_kwargs.setdefault("reasoning_effort", effort)
                budget_tokens = (
                    req.reasoning_budget_tokens if req.reasoning_budget_tokens is not None else -1
                )
            elif req.reasoning_budget_tokens is not None:
                budget_tokens = req.reasoning_budget_tokens
            elif effort_lc == "max":
                budget_tokens = -1
            else:
                budget_tokens = self.reasoning_config.budget_by_effort.get(effort_lc, -1)
        else:
            budget_tokens = (
                req.reasoning_budget_tokens if req.reasoning_budget_tokens is not None else -1
            )

        return enable_thinking, budget_tokens, reasoning_format, template_kwargs

    def _compile_prompt(
        self,
        req: GenerationRequest,
        *,
        enable_thinking: bool,
        reasoning_format: str,
        template_kwargs: dict[str, Any],
    ) -> CompiledPrompt:
        if req.messages is not None:
            if isinstance(self.prompt_pipeline, DefaultPromptPipeline):
                return self.prompt_pipeline.compile_chat(
                    req.messages,
                    add_generation_prompt=True,
                    custom_template=req.custom_template,
                    tools=req.tools,
                    tool_choice=req.tool_choice,
                    parallel_tool_calls=req.parallel_tool_calls,
                    enable_thinking=enable_thinking,
                    reasoning_format=reasoning_format,
                    chat_template_kwargs=template_kwargs or None,
                    grammar=req.grammar if not req.tools else "",
                )
            return self.prompt_pipeline.compile_chat(
                req.messages,
                add_generation_prompt=True,
                custom_template=req.custom_template,
            )
        if req.prompt is not None:
            return self.prompt_pipeline.compile_text(req.prompt, add_special=True)
        raise ValueError("Either 'messages' or 'prompt' must be provided")

    def _build_sampler(
        self,
        req: GenerationRequest,
        chat_session: _native.ChatSession | None = None,
        reasoning_budget_tokens: int = -1,
    ) -> _native.Sampler:
        cfg = _native.SamplerConfig(
            seed=0xFFFFFFFF if req.seed is None else (req.seed & 0xFFFFFFFF),
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            min_p=req.min_p,
            typical_p=req.typical_p,
            penalty_last_n=req.penalty_last_n,
            repeat_penalty=req.repeat_penalty,
            frequency_penalty=req.frequency_penalty,
            presence_penalty=req.presence_penalty,
            logit_bias=list(req.logit_bias.items()),
            grammar=req.grammar,
            grammar_root=req.grammar_root,
            reasoning_budget_tokens=reasoning_budget_tokens,
        )
        return _native.Sampler(self.model, cfg, chat_session)

    def _extract_token_logprob(
        self,
        tok: int,
        piece_bytes: bytes,
        req: GenerationRequest,
    ) -> TokenLogprobInfo:
        k = max(1, req.top_logprobs)
        top = self.ctx.get_top_logprobs(-1, k)
        chosen_logprob: float | None = None
        top_entries: list[dict[str, Any]] = []

        for entry in top:
            entry_bytes = entry.piece_bytes
            entry_text = entry_bytes.decode("utf-8", errors="replace")
            if entry.token == tok:
                chosen_logprob = entry.logprob
            if req.top_logprobs > 0:
                top_entries.append(
                    {
                        "token": entry_text,
                        "logprob": entry.logprob,
                        "bytes": list(entry_bytes),
                    }
                )

        if chosen_logprob is None:
            logits = self.ctx.get_logits(-1)
            max_l = max(logits)
            log_z = max_l + math.log(sum(math.exp(x - max_l) for x in logits))
            chosen_logprob = logits[tok] - log_z

        return TokenLogprobInfo(
            token=tok,
            text=piece_bytes.decode("utf-8", errors="replace"),
            raw_bytes=piece_bytes,
            logprob=chosen_logprob,
            top_logprobs=top_entries,
        )

    def _build_telemetry(
        self,
        prefill_res: PrefillResult,
        fin_res: FinalizeResult,
        prompt_compile_ms: float,
        ttft_ms: float,
        generation_ms: float,
        completion_tokens: int,
        total_ms: float,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        segments_out: list[dict[str, Any]] = []
        for seg in prefill_res.segments:
            stored_size = fin_res.stored_sizes.get(seg.msg_hash) if seg.msg_hash else None
            stored = seg.status == "miss" and stored_size is not None
            kv_bytes = stored_size if stored else seg.kv_bytes
            ts = fin_res.stored_timestamps.get(seg.msg_hash) if stored else None
            first_inserted_at = ts[0] if ts is not None else seg.first_inserted_at
            last_used_at = ts[1] if ts is not None else seg.last_used_at
            segments_out.append(
                {
                    "index": seg.index,
                    "name": seg.name,
                    "role": seg.role,
                    "msg_hash": seg.msg_hash,
                    "start_pos": seg.start_pos,
                    "end_pos": seg.end_pos,
                    "n_tokens": seg.n_tokens,
                    "status": seg.status,
                    "rerope_shift": seg.rerope_shift,
                    "cached_base_pos": seg.cached_base_pos,
                    "reuse_count": seg.reuse_count,
                    "kv_bytes": kv_bytes,
                    "restore_ms": round(seg.restore_ms, 3),
                    "stored": stored,
                    "first_inserted_at": first_inserted_at,
                    "last_used_at": last_used_at,
                }
            )

        prompt_tokens = prefill_res.prompt_tokens
        hit_ratio = (
            round(prefill_res.cached_tokens / prompt_tokens, 4)
            if prompt_tokens > 0
            else 0.0
        )
        cache_detail: dict[str, Any] = {
            "mode": prefill_res.mode,
            "enabled": prefill_res.cache_enabled,
            "task_hash": prefill_res.task_hash,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": prefill_res.cached_tokens,
            "decoded_tokens": prefill_res.decoded_tokens,
            "hit_ratio": hit_ratio,
            "cache_hits": prefill_res.cache_hits,
            "cache_misses": prefill_res.cache_misses,
            "stored_entries": fin_res.stored_entries,
            "stored_bytes": fin_res.stored_bytes,
            "task_entry_count": fin_res.task_entry_count,
            "task_total_bytes": fin_res.task_total_bytes,
            "evicted_entries": fin_res.evicted_entries,
            "evicted_bytes": fin_res.evicted_bytes,
            "cache_total_entries": fin_res.cache_total_entries,
            "cache_total_bytes": fin_res.cache_total_bytes,
            "cache_pressure": fin_res.cache_pressure,
            "segments": segments_out,
        }

        decode_ms = prefill_res.prefill_decode_ms
        prefill_total_ms = prefill_res.prefill_total_ms
        prompt_eval_tps = (
            (prefill_res.decoded_tokens / (decode_ms / 1000.0))
            if decode_ms > 0.0 and prefill_res.decoded_tokens > 0
            else 0.0
        )
        effective_prompt_tps = (
            (prompt_tokens / (prefill_total_ms / 1000.0))
            if prefill_total_ms > 0.0 and prompt_tokens > 0
            else 0.0
        )
        generation_tps = (
            (completion_tokens / (generation_ms / 1000.0))
            if generation_ms > 0.0 and completion_tokens > 0
            else 0.0
        )
        timings: dict[str, float] = {
            "prompt_compile_ms": round(prompt_compile_ms, 3),
            "cache_restore_ms": round(prefill_res.cache_restore_ms, 3),
            "cache_rerope_ms": round(prefill_res.cache_rerope_ms, 3),
            "prefill_decode_ms": round(decode_ms, 3),
            "prefill_total_ms": round(prefill_total_ms, 3),
            "ttft_ms": round(ttft_ms, 3),
            "generation_ms": round(generation_ms, 3),
            "cache_rotate_ms": round(fin_res.cache_rotate_ms, 3),
            "cache_serialize_ms": round(fin_res.cache_serialize_ms, 3),
            "cache_store_ms": round(fin_res.cache_store_ms, 3),
            "cache_prune_ms": round(fin_res.cache_prune_ms, 3),
            "total_ms": round(total_ms, 3),
            "prompt_eval_tps": round(prompt_eval_tps, 1),
            "effective_prompt_tps": round(effective_prompt_tps, 1),
            "generation_tps": round(generation_tps, 1),
        }
        return cache_detail, timings

    def _emit_chat_items(
        self,
        chat_session: _native.ChatSession | None,
        items: list[tuple[str, int | None]],
        emit_chunk: Callable[[GenerationChunk], None],
        token_id: int | None = None,
        logprob_info: TokenLogprobInfo | None = None,
    ) -> None:
        if chat_session is None:
            combined = "".join(p for p, _ in items)
            if combined or logprob_info is not None:
                emit_chunk(
                    GenerationChunk(
                        text=combined,
                        token_id=token_id,
                        logprob=logprob_info,
                    )
                )
            return

        attached_lp = logprob_info
        for piece, tok in items:
            if not piece:
                continue
            deltas = (
                chat_session.feed_token(piece, tok)
                if tok is not None
                else chat_session.feed_text(piece)
            )
            for delta in deltas:
                tc_delta = _format_tool_call_delta(delta)
                if delta.content_delta or delta.reasoning_content_delta or tc_delta is not None:
                    emit_chunk(
                        GenerationChunk(
                            text=delta.content_delta,
                            reasoning_content=delta.reasoning_content_delta,
                            tool_calls=tc_delta,
                            token_id=token_id if attached_lp is not None else None,
                            logprob=attached_lp,
                        )
                    )
                    attached_lp = None

        if attached_lp is not None:
            emit_chunk(
                GenerationChunk(
                    text="",
                    token_id=token_id,
                    logprob=attached_lp,
                )
            )

    def _run_generation_sync(
        self,
        req: GenerationRequest,
        emit_chunk: Callable[[GenerationChunk], None],
        cancel_event: threading.Event,
    ) -> None:
        t_req_start = time.perf_counter()

        t_compile = time.perf_counter()
        if req.messages is not None:
            enable_thinking, budget_tokens, reasoning_format, template_kwargs = (
                self._resolve_reasoning(req)
            )
        else:
            enable_thinking = True
            budget_tokens = (
                req.reasoning_budget_tokens if req.reasoning_budget_tokens is not None else -1
            )
            reasoning_format = "auto"
            template_kwargs = {}

        compiled = self._compile_prompt(
            req,
            enable_thinking=enable_thinking,
            reasoning_format=reasoning_format,
            template_kwargs=template_kwargs,
        )
        prompt_compile_ms = (time.perf_counter() - t_compile) * 1000.0
        prompt_tokens = len(compiled.tokens)
        chat_session: _native.ChatSession | None = compiled.chat_session

        self.ctx.clear_abort()
        prefill_res = self.kv_manager.prefill(
            compiled,
            seq_id=req.seq_id,
            use_cache=req.cache_prompt,
            cancel_event=cancel_event,
        )
        if prefill_res.aborted or cancel_event.is_set():
            total_ms = (time.perf_counter() - t_req_start) * 1000.0
            cache_detail, timings = self._build_telemetry(
                prefill_res,
                FinalizeResult(),
                prompt_compile_ms,
                total_ms,
                0.0,
                0,
                total_ms,
            )
            emit_chunk(
                GenerationChunk(
                    text="",
                    finish_reason="stop",
                    prompt_tokens=prompt_tokens,
                    cached_tokens=prefill_res.cached_tokens,
                    completion_tokens=0,
                    cache_detail=cache_detail,
                    timings=timings,
                )
            )
            return

        cached_tokens = prefill_res.cached_tokens
        finalized = False

        def _do_finalize() -> FinalizeResult:
            nonlocal finalized
            if not finalized:
                finalized = True
                return self.kv_manager.finalize_request(prefill_res)
            return FinalizeResult()

        try:
            sampler = self._build_sampler(
                req,
                chat_session=chat_session,
                reasoning_budget_tokens=budget_tokens,
            )
            utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            stops = list(req.stop)
            if chat_session is not None:
                stops.extend(chat_session.additional_stops())
            stop_buf = _StopSequenceBuffer(stops)

            cur_pos = prompt_tokens
            n_ctx_seq = self.ctx.n_ctx_seq
            completion_tokens = 0
            finish_reason = "length"
            matched_stop = False
            aborted = False
            ttft_ms: float | None = None

            if req.max_tokens <= 0:
                ttft_ms = (time.perf_counter() - t_req_start) * 1000.0
                fin_res = _do_finalize()
                total_ms = (time.perf_counter() - t_req_start) * 1000.0
                cache_detail, timings = self._build_telemetry(
                    prefill_res,
                    fin_res,
                    prompt_compile_ms,
                    ttft_ms,
                    0.0,
                    0,
                    total_ms,
                )
                self.metrics.record(
                    prompt_tokens=prompt_tokens,
                    cached_tokens=cached_tokens,
                    decoded_tokens=prefill_res.decoded_tokens,
                    completion_tokens=0,
                    finish_reason="length",
                    aborted=False,
                    cache_detail=cache_detail,
                    timings=timings,
                )
                emit_chunk(
                    GenerationChunk(
                        text="",
                        finish_reason="length",
                        prompt_tokens=prompt_tokens,
                        cached_tokens=cached_tokens,
                        completion_tokens=0,
                        cache_detail=cache_detail,
                        timings=timings,
                    )
                )
                return

            t_gen_start = time.perf_counter()
            task_tag = prefill_res.task_hash[:12] if prefill_res.task_hash else "-"
            last_tg_log = t_gen_start
            for _ in range(req.max_tokens):
                if cancel_event.is_set() or self.ctx.is_aborted():
                    finish_reason = "stop"
                    aborted = True
                    break

                tok = sampler.sample(self.ctx, -1)
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t_req_start) * 1000.0
                    if logger.isEnabledFor(logging.INFO):
                        logger.info(
                            "[tg task=%s] first_token ttft=%.1fms",
                            task_tag,
                            ttft_ms,
                            extra={
                                "covas_event": {
                                    "type": "tg_first_token",
                                    "task_hash": prefill_res.task_hash,
                                    "task_tag": task_tag,
                                    "ttft_ms": round(ttft_ms, 2),
                                    "max_tokens": req.max_tokens,
                                }
                            },
                        )

                if self.model.is_eog(tok):
                    finish_reason = "stop"
                    break

                special = bool(chat_session is not None and chat_session.is_preserved_token(tok))
                piece_bytes = self.model.token_to_piece_bytes(tok, 0, special)
                logprob_info = (
                    self._extract_token_logprob(tok, piece_bytes, req) if req.logprobs else None
                )
                piece_text = utf8_decoder.decode(piece_bytes, final=False)
                completion_tokens += 1

                if logger.isEnabledFor(logging.INFO):
                    now_tg = time.perf_counter()
                    if completion_tokens % 16 == 0 or (now_tg - last_tg_log) >= 0.35:
                        el_ms = (now_tg - t_gen_start) * 1000.0
                        tps = (completion_tokens / (el_ms / 1000.0)) if el_ms > 0 else 0.0
                        rem = max(0, req.max_tokens - completion_tokens)
                        pct = (
                            (completion_tokens / req.max_tokens * 100.0)
                            if req.max_tokens > 0
                            else 100.0
                        )
                        logger.info(
                            "[tg task=%s] %d/%d tok (%.1f%%) remaining=%d | %.1f tok/s (%.1fms)",
                            task_tag,
                            completion_tokens,
                            req.max_tokens,
                            pct,
                            rem,
                            tps,
                            el_ms,
                            extra={
                                "covas_event": {
                                    "type": "tg_progress",
                                    "task_hash": prefill_res.task_hash,
                                    "task_tag": task_tag,
                                    "completion_tokens": completion_tokens,
                                    "max_tokens": req.max_tokens,
                                    "remaining_tokens": rem,
                                    "pct": round(pct, 2),
                                    "tps": round(tps, 1),
                                    "elapsed_ms": round(el_ms, 2),
                                }
                            },
                        )
                        last_tg_log = now_tg

                emit_items, stopped = stop_buf.push(piece_text, tok)
                self._emit_chat_items(
                    chat_session,
                    emit_items,
                    emit_chunk,
                    token_id=tok,
                    logprob_info=logprob_info,
                )
                if stopped:
                    matched_stop = True
                    finish_reason = "stop"
                    break

                if completion_tokens >= req.max_tokens:
                    finish_reason = "length"
                    break

                if cur_pos >= n_ctx_seq:
                    finish_reason = "length"
                    break

                step_rc = self.ctx.decode_tokens(
                    [tok],
                    cur_pos,
                    seq_id=req.seq_id,
                    output_last_logits=True,
                )
                if step_rc == 2 or cancel_event.is_set():
                    finish_reason = "stop"
                    aborted = True
                    break
                if step_rc == 1:
                    finish_reason = "length"
                    break

                self.kv_manager.commit_tokens(req.seq_id, [tok])
                cur_pos += 1
            else:
                finish_reason = "length"

            if not matched_stop:
                tail_utf8 = utf8_decoder.decode(b"", final=True)
                if tail_utf8:
                    tail_items, tail_stopped = stop_buf.push(tail_utf8, None)
                    self._emit_chat_items(chat_session, tail_items, emit_chunk)
                    if tail_stopped:
                        finish_reason = "stop"
                    else:
                        self._emit_chat_items(chat_session, stop_buf.flush(), emit_chunk)
                else:
                    self._emit_chat_items(chat_session, stop_buf.flush(), emit_chunk)

            final_message: dict[str, Any] | None = None
            if chat_session is not None:
                for delta in chat_session.finish():
                    tc_delta = _format_tool_call_delta(delta)
                    if delta.content_delta or delta.reasoning_content_delta or tc_delta is not None:
                        emit_chunk(
                            GenerationChunk(
                                text=delta.content_delta,
                                reasoning_content=delta.reasoning_content_delta,
                                tool_calls=tc_delta,
                            )
                        )
                parsed = chat_session.current_message()
                tool_calls_out = (
                    [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in parsed.tool_calls
                    ]
                    if parsed.tool_calls
                    else None
                )
                final_message = {
                    "content": parsed.content,
                    "reasoning_content": parsed.reasoning_content or None,
                    "tool_calls": tool_calls_out,
                }
                if tool_calls_out and finish_reason == "stop" and not aborted:
                    finish_reason = "tool_calls"

            generation_ms = (time.perf_counter() - t_gen_start) * 1000.0
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t_req_start) * 1000.0
            if logger.isEnabledFor(logging.INFO):
                gen_tps = (
                    (completion_tokens / (generation_ms / 1000.0))
                    if generation_ms > 0
                    else 0.0
                )
                logger.info(
                    "[tg task=%s] done %d tok finish=%s | %.1f tok/s (%.1fms)",
                    task_tag,
                    completion_tokens,
                    finish_reason,
                    gen_tps,
                    generation_ms,
                    extra={
                        "covas_event": {
                            "type": "tg_done",
                            "task_hash": prefill_res.task_hash,
                            "task_tag": task_tag,
                            "completion_tokens": completion_tokens,
                            "finish_reason": finish_reason,
                            "tps": round(gen_tps, 1),
                            "generation_ms": round(generation_ms, 2),
                            "ttft_ms": round(ttft_ms, 2),
                        }
                    },
                )
            fin_res = _do_finalize()
            total_ms = (time.perf_counter() - t_req_start) * 1000.0
            cache_detail, timings = self._build_telemetry(
                prefill_res,
                fin_res,
                prompt_compile_ms,
                ttft_ms,
                generation_ms,
                completion_tokens,
                total_ms,
            )
            self.metrics.record(
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                decoded_tokens=prefill_res.decoded_tokens,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason,
                aborted=aborted,
                cache_detail=cache_detail,
                timings=timings,
            )

            emit_chunk(
                GenerationChunk(
                    text="",
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    cached_tokens=cached_tokens,
                    completion_tokens=completion_tokens,
                    cache_detail=cache_detail,
                    timings=timings,
                    final_message=final_message,
                )
            )
        finally:
            _do_finalize()

    async def stream_generate(self, req: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[GenerationChunk | BaseException | None] = asyncio.Queue()
        cancel_event = threading.Event()

        def emit_chunk(chunk: GenerationChunk) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, chunk)

        def worker() -> None:
            try:
                self._run_generation_sync(req, emit_chunk, cancel_event)
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async with self._lock:
            fut = loop.run_in_executor(self._executor, worker)
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                cancel_event.set()
                self.ctx.request_abort()
                await asyncio.shield(fut)

    async def generate(self, req: GenerationRequest) -> GenerationResult:
        parts: list[str] = []
        reasoning_parts: list[str] = []
        logprobs: list[TokenLogprobInfo] = []
        finish_reason = "stop"
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        cache_detail: dict[str, Any] | None = None
        timings: dict[str, float] | None = None
        final_message: dict[str, Any] | None = None

        async for chunk in self.stream_generate(req):
            if chunk.text:
                parts.append(chunk.text)
            if chunk.reasoning_content:
                reasoning_parts.append(chunk.reasoning_content)
            if chunk.logprob is not None:
                logprobs.append(chunk.logprob)
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
                prompt_tokens = chunk.prompt_tokens
                cached_tokens = chunk.cached_tokens
                completion_tokens = chunk.completion_tokens
                cache_detail = chunk.cache_detail
                timings = chunk.timings
                final_message = chunk.final_message

        if final_message is not None:
            text = str(final_message.get("content") or "")
            reasoning_content = final_message.get("reasoning_content")
            tool_calls = final_message.get("tool_calls")
        else:
            text = "".join(parts)
            reasoning_content = "".join(reasoning_parts) or None
            tool_calls = None

        return GenerationResult(
            text=text,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            logprobs=logprobs,
            cache_detail=cache_detail,
            timings=timings,
            reasoning_content=reasoning_content,
            tool_calls=tool_calls,
        )

    async def tokenize(
        self,
        text: str,
        add_special: bool = False,
        parse_special: bool = True,
    ) -> list[int]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.model.tokenize(text, add_special, parse_special),
        )

    async def detokenize(
        self,
        tokens: list[int],
        remove_special: bool = False,
        unparse_special: bool = False,
    ) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.model.detokenize(tokens, remove_special, unparse_special),
        )

    async def kv_status(self) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        async with self._lock:
            return await loop.run_in_executor(self._executor, self.kv_manager.stats)

    async def kv_clear(
        self,
        seq_id: int | None = None,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        async with self._lock:
            def _do_clear() -> dict[str, Any]:
                self.kv_manager.clear(seq_id=seq_id, task_hash=task_hash)
                return self.kv_manager.stats()

            out = await loop.run_in_executor(self._executor, _do_clear)
            self.metrics.notify_change()
            return out

    async def kv_prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        async with self._lock:
            def _do_prune() -> dict[str, Any]:
                prune_res = self.kv_manager.prune(
                    target_bytes=target_bytes,
                    max_entries=max_entries,
                    task_hash=task_hash,
                )
                out = self.kv_manager.stats()
                out["prune_result"] = {
                    "evicted_entries": prune_res.evicted_entries,
                    "evicted_bytes": prune_res.evicted_bytes,
                    "evicted_hashes": prune_res.evicted_hashes,
                    "remaining_entries": prune_res.remaining_entries,
                    "remaining_bytes": prune_res.remaining_bytes,
                    "pressure_before": prune_res.pressure_before,
                    "pressure_after": prune_res.pressure_after,
                    "prune_ms": round(prune_res.prune_ms, 3),
                }
                return out

            out = await loop.run_in_executor(self._executor, _do_prune)
            self.metrics.notify_change()
            return out

    def _model_metrics_meta(self) -> dict[str, Any]:
        info = self.model_info
        return {
            "model_id": self.model_id,
            "description": info.description,
            "n_layer": info.n_layer,
            "n_swa": info.n_swa,
            "is_recurrent": info.is_recurrent,
            "is_hybrid": info.is_hybrid,
            "n_ctx": self.ctx.n_ctx,
            "n_ctx_seq": self.ctx.n_ctx_seq,
            "swa_full": self.ctx.swa_full,
        }

    async def get_metrics(
        self,
        *,
        recent: int = 0,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        kv_stats = await self.kv_status()
        return self.metrics.snapshot(
            model_meta=self._model_metrics_meta(),
            kv_stats=kv_stats,
            recent=recent,
            task_hash=task_hash,
        )

    async def reset_metrics(self) -> dict[str, Any]:
        self.metrics.reset()
        return await self.get_metrics()
