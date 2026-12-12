from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from covas_inference import _native
from covas_inference.api.schemas import (
    CacheUsageDetail,
    ChatChunkChoice,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatDelta,
    ChatLogprobs,
    ChatLogprobsContent,
    ChatMessageOutput,
    CompletionChoice,
    CompletionChunk,
    CompletionRequest,
    CompletionResponse,
    DetokenizeRequest,
    DetokenizeResponse,
    HealthResponse,
    KvClearRequest,
    KvPruneRequest,
    ModelCard,
    ModelList,
    PromptTokensDetails,
    RequestTimings,
    TokenizeRequest,
    TokenizeResponse,
    Usage,
)
from covas_inference.config import ServerSettings
from covas_inference.engine import (
    GenerationRequest,
    InferenceEngine,
    ReasoningConfig,
    TokenLogprobInfo,
)
from covas_inference.metrics import LogEventBroadcaster

logger = logging.getLogger(__name__)

_LLAMA_LOG_LEVELS = {
    "error": _native.LogLevel.ERROR,
    "warn": _native.LogLevel.WARN,
    "info": _native.LogLevel.INFO,
    "debug": _native.LogLevel.DEBUG,
}


def _openai_error(
    status_code: int,
    message: str,
    err_type: str = "invalid_request_error",
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
    )


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if s]


def _normalize_logit_bias(raw: dict[str, float] | None) -> dict[int, float]:
    if not raw:
        return {}
    out: dict[int, float] = {}
    for k, v in raw.items():
        try:
            out[int(k)] = float(v)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid token id in logit_bias: {k!r}",
            ) from exc
    return out


def _backend_summary() -> dict[str, Any]:
    info = _native.get_backend_info()
    return {
        "llama_version": info.llama_version,
        "supports_gpu_offload": info.supports_gpu_offload,
        "devices": [
            {
                "name": d.name,
                "description": d.description,
                "type": d.type,
                "memory_free": d.memory_free,
                "memory_total": d.memory_total,
            }
            for d in info.devices
        ],
    }


def _build_engine_from_settings(settings: ServerSettings) -> InferenceEngine:
    assert settings.model_path is not None
    model_path = Path(settings.model_path)
    model_id = settings.model_alias or model_path.stem

    model_cfg = _native.ModelConfig(
        model_path=str(model_path),
        n_gpu_layers=settings.n_gpu_layers,
        main_gpu=settings.main_gpu,
        split_mode=settings.split_mode,
        vocab_only=False,
        check_tensors=settings.check_tensors,
    )
    model = _native.Model.load(model_cfg)

    model_info = model.info()
    wants_rerope = settings.kv_cache_mode in ("rerope", "auto")
    can_try_rerope = wants_rerope and not model_info.is_recurrent

    kv_unified = True if can_try_rerope else settings.kv_unified
    n_seq_max = max(settings.n_seq_max, 2) if can_try_rerope else settings.n_seq_max

    ctx_cfg = _native.ContextConfig(
        n_ctx=settings.n_ctx,
        n_batch=settings.n_batch,
        n_ubatch=settings.n_ubatch,
        n_seq_max=n_seq_max,
        n_threads=settings.n_threads,
        n_threads_batch=settings.n_threads_batch,
        flash_attn=settings.flash_attn,
        offload_kqv=settings.offload_kqv,
        kv_unified=kv_unified,
        swa_full=settings.swa_full,
        type_k=settings.type_k,
        type_v=settings.type_v,
    )
    ctx = _native.Context(model, ctx_cfg)

    from covas_inference.kv import (
        CachePruningConfig,
        HybridReRopeKvCacheManager,
        PrefixKvCacheManager,
        ReRopeKvCacheManager,
        probe_kv_memory_profile,
        recommend_kv_cache_bytes,
    )
    from covas_inference.prompt import DefaultPromptPipeline

    pipeline = DefaultPromptPipeline(model, default_chat_template=settings.chat_template)
    supports_rerope = (
        ctx.kv_unified
        and ctx.n_seq_max >= 2
        and ctx.memory_can_shift()
        and not model_info.is_recurrent
        and not model_info.is_hybrid
    )
    supports_hybrid_rerope = (
        ctx.kv_unified
        and ctx.n_seq_max >= 2
        and ctx.memory_can_shift()
        and model_info.is_hybrid
        and not model_info.is_recurrent
    )
    will_use_hybrid = wants_rerope and supports_hybrid_rerope

    resolved_max_bytes = settings.kv_cache_max_bytes
    kv_profile = None
    if resolved_max_bytes is None or will_use_hybrid:
        kv_profile = probe_kv_memory_profile(
            ctx,
            type_k=settings.type_k,
            type_v=settings.type_v,
            probe_decay=will_use_hybrid,
        )
    if resolved_max_bytes is None and kv_profile is not None:
        sizing = recommend_kv_cache_bytes(
            ctx,
            storage=settings.kv_cache_storage,
            target_ctx_multiplier=settings.kv_cache_target_ctx_multiplier,
            checkpoints_per_task=max(2, settings.kv_cache_max_slot_checkpoints),
            profile=kv_profile,
        )
        resolved_max_bytes = sizing.recommended_bytes
        logger.info(
            "Auto-sized KV cache (%s): %.0f MiB (target=%d tok @ %.2f KiB/tok, "
            "recr_ckpt=%.2f MiB, attn=%.0f MiB, recr=%.0f MiB%s%s)",
            sizing.storage,
            sizing.recommended_bytes / (1024 * 1024),
            sizing.target_tokens,
            sizing.profile.attn_bytes_per_token / 1024.0,
            sizing.profile.recr_checkpoint_bytes / (1024 * 1024),
            sizing.attn_budget_bytes / (1024 * 1024),
            sizing.recr_budget_bytes / (1024 * 1024),
            f", replay_window={kv_profile.replay_window} tok"
            if kv_profile.replay_window is not None
            else "",
            f"; {sizing.cap_reason}" if sizing.capped else "",
        )
    pruning_cfg = CachePruningConfig(
        max_bytes=resolved_max_bytes if resolved_max_bytes is not None else 0,
        max_entries=settings.kv_cache_max_entries,
        target_ratio=settings.kv_cache_target_ratio,
        recency_weight=settings.kv_cache_recency_weight,
        frequency_weight=settings.kv_cache_frequency_weight,
        recency_half_life_seconds=settings.kv_cache_recency_half_life_seconds,
        recency_half_life_requests=settings.kv_cache_recency_half_life_requests,
        min_age_seconds=settings.kv_cache_min_age_seconds,
        pin_task_root=settings.kv_cache_pin_task_root,
    )
    if wants_rerope and supports_rerope:
        kv_manager = ReRopeKvCacheManager(
            ctx,
            pruning=pruning_cfg,
            max_tokens_per_chunk=settings.kv_cache_max_tokens_per_chunk,
            storage=settings.kv_cache_storage,
        )
    elif will_use_hybrid:
        kv_manager = HybridReRopeKvCacheManager(
            ctx,
            pruning=pruning_cfg,
            max_tokens_per_chunk=settings.kv_cache_max_tokens_per_chunk,
            storage=settings.kv_cache_storage,
            replay_window=kv_profile.replay_window if kv_profile is not None else None,
            probe_curve=kv_profile.decay_curve if kv_profile is not None else None,
        )
    else:
        if settings.kv_cache_mode == "rerope":
            logger.warning(
                "Model '%s' does not support Re-RoPE shifting "
                "(is_recurrent=%s, is_hybrid=%s, n_swa=%d, swa_full=%s, can_shift=%s); "
                "falling back to PrefixKvCacheManager with checkpoint/snapshot caching.",
                model_id,
                model_info.is_recurrent,
                model_info.is_hybrid,
                model_info.n_swa,
                ctx.swa_full,
                ctx.memory_can_shift(),
            )
        kv_manager = PrefixKvCacheManager(
            ctx,
            pruning=pruning_cfg,
            storage=settings.kv_cache_storage,
            enable_checkpoints=settings.kv_cache_checkpoints,
            max_slot_checkpoints=settings.kv_cache_max_slot_checkpoints,
            enable_prefix_snapshots=settings.kv_cache_prefix_snapshots,
        )
    reasoning_cfg = ReasoningConfig(
        default_reasoning_format=settings.default_reasoning_format,
        default_enable_thinking=settings.default_enable_thinking,
        default_reasoning_effort=settings.default_reasoning_effort,
        budget_by_effort={
            "minimal": settings.reasoning_budget_minimal,
            "low": settings.reasoning_budget_low,
            "medium": settings.reasoning_budget_medium,
            "high": settings.reasoning_budget_high,
        },
    )
    return InferenceEngine(
        model=model,
        ctx=ctx,
        model_id=model_id,
        prompt_pipeline=pipeline,
        kv_manager=kv_manager,
        reasoning_config=reasoning_cfg,
    )


def _format_usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
    )


def _format_telemetry(
    cache_detail: dict[str, Any] | None,
    timings: dict[str, float] | None,
) -> tuple[CacheUsageDetail | None, RequestTimings | None]:
    cache_model = CacheUsageDetail(**cache_detail) if cache_detail is not None else None
    timings_model = RequestTimings(**timings) if timings is not None else None
    return cache_model, timings_model


def _log_completion_telemetry(
    endpoint: str,
    req_id: str,
    model_id: str,
    stream: bool,
    finish_reason: str | None,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    cache_detail: CacheUsageDetail | None,
    timings: RequestTimings | None,
) -> None:
    hit_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0
    hits = cache_detail.cache_hits if cache_detail is not None else 0
    misses = cache_detail.cache_misses if cache_detail is not None else 0
    stored = cache_detail.stored_entries if cache_detail is not None else 0
    evicted = cache_detail.evicted_entries if cache_detail is not None else 0
    pressure = cache_detail.cache_pressure if cache_detail is not None else 0.0
    mode = cache_detail.mode if cache_detail is not None else "none"
    task = cache_detail.task_hash[:12] if (cache_detail and cache_detail.task_hash) else "-"
    ttft = timings.ttft_ms if timings is not None else 0.0
    rerope = timings.cache_rerope_ms if timings is not None else 0.0
    total = timings.total_ms if timings is not None else 0.0
    gen_tps = timings.generation_tps if timings is not None else 0.0
    logger.info(
        "%s id=%s model=%s stream=%s finish=%s task=%s mode=%s "
        "prompt=%d cached=%d (%.1f%% hits=%d misses=%d stored=%d evicted=%d pressure=%.3f) "
        "compl=%d ttft=%.1fms rerope=%.1fms total=%.1fms gen=%.1f tok/s",
        endpoint,
        req_id,
        model_id,
        stream,
        finish_reason,
        task,
        mode,
        prompt_tokens,
        cached_tokens,
        hit_pct,
        hits,
        misses,
        stored,
        evicted,
        pressure,
        completion_tokens,
        ttft,
        rerope,
        total,
        gen_tps,
    )


def _format_chat_logprobs(items: list[TokenLogprobInfo]) -> ChatLogprobs | None:
    if not items:
        return None
    return ChatLogprobs(
        content=[
            ChatLogprobsContent(
                token=item.text,
                logprob=item.logprob,
                bytes=list(item.raw_bytes),
                top_logprobs=item.top_logprobs,
            )
            for item in items
        ]
    )


def create_app(
    settings: ServerSettings | None = None,
    engine: InferenceEngine | None = None,
) -> FastAPI:
    """Create the OpenAI-compatible FastAPI application."""

    cfg = settings or ServerSettings()
    owns_engine = engine is None and cfg.model_path is not None
    log_broadcaster = LogEventBroadcaster(history_size=200)
    log_broadcaster.attach("covas_inference")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _native.init_backend()
        llama_lvl = _LLAMA_LOG_LEVELS.get(cfg.llama_log_level.lower(), _native.LogLevel.WARN)
        _native.set_log_level(llama_lvl)

        if engine is not None:
            app.state.engine = engine
        elif cfg.model_path is not None:
            from covas_inference.native_adapter import NativeEngineAdapter

            logger.info("Loading GGUF model via native C++ engine from %s", cfg.model_path)
            app.state.engine = NativeEngineAdapter.from_settings(cfg)
        else:
            app.state.engine = None

        try:
            yield
        finally:
            log_broadcaster.detach()
            active: InferenceEngine | None = app.state.engine
            if owns_engine and active is not None:
                active.close()

    app = FastAPI(
        title="covas-inference",
        version="0.3.0",
        description="llama.cpp native inference server with pluggable prompt & KV cache management",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.started_at = int(time.time())
    app.state.log_broadcaster = log_broadcaster

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        err_type = "server_error" if exc.status_code >= 500 else "invalid_request_error"
        return _openai_error(exc.status_code, str(exc.detail), err_type=err_type)

    @app.exception_handler(ValueError)
    async def value_err_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return _openai_error(400, str(exc), err_type="invalid_request_error")

    def require_engine(request: Request) -> InferenceEngine:
        eng: InferenceEngine | None = request.app.state.engine
        if eng is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "No model is currently loaded "
                    "(start server with --model or COVAS_MODEL_PATH)"
                ),
            )
        return eng

    _static_index = Path(__file__).resolve().parent.parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    async def kv_visualizer_ui() -> FileResponse:
        if not _static_index.is_file():
            raise HTTPException(status_code=404, detail="Visualizer UI not found")
        return FileResponse(_static_index, media_type="text/html; charset=utf-8")

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        eng: InferenceEngine | None = request.app.state.engine
        return HealthResponse(
            status="ok" if eng is not None else "no_model",
            model_loaded=eng is not None,
            model_id=eng.model_id if eng is not None else None,
            backend=_backend_summary(),
        )

    @app.get("/v1/models", response_model=ModelList)
    async def list_models(request: Request) -> ModelList:
        eng: InferenceEngine | None = request.app.state.engine
        if eng is None:
            return ModelList(data=[])
        info = eng.model_info
        caps = eng.model.chat_template_caps(cfg.chat_template)
        card = ModelCard(
            id=eng.model_id,
            created=request.app.state.started_at,
            meta={
                "description": info.description,
                "n_vocab": info.n_vocab,
                "n_ctx_train": info.n_ctx_train,
                "n_ctx": eng.ctx.n_ctx,
                "n_ctx_seq": eng.ctx.n_ctx_seq,
                "n_seq_max": eng.ctx.n_seq_max,
                "n_layer": info.n_layer,
                "n_params": info.n_params,
                "chat_template_caps": {
                    "supports_tools": caps.supports_tools,
                    "supports_tool_calls": caps.supports_tool_calls,
                    "supports_system_role": caps.supports_system_role,
                    "supports_parallel_tool_calls": caps.supports_parallel_tool_calls,
                    "supports_preserve_reasoning": caps.supports_preserve_reasoning,
                    "supports_reasoning_effort": caps.supports_reasoning_effort,
                    "supports_string_content": caps.supports_string_content,
                    "supports_typed_content": caps.supports_typed_content,
                    "supports_object_arguments": caps.supports_object_arguments,
                    "supports_thinking": caps.supports_thinking,
                    "supports_enable_thinking": caps.supports_enable_thinking,
                    "reasoning_effort_levels": caps.reasoning_effort_levels,
                    "reasoning_effort_rejected": caps.reasoning_effort_rejected,
                },
            },
        )
        return ModelList(data=[card])

    @app.get("/v1/models/profile")
    async def model_profile(request: Request) -> dict[str, Any]:
        eng = require_engine(request)
        if hasattr(eng, "get_profile"):
            return await eng.get_profile()
        from covas_inference.kv import probe_kv_memory_profile

        prof = probe_kv_memory_profile(eng.ctx, type_k=cfg.type_k, type_v=cfg.type_v)
        return prof.to_dict()

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
    ) -> ChatCompletionResponse | StreamingResponse:
        eng = require_engine(request)
        max_tokens = (
            body.max_completion_tokens
            if body.max_completion_tokens is not None
            else (
                body.max_tokens if body.max_tokens is not None else cfg.default_max_tokens
            )
        )
        raw_messages: list[dict[str, Any]] = []
        for m in body.messages:
            msg_dict: dict[str, Any] = {
                "role": m.role,
                "content": m.normalized_content(),
            }
            if m.name is not None:
                msg_dict["name"] = m.name
            if m.reasoning_content is not None:
                msg_dict["reasoning_content"] = m.reasoning_content
            if m.tool_calls is not None:
                msg_dict["tool_calls"] = m.tool_calls
            if m.tool_call_id is not None:
                msg_dict["tool_call_id"] = m.tool_call_id
            raw_messages.append(msg_dict)

        gen_req = GenerationRequest(
            messages=raw_messages,
            max_tokens=max_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            min_p=body.min_p,
            typical_p=body.typical_p,
            repeat_penalty=body.repeat_penalty,
            frequency_penalty=body.frequency_penalty,
            presence_penalty=body.presence_penalty,
            penalty_last_n=body.penalty_last_n,
            seed=body.seed,
            stop=_normalize_stop(body.stop),
            logit_bias=_normalize_logit_bias(body.logit_bias),
            grammar=body.grammar,
            grammar_root=body.grammar_root,
            logprobs=body.logprobs,
            top_logprobs=body.top_logprobs or 0,
            seq_id=body.seq_id,
            cache_prompt=body.cache_prompt,
            custom_template=body.chat_template,
            reasoning_effort=body.reasoning_effort,
            reasoning_budget_tokens=body.reasoning_budget_tokens,
            enable_thinking=body.enable_thinking,
            reasoning_format=body.reasoning_format,
            tools=body.tools,
            tool_choice=body.tool_choice,
            parallel_tool_calls=body.parallel_tool_calls,
            chat_template_kwargs=body.chat_template_kwargs,
        )
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not body.stream:
            result = await eng.generate(gen_req)
            cache_model, timings_model = _format_telemetry(result.cache_detail, result.timings)
            _log_completion_telemetry(
                "/v1/chat/completions",
                req_id,
                eng.model_id,
                False,
                result.finish_reason,
                result.prompt_tokens,
                result.cached_tokens,
                result.completion_tokens,
                cache_model,
                timings_model,
            )
            msg_content: str | None = (
                None if (result.tool_calls and not result.text) else result.text
            )
            return ChatCompletionResponse(
                id=req_id,
                created=created,
                model=eng.model_id,
                choices=[
                    ChatCompletionChoice(
                        index=0,
                        message=ChatMessageOutput(
                            content=msg_content,
                            reasoning_content=result.reasoning_content,
                            tool_calls=result.tool_calls,
                        ),
                        finish_reason=result.finish_reason,
                        logprobs=_format_chat_logprobs(result.logprobs) if body.logprobs else None,
                    )
                ],
                usage=_format_usage(
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.cached_tokens,
                ),
                covas_cache=cache_model,
                timings=timings_model,
            )

        include_usage = bool(body.stream_options and body.stream_options.include_usage)

        async def sse_events() -> AsyncIterator[str]:
            first_chunk = ChatCompletionChunk(
                id=req_id,
                created=created,
                model=eng.model_id,
                choices=[
                    ChatChunkChoice(
                        index=0,
                        delta=ChatDelta(role="assistant", content=""),
                        finish_reason=None,
                    )
                ],
            )
            yield f"data: {first_chunk.model_dump_json()}\n\n"

            final_usage: Usage | None = None
            final_cache: CacheUsageDetail | None = None
            final_timings: RequestTimings | None = None
            async for chunk in eng.stream_generate(gen_req):
                if (
                    chunk.text
                    or chunk.reasoning_content
                    or chunk.tool_calls is not None
                    or chunk.logprob is not None
                ):
                    lp = (
                        _format_chat_logprobs([chunk.logprob])
                        if (body.logprobs and chunk.logprob is not None)
                        else None
                    )
                    delta_chunk = ChatCompletionChunk(
                        id=req_id,
                        created=created,
                        model=eng.model_id,
                        choices=[
                            ChatChunkChoice(
                                index=0,
                                delta=ChatDelta(
                                    content=chunk.text if chunk.text else None,
                                    reasoning_content=(
                                        chunk.reasoning_content
                                        if chunk.reasoning_content
                                        else None
                                    ),
                                    tool_calls=chunk.tool_calls,
                                ),
                                finish_reason=None,
                                logprobs=lp,
                            )
                        ],
                    )
                    yield f"data: {delta_chunk.model_dump_json()}\n\n"

                if chunk.finish_reason is not None:
                    final_usage = _format_usage(
                        chunk.prompt_tokens,
                        chunk.completion_tokens,
                        chunk.cached_tokens,
                    )
                    final_cache, final_timings = _format_telemetry(
                        chunk.cache_detail,
                        chunk.timings,
                    )
                    _log_completion_telemetry(
                        "/v1/chat/completions",
                        req_id,
                        eng.model_id,
                        True,
                        chunk.finish_reason,
                        chunk.prompt_tokens,
                        chunk.cached_tokens,
                        chunk.completion_tokens,
                        final_cache,
                        final_timings,
                    )
                    end_chunk = ChatCompletionChunk(
                        id=req_id,
                        created=created,
                        model=eng.model_id,
                        choices=[
                            ChatChunkChoice(
                                index=0,
                                delta=ChatDelta(),
                                finish_reason=chunk.finish_reason,
                            )
                        ],
                        covas_cache=None if include_usage else final_cache,
                        timings=None if include_usage else final_timings,
                    )
                    yield f"data: {end_chunk.model_dump_json()}\n\n"

            if include_usage and final_usage is not None:
                usage_chunk = ChatCompletionChunk(
                    id=req_id,
                    created=created,
                    model=eng.model_id,
                    choices=[],
                    usage=final_usage,
                    covas_cache=final_cache,
                    timings=final_timings,
                )
                yield f"data: {usage_chunk.model_dump_json()}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/completions", response_model=None)
    async def completions(
        body: CompletionRequest,
        request: Request,
    ) -> CompletionResponse | StreamingResponse:
        eng = require_engine(request)
        if isinstance(body.prompt, list):
            if len(body.prompt) != 1:
                raise HTTPException(
                    status_code=400,
                    detail="Only single-prompt completions are currently supported",
                )
            prompt_str = body.prompt[0]
        else:
            prompt_str = body.prompt

        max_tokens = body.max_tokens if body.max_tokens is not None else cfg.default_max_tokens
        gen_req = GenerationRequest(
            prompt=prompt_str,
            max_tokens=max_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            min_p=body.min_p,
            typical_p=body.typical_p,
            repeat_penalty=body.repeat_penalty,
            frequency_penalty=body.frequency_penalty,
            presence_penalty=body.presence_penalty,
            penalty_last_n=body.penalty_last_n,
            seed=body.seed,
            stop=_normalize_stop(body.stop),
            logit_bias=_normalize_logit_bias(body.logit_bias),
            grammar=body.grammar,
            grammar_root=body.grammar_root,
            logprobs=bool(body.logprobs),
            top_logprobs=body.logprobs or 0,
            seq_id=body.seq_id,
            cache_prompt=body.cache_prompt,
        )
        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not body.stream:
            result = await eng.generate(gen_req)
            cache_model, timings_model = _format_telemetry(result.cache_detail, result.timings)
            _log_completion_telemetry(
                "/v1/completions",
                req_id,
                eng.model_id,
                False,
                result.finish_reason,
                result.prompt_tokens,
                result.cached_tokens,
                result.completion_tokens,
                cache_model,
                timings_model,
            )
            lp_payload = None
            if body.logprobs is not None:
                lp_payload = {
                    "tokens": [x.text for x in result.logprobs],
                    "token_logprobs": [x.logprob for x in result.logprobs],
                    "top_logprobs": [
                        {e["token"]: e["logprob"] for e in x.top_logprobs}
                        for x in result.logprobs
                    ],
                }
            return CompletionResponse(
                id=req_id,
                created=created,
                model=eng.model_id,
                choices=[
                    CompletionChoice(
                        text=result.text,
                        index=0,
                        finish_reason=result.finish_reason,
                        logprobs=lp_payload,
                    )
                ],
                usage=_format_usage(
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.cached_tokens,
                ),
                covas_cache=cache_model,
                timings=timings_model,
            )

        include_usage = bool(body.stream_options and body.stream_options.include_usage)

        async def sse_events() -> AsyncIterator[str]:
            final_usage: Usage | None = None
            final_cache: CacheUsageDetail | None = None
            final_timings: RequestTimings | None = None
            async for chunk in eng.stream_generate(gen_req):
                if chunk.text:
                    delta_chunk = CompletionChunk(
                        id=req_id,
                        created=created,
                        model=eng.model_id,
                        choices=[CompletionChoice(text=chunk.text, index=0, finish_reason=None)],
                    )
                    yield f"data: {delta_chunk.model_dump_json()}\n\n"

                if chunk.finish_reason is not None:
                    final_usage = _format_usage(
                        chunk.prompt_tokens,
                        chunk.completion_tokens,
                        chunk.cached_tokens,
                    )
                    final_cache, final_timings = _format_telemetry(
                        chunk.cache_detail,
                        chunk.timings,
                    )
                    _log_completion_telemetry(
                        "/v1/completions",
                        req_id,
                        eng.model_id,
                        True,
                        chunk.finish_reason,
                        chunk.prompt_tokens,
                        chunk.cached_tokens,
                        chunk.completion_tokens,
                        final_cache,
                        final_timings,
                    )
                    end_chunk = CompletionChunk(
                        id=req_id,
                        created=created,
                        model=eng.model_id,
                        choices=[
                            CompletionChoice(
                                text="",
                                index=0,
                                finish_reason=chunk.finish_reason,
                            )
                        ],
                        covas_cache=None if include_usage else final_cache,
                        timings=None if include_usage else final_timings,
                    )
                    yield f"data: {end_chunk.model_dump_json()}\n\n"

            if include_usage and final_usage is not None:
                usage_chunk = CompletionChunk(
                    id=req_id,
                    created=created,
                    model=eng.model_id,
                    choices=[],
                    usage=final_usage,
                    covas_cache=final_cache,
                    timings=final_timings,
                )
                yield f"data: {usage_chunk.model_dump_json()}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(
            sse_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/tokenize", response_model=TokenizeResponse)
    async def tokenize(body: TokenizeRequest, request: Request) -> TokenizeResponse:
        eng = require_engine(request)
        tokens = await eng.tokenize(
            body.content,
            add_special=body.add_special,
            parse_special=body.parse_special,
        )
        return TokenizeResponse(tokens=tokens, count=len(tokens))

    @app.post("/v1/detokenize", response_model=DetokenizeResponse)
    async def detokenize(body: DetokenizeRequest, request: Request) -> DetokenizeResponse:
        eng = require_engine(request)
        text = await eng.detokenize(
            body.tokens,
            remove_special=body.remove_special,
            unparse_special=body.unparse_special,
        )
        return DetokenizeResponse(text=text)

    @app.get("/v1/kv/status")
    async def kv_status(request: Request) -> dict[str, Any]:
        eng = require_engine(request)
        return await eng.kv_status()

    @app.post("/v1/kv/clear")
    async def kv_clear(
        request: Request,
        body: KvClearRequest | None = None,
    ) -> dict[str, Any]:
        eng = require_engine(request)
        seq_id = body.seq_id if body is not None else None
        task_hash = body.task_hash if body is not None else None
        return await eng.kv_clear(seq_id=seq_id, task_hash=task_hash)

    @app.post("/v1/kv/prune")
    async def kv_prune(
        request: Request,
        body: KvPruneRequest | None = None,
    ) -> dict[str, Any]:
        eng = require_engine(request)
        target_bytes = body.target_bytes if body is not None else None
        max_entries = body.max_entries if body is not None else None
        task_hash = body.task_hash if body is not None else None
        return await eng.kv_prune(
            target_bytes=target_bytes,
            max_entries=max_entries,
            task_hash=task_hash,
        )

    @app.get("/v1/metrics")
    async def get_metrics(
        request: Request,
        recent: int = 0,
        task_hash: str | None = None,
    ) -> dict[str, Any]:
        eng = require_engine(request)
        if recent < 0:
            raise HTTPException(status_code=400, detail="recent must be >= 0")
        return await eng.get_metrics(recent=min(recent, 100), task_hash=task_hash)

    @app.post("/v1/metrics/reset")
    async def reset_metrics(request: Request) -> dict[str, Any]:
        eng = require_engine(request)
        return await eng.reset_metrics()

    @app.get("/v1/metrics/stream")
    async def stream_metrics(
        request: Request,
        recent: int = 0,
        task_hash: str | None = None,
    ) -> StreamingResponse:
        eng = require_engine(request)
        if recent < 0:
            raise HTTPException(status_code=400, detail="recent must be >= 0")
        clamped_recent = min(recent, 100)
        loop = asyncio.get_running_loop()
        q = eng.metrics.subscribe(loop)

        async def sse_metrics() -> AsyncIterator[str]:
            try:
                initial = await eng.get_metrics(recent=clamped_recent, task_hash=task_hash)
                yield (
                    f"id: {initial['version']}\n"
                    f"event: metrics\n"
                    f"data: {json.dumps(initial)}\n\n"
                )
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        await asyncio.wait_for(q.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    # Drain any coalesced notifications queued while awaiting.
                    while not q.empty():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    snap = await eng.get_metrics(recent=clamped_recent, task_hash=task_hash)
                    yield (
                        f"id: {snap['version']}\n"
                        f"event: metrics\n"
                        f"data: {json.dumps(snap)}\n\n"
                    )
            finally:
                eng.metrics.unsubscribe(loop, q)

        return StreamingResponse(
            sse_metrics(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/logs/stream")
    async def stream_logs(
        request: Request,
        tail: int = 0,
        level: str = "INFO",
        task_hash: str | None = None,
    ) -> StreamingResponse:
        if tail < 0:
            raise HTTPException(status_code=400, detail="tail must be >= 0")
        min_level = getattr(logging, level.upper(), None)
        if not isinstance(min_level, int):
            raise HTTPException(status_code=400, detail=f"Invalid log level: {level!r}")

        task_filter = f"task={task_hash[:12]}" if task_hash else None
        broadcaster: LogEventBroadcaster = request.app.state.log_broadcaster
        loop = asyncio.get_running_loop()
        backlog, q = broadcaster.subscribe(loop, tail=min(tail, 200))

        def _format_log_frame(ev: dict[str, Any]) -> str | None:
            if ev["levelno"] < min_level:
                return None
            if task_filter is not None and task_filter not in ev["message"]:
                return None
            payload: dict[str, Any] = {
                "seq": ev["seq"],
                "timestamp": ev["timestamp"],
                "level": ev["level"],
                "logger": ev["logger"],
                "message": ev["message"],
            }
            if "event" in ev:
                payload["event"] = ev["event"]
            return f"id: {ev['seq']}\nevent: log\ndata: {json.dumps(payload)}\n\n"

        async def sse_logs() -> AsyncIterator[str]:
            try:
                for ev in backlog:
                    frame = _format_log_frame(ev)
                    if frame is not None:
                        yield frame
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    frame = _format_log_frame(ev)
                    if frame is not None:
                        yield frame
            finally:
                broadcaster.unsubscribe(loop, q)

        return StreamingResponse(
            sse_logs(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
