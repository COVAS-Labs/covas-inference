from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)


class ChatMessageInput(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = ""
    name: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None

    def normalized_content(self) -> str:
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: list[ChatMessageInput] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    typical_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=0)
    max_completion_tokens: int | None = Field(default=None, ge=0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    repeat_penalty: float = Field(default=1.0, gt=0.0, le=5.0)
    penalty_last_n: int = Field(default=64, ge=0)
    logit_bias: dict[str, float] | None = None
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    grammar: str = ""
    grammar_root: str = "root"
    seq_id: int = Field(default=0, ge=0)
    cache_prompt: bool = True
    chat_template: str = ""
    reasoning_effort: str | None = None
    reasoning_budget_tokens: int | None = Field(default=None, ge=-1)
    enable_thinking: bool | None = None
    reasoning_format: Literal["auto", "none", "deepseek", "deepseek-legacy"] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool = False
    chat_template_kwargs: dict[str, Any] | None = None


class CompletionRequest(BaseModel):
    model: str = "default"
    prompt: str | list[str]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    typical_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=0)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    repeat_penalty: float = Field(default=1.0, gt=0.0, le=5.0)
    penalty_last_n: int = Field(default=64, ge=0)
    logit_bias: dict[str, float] | None = None
    logprobs: int | None = Field(default=None, ge=0, le=20)
    grammar: str = ""
    grammar_root: str = "root"
    seq_id: int = Field(default=0, ge=0)
    cache_prompt: bool = True


class PromptTokensDetails(BaseModel):
    cached_tokens: int = 0


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokensDetails = Field(default_factory=PromptTokensDetails)


class ChatMessageOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["assistant"] = "assistant"
    content: str | None = ""
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.reasoning_content is None:
            data.pop("reasoning_content", None)
        if self.tool_calls is None:
            data.pop("tool_calls", None)
        return data


class ChatLogprobsContent(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None
    top_logprobs: list[dict[str, Any]] = Field(default_factory=list)


class ChatLogprobs(BaseModel):
    content: list[ChatLogprobsContent] | None = None


class SegmentCacheDetail(BaseModel):
    index: int
    name: str
    role: str
    msg_hash: str
    start_pos: int
    end_pos: int
    n_tokens: int
    status: Literal["hit", "miss", "uncacheable"]
    rerope_shift: int = 0
    cached_base_pos: int | None = None
    reuse_count: int = 0
    kv_bytes: int = 0
    restore_ms: float = 0.0
    stored: bool = False
    first_inserted_at: float | None = None
    last_used_at: float | None = None


class CacheUsageDetail(BaseModel):
    mode: str
    enabled: bool
    task_hash: str
    prompt_tokens: int
    cached_tokens: int
    decoded_tokens: int
    hit_ratio: float
    cache_hits: int
    cache_misses: int
    stored_entries: int
    stored_bytes: int
    task_entry_count: int
    task_total_bytes: int
    evicted_entries: int = 0
    evicted_bytes: int = 0
    cache_total_entries: int = 0
    cache_total_bytes: int = 0
    cache_pressure: float = 0.0
    segments: list[SegmentCacheDetail] = Field(default_factory=list)


class RequestTimings(BaseModel):
    prompt_compile_ms: float
    cache_restore_ms: float
    cache_rerope_ms: float
    prefill_decode_ms: float
    prefill_total_ms: float
    ttft_ms: float
    generation_ms: float
    cache_rotate_ms: float
    cache_serialize_ms: float
    cache_store_ms: float
    cache_prune_ms: float = 0.0
    total_ms: float
    prompt_eval_tps: float
    effective_prompt_tps: float
    generation_tps: float


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessageOutput
    finish_reason: str | None = None
    logprobs: ChatLogprobs | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage
    covas_cache: CacheUsageDetail | None = None
    timings: RequestTimings | None = None


class ChatDelta(BaseModel):
    role: str | None = None
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        return {k: v for k, v in data.items() if v is not None}


class ChatChunkChoice(BaseModel):
    index: int = 0
    delta: ChatDelta
    finish_reason: str | None = None
    logprobs: ChatLogprobs | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatChunkChoice]
    usage: Usage | None = None
    covas_cache: CacheUsageDetail | None = None
    timings: RequestTimings | None = None


class CompletionChoice(BaseModel):
    text: str
    index: int = 0
    finish_reason: str | None = None
    logprobs: dict[str, Any] | None = None


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: Usage
    covas_cache: CacheUsageDetail | None = None
    timings: RequestTimings | None = None


class CompletionChunk(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None
    covas_cache: CacheUsageDetail | None = None
    timings: RequestTimings | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "covas-inference"
    meta: dict[str, Any] = Field(default_factory=dict)


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class TokenizeRequest(BaseModel):
    content: str
    add_special: bool = False
    parse_special: bool = True


class TokenizeResponse(BaseModel):
    tokens: list[int]
    count: int


class DetokenizeRequest(BaseModel):
    tokens: list[int]
    remove_special: bool = False
    unparse_special: bool = False


class DetokenizeResponse(BaseModel):
    text: str


class KvClearRequest(BaseModel):
    seq_id: int | None = Field(default=None, ge=0)
    task_hash: str | None = None


class KvPruneRequest(BaseModel):
    target_bytes: int | None = Field(default=None, ge=0)
    max_entries: int | None = Field(default=None, ge=0)
    task_hash: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "no_model"]
    model_loaded: bool
    model_id: str | None = None
    backend: dict[str, Any]
