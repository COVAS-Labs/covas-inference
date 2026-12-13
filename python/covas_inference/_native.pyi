from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import Any

STATE_SEQ_FLAG_NONE: int
STATE_SEQ_FLAG_PARTIAL_ONLY: int
STATE_SEQ_FLAG_ATTN_ONLY: int
STATE_SEQ_FLAG_ON_DEVICE: int

class LogLevel(IntEnum):
    ERROR = 0
    WARN = 1
    INFO = 2
    DEBUG = 3

class DeviceInfo:
    name: str
    description: str
    type: str
    memory_free: int
    memory_total: int
    def __init__(self) -> None: ...

class BackendInfo:
    llama_version: str
    system_info: str
    supports_gpu_offload: bool
    supports_mmap: bool
    supports_mlock: bool
    max_devices: int
    max_parallel_sequences: int
    devices: list[DeviceInfo]
    def __init__(self) -> None: ...

class ModelConfig:
    model_path: str
    n_gpu_layers: int
    main_gpu: int
    split_mode: int
    vocab_only: bool
    check_tensors: bool
    def __init__(
        self,
        model_path: str = "",
        n_gpu_layers: int = -1,
        main_gpu: int = 0,
        split_mode: int = 1,
        vocab_only: bool = False,
        check_tensors: bool = False,
    ) -> None: ...

class ModelInfo:
    description: str
    chat_template: str
    n_vocab: int
    n_ctx_train: int
    n_embd: int
    n_layer: int
    n_head: int
    n_head_kv: int
    n_params: int
    size_bytes: int
    bos_token: int
    eos_token: int
    eot_token: int
    add_bos: bool
    add_eos: bool
    has_encoder: bool
    has_decoder: bool
    is_recurrent: bool
    is_hybrid: bool
    n_swa: int
    def __init__(self) -> None: ...

class ContextConfig:
    n_ctx: int
    n_batch: int
    n_ubatch: int
    n_seq_max: int
    n_threads: int
    n_threads_batch: int
    flash_attn: int
    offload_kqv: bool
    kv_unified: bool
    swa_full: bool
    type_k: str
    type_v: str
    embeddings: bool
    no_perf: bool
    def __init__(
        self,
        n_ctx: int = 4096,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_seq_max: int = 4,
        n_threads: int = 0,
        n_threads_batch: int = 0,
        flash_attn: int = -1,
        offload_kqv: bool = True,
        kv_unified: bool = False,
        swa_full: bool = True,
        type_k: str = "f16",
        type_v: str = "f16",
        embeddings: bool = False,
        no_perf: bool = False,
    ) -> None: ...

class BatchEntry:
    token: int
    pos: int
    seq_ids: list[int]
    output_logits: bool
    def __init__(
        self,
        token: int = -1,
        pos: int = 0,
        seq_ids: list[int] = ...,
        output_logits: bool = False,
    ) -> None: ...

class SamplerConfig:
    seed: int
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    typical_p: float
    penalty_last_n: int
    repeat_penalty: float
    frequency_penalty: float
    presence_penalty: float
    logit_bias: list[tuple[int, float]]
    grammar: str
    grammar_root: str
    reasoning_budget_tokens: int
    reasoning_budget_start_tag: str
    reasoning_budget_end_tags: list[str]
    reasoning_budget_message: str
    def __init__(
        self,
        seed: int = 0xFFFFFFFF,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        penalty_last_n: int = 64,
        repeat_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        logit_bias: list[tuple[int, float]] = ...,
        grammar: str = "",
        grammar_root: str = "root",
        reasoning_budget_tokens: int = -1,
        reasoning_budget_start_tag: str = "",
        reasoning_budget_end_tags: list[str] = ...,
        reasoning_budget_message: str = ...,
    ) -> None: ...

class ChatToolCall:
    id: str
    name: str
    arguments: str
    def __init__(self, id: str = "", name: str = "", arguments: str = "") -> None: ...

class ChatMessage:
    role: str
    content: str
    reasoning_content: str
    tool_calls: list[ChatToolCall]
    tool_call_id: str
    tool_name: str
    def __init__(
        self,
        role: str = "",
        content: str = "",
        reasoning_content: str = "",
        tool_calls: list[ChatToolCall] = ...,
        tool_call_id: str = "",
        tool_name: str = "",
    ) -> None: ...

class ChatTool:
    name: str
    description: str
    parameters_json: str
    def __init__(
        self,
        name: str = "",
        description: str = "",
        parameters_json: str = "{}",
    ) -> None: ...

class ChatTemplateCaps:
    @property
    def supports_tools(self) -> bool: ...
    @property
    def supports_tool_calls(self) -> bool: ...
    @property
    def supports_system_role(self) -> bool: ...
    @property
    def supports_parallel_tool_calls(self) -> bool: ...
    @property
    def supports_preserve_reasoning(self) -> bool: ...
    @property
    def supports_reasoning_effort(self) -> bool: ...
    @property
    def supports_string_content(self) -> bool: ...
    @property
    def supports_typed_content(self) -> bool: ...
    @property
    def supports_object_arguments(self) -> bool: ...
    @property
    def supports_thinking(self) -> bool: ...
    @property
    def supports_enable_thinking(self) -> bool: ...
    @property
    def reasoning_effort_levels(self) -> list[str]: ...
    @property
    def reasoning_effort_rejected(self) -> list[str]: ...
    def __init__(self) -> None: ...

class ChatMessageSpan:
    @property
    def role(self) -> str: ...
    @property
    def pos(self) -> int: ...
    @property
    def len(self) -> int: ...
    def __init__(self) -> None: ...

class ChatSessionConfig:
    messages: list[ChatMessage]
    tools: list[ChatTool]
    tool_choice: str
    allowed_tools: list[str]
    parallel_tool_calls: bool
    add_generation_prompt: bool
    enable_thinking: bool
    reasoning_format: str
    custom_template: str
    chat_template_kwargs: dict[str, str]
    grammar: str
    json_schema: str
    use_jinja: bool
    def __init__(
        self,
        messages: list[ChatMessage] = ...,
        tools: list[ChatTool] = ...,
        tool_choice: str = "auto",
        allowed_tools: list[str] = ...,
        parallel_tool_calls: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_format: str = "auto",
        custom_template: str = "",
        chat_template_kwargs: dict[str, str] = ...,
        grammar: str = "",
        json_schema: str = "",
        use_jinja: bool = True,
    ) -> None: ...

class ParsedChatMessage:
    @property
    def role(self) -> str: ...
    @property
    def content(self) -> str: ...
    @property
    def reasoning_content(self) -> str: ...
    @property
    def tool_calls(self) -> list[ChatToolCall]: ...
    def __init__(self) -> None: ...

class ParsedChatDelta:
    @property
    def reasoning_content_delta(self) -> str: ...
    @property
    def content_delta(self) -> str: ...
    @property
    def tool_call_index(self) -> int: ...
    @property
    def tool_call_delta(self) -> ChatToolCall: ...
    def __init__(self) -> None: ...

class TokenLogprob:
    @property
    def token(self) -> int: ...
    @property
    def piece_bytes(self) -> bytes: ...
    @property
    def logprob(self) -> float: ...
    def __init__(self) -> None: ...

class KvSeqBounds:
    @property
    def seq_id(self) -> int: ...
    @property
    def pos_min(self) -> int: ...
    @property
    def pos_max(self) -> int: ...
    @property
    def empty(self) -> bool: ...
    def __init__(self) -> None: ...

class PerfStats:
    @property
    def t_start_ms(self) -> float: ...
    @property
    def t_load_ms(self) -> float: ...
    @property
    def t_p_eval_ms(self) -> float: ...
    @property
    def t_eval_ms(self) -> float: ...
    @property
    def n_p_eval(self) -> int: ...
    @property
    def n_eval(self) -> int: ...
    @property
    def n_reused(self) -> int: ...
    def __init__(self) -> None: ...

def init_backend() -> None: ...
def set_log_level(level: LogLevel) -> None: ...
def get_backend_info() -> BackendInfo: ...

class Model:
    @staticmethod
    def load(config: ModelConfig) -> Model: ...
    def info(self) -> ModelInfo: ...
    def tokenize(
        self,
        text: str,
        add_special: bool = False,
        parse_special: bool = True,
    ) -> list[int]: ...
    def detokenize(
        self,
        tokens: list[int],
        remove_special: bool = False,
        unparse_special: bool = False,
    ) -> str: ...
    def token_to_piece_bytes(
        self,
        token: int,
        lstrip: int = 0,
        special: bool = False,
    ) -> bytes: ...
    def is_eog(self, token: int) -> bool: ...
    def is_control(self, token: int) -> bool: ...
    def apply_chat_template(
        self,
        messages: list[ChatMessage],
        add_generation_prompt: bool = True,
        custom_template: str = "",
    ) -> str: ...
    def chat_template_caps(self, custom_template: str = "") -> ChatTemplateCaps: ...
    def meta_value(self, key: str) -> str: ...

class Context:
    def __init__(self, model: Model, config: ContextConfig = ...) -> None: ...
    def decode_tokens(
        self,
        tokens: list[int],
        start_pos: int,
        seq_id: int = 0,
        output_last_logits: bool = True,
    ) -> int: ...
    def decode_batch(self, entries: list[BatchEntry]) -> int: ...
    def encode_batch(self, entries: list[BatchEntry]) -> int: ...
    def get_logits(self, output_index: int = -1) -> list[float]: ...
    def get_top_logprobs(
        self,
        output_index: int = -1,
        top_k: int = 5,
    ) -> list[TokenLogprob]: ...
    def kv_clear(self, clear_data: bool = False) -> None: ...
    def kv_seq_rm(self, seq_id: int, p0: int = -1, p1: int = -1) -> bool: ...
    def kv_seq_cp(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        p0: int = -1,
        p1: int = -1,
    ) -> None: ...
    def kv_seq_keep(self, seq_id: int) -> None: ...
    def kv_seq_add(self, seq_id: int, p0: int, p1: int, delta: int) -> None: ...
    def kv_seq_div(self, seq_id: int, p0: int, p1: int, divisor: int) -> None: ...
    def kv_seq_pos_min(self, seq_id: int) -> int: ...
    def kv_seq_pos_max(self, seq_id: int) -> int: ...
    def kv_seq_bounds(self, seq_id: int) -> KvSeqBounds: ...
    def memory_can_shift(self) -> bool: ...
    def kv_update(self, optimize: bool = False) -> bool: ...
    @property
    def kv_unified(self) -> bool: ...
    @property
    def swa_full(self) -> bool: ...
    def state_seq_get_size(self, seq_id: int, flags: int = ...) -> int: ...
    def state_seq_get_bytes(self, seq_id: int, flags: int = ...) -> bytes: ...
    def state_seq_set_bytes(
        self,
        dest_seq_id: int,
        data: bytes,
        flags: int = ...,
    ) -> int: ...
    def state_seq_save_blob(
        self,
        seq_id: int,
        flags: int = ...,
        storage: str = "ram",
    ) -> StateBlob: ...
    def state_seq_load_blob(
        self,
        dest_seq_id: int,
        blob: StateBlob,
        flags: int = ...,
    ) -> int: ...
    def state_seq_save_file(
        self,
        filepath: str,
        seq_id: int,
        tokens: list[int],
    ) -> int: ...
    def state_seq_load_file(self, filepath: str, dest_seq_id: int) -> list[int]: ...
    def request_abort(self) -> None: ...
    def clear_abort(self) -> None: ...
    def is_aborted(self) -> bool: ...
    @property
    def n_ctx(self) -> int: ...
    @property
    def n_ctx_seq(self) -> int: ...
    @property
    def n_batch(self) -> int: ...
    @property
    def n_ubatch(self) -> int: ...
    @property
    def n_seq_max(self) -> int: ...
    @property
    def model(self) -> Model: ...
    def perf(self) -> PerfStats: ...
    def reset_perf(self) -> None: ...

class StateBlob:
    @property
    def storage(self) -> str: ...
    @property
    def is_on_device(self) -> bool: ...
    @property
    def size_bytes(self) -> int: ...
    @property
    def vram_bytes(self) -> int: ...
    @property
    def ram_bytes(self) -> int: ...
    @property
    def flags(self) -> int: ...
    @property
    def empty(self) -> bool: ...
    def to_ram(self) -> bool: ...
    def to_vram(
        self,
        ctx: Context | None = None,
        staging_seq_id: int = -1,
    ) -> bool: ...
    def release(self) -> None: ...

class ChatSession:
    def __init__(self, model: Model, config: ChatSessionConfig = ...) -> None: ...
    def prompt_text(self) -> str: ...
    def generation_prompt(self) -> str: ...
    def format_name(self) -> str: ...
    def supports_thinking(self) -> bool: ...
    def thinking_start_tag(self) -> str: ...
    def thinking_end_tags(self) -> list[str]: ...
    def additional_stops(self) -> list[str]: ...
    def grammar(self) -> str: ...
    def grammar_lazy(self) -> bool: ...
    def is_preserved_token(self, token: int) -> bool: ...
    def preserved_tokens(self) -> list[int]: ...
    def split_message_spans(self, tokens: list[int]) -> list[ChatMessageSpan]: ...
    def feed_token(self, piece: str, token_id: int) -> list[ParsedChatDelta]: ...
    def feed_text(self, text: str) -> list[ParsedChatDelta]: ...
    def finish(self, tail: str = "") -> list[ParsedChatDelta]: ...
    def current_message(self) -> ParsedChatMessage: ...

class Sampler:
    def __init__(
        self,
        model: Model,
        config: SamplerConfig = ...,
        chat_session: ChatSession | None = None,
    ) -> None: ...
    def sample(self, ctx: Context, output_index: int = -1) -> int: ...
    def accept(self, token: int) -> None: ...
    def reset(self) -> None: ...
    def clone(self) -> Sampler: ...

class CancelToken:
    def __init__(self) -> None: ...
    def trigger(self) -> None: ...
    def reset(self) -> None: ...
    @property
    def is_cancelled(self) -> bool: ...

def task_message_hash(role: str, content: str) -> str: ...

class PromptSegment:
    def __init__(
        self,
        name: str,
        role: str,
        text: str,
        tokens: Sequence[int],
        content_hash: str = "",
        cacheable: bool = True,
        pinned: bool = False,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def role(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def tokens(self) -> list[int]: ...
    @property
    def content_hash(self) -> str: ...
    @property
    def cacheable(self) -> bool: ...
    @property
    def pinned(self) -> bool: ...

class CompiledPrompt:
    def __init__(
        self,
        formatted_text: str,
        tokens: Sequence[int],
        task_hash: str = "",
        segments: Sequence[PromptSegment] = ...,
    ) -> None: ...
    @property
    def formatted_text(self) -> str: ...
    @property
    def tokens(self) -> list[int]: ...
    @property
    def task_hash(self) -> str: ...
    @property
    def segments(self) -> list[PromptSegment]: ...
    @property
    def chat_session(self) -> ChatSession | None: ...
    @property
    def mode(self) -> str: ...
    @property
    def template_name(self) -> str: ...
    @property
    def format_name(self) -> str: ...
    @property
    def supports_thinking(self) -> bool: ...

class PromptPipeline:
    def __init__(self, model: Model, default_chat_template: str = "") -> None: ...
    def compile_chat(self, config: ChatSessionConfig) -> CompiledPrompt: ...
    def compile_text(self, prompt: str, add_special: bool = True) -> CompiledPrompt: ...

def chat_config_from_json(arg: str, /) -> ChatSessionConfig: ...

class CachePruningConfig:
    def __init__(
        self,
        max_bytes: int = 0,
        max_entries: int = 0,
        target_ratio: float = 0.95,
        recency_weight: float = 1.0,
        frequency_weight: float = 0.5,
        recency_half_life_seconds: float = 300.0,
        recency_half_life_requests: int = 32,
        min_age_seconds: float = 0.0,
        pin_task_root: bool = False,
    ) -> None: ...
    @property
    def max_bytes(self) -> int: ...
    @property
    def max_entries(self) -> int: ...
    @property
    def target_ratio(self) -> float: ...
    @property
    def recency_weight(self) -> float: ...
    @property
    def frequency_weight(self) -> float: ...
    @property
    def recency_half_life_seconds(self) -> float: ...
    @property
    def recency_half_life_requests(self) -> int: ...

class SegmentCacheEvent:
    @property
    def index(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def role(self) -> str: ...
    @property
    def msg_hash(self) -> str: ...
    @property
    def start_pos(self) -> int: ...
    @property
    def end_pos(self) -> int: ...
    @property
    def n_tokens(self) -> int: ...
    @property
    def status(self) -> str: ...
    @property
    def rerope_shift(self) -> int: ...
    @property
    def cached_base_pos(self) -> int | None: ...
    @property
    def reuse_count(self) -> int: ...
    @property
    def kv_bytes(self) -> int: ...
    @property
    def restore_ms(self) -> float: ...
    @property
    def first_inserted_at(self) -> float: ...
    @property
    def last_used_at(self) -> float: ...

class PrefillResult:
    @property
    def seq_id(self) -> int: ...
    @property
    def prompt_tokens(self) -> int: ...
    @property
    def cached_tokens(self) -> int: ...
    @property
    def decoded_tokens(self) -> int: ...
    @property
    def task_hash(self) -> str: ...
    @property
    def mode(self) -> str: ...
    @property
    def cache_enabled(self) -> bool: ...
    @property
    def cache_hits(self) -> int: ...
    @property
    def cache_misses(self) -> int: ...
    @property
    def aborted(self) -> bool: ...
    @property
    def segments(self) -> list[SegmentCacheEvent]: ...
    @property
    def prefill_total_ms(self) -> float: ...
    @property
    def prefill_decode_ms(self) -> float: ...
    @property
    def cache_restore_ms(self) -> float: ...
    @property
    def cache_rerope_ms(self) -> float: ...

class FinalizeResult:
    @property
    def stored_entries(self) -> int: ...
    @property
    def stored_bytes(self) -> int: ...
    @property
    def task_entry_count(self) -> int: ...
    @property
    def task_total_bytes(self) -> int: ...
    @property
    def evicted_entries(self) -> int: ...
    @property
    def evicted_bytes(self) -> int: ...
    @property
    def cache_total_entries(self) -> int: ...
    @property
    def cache_total_bytes(self) -> int: ...
    @property
    def cache_pressure(self) -> float: ...
    @property
    def cache_store_ms(self) -> float: ...
    @property
    def cache_serialize_ms(self) -> float: ...
    @property
    def cache_prune_ms(self) -> float: ...

class PruneResult:
    @property
    def evicted_entries(self) -> int: ...
    @property
    def evicted_bytes(self) -> int: ...
    @property
    def evicted_ids(self) -> list[str]: ...
    @property
    def evicted_hashes(self) -> list[str]: ...
    @property
    def remaining_entries(self) -> int: ...
    @property
    def remaining_bytes(self) -> int: ...
    @property
    def pressure_before(self) -> float: ...
    @property
    def pressure_after(self) -> float: ...
    @property
    def prune_ms(self) -> float: ...

class KvCacheManager:
    def prefill(
        self, prompt: CompiledPrompt, seq_id: int = 0, use_cache: bool = True
    ) -> PrefillResult: ...
    def finalize_request(self, arg: PrefillResult, /) -> FinalizeResult: ...
    def commit_tokens(self, seq_id: int, new_tokens: Sequence[int]) -> None: ...
    def clear(self, seq_id: int | None = None, task_hash: str = "") -> None: ...
    def prune(
        self,
        target_bytes: int | None = None,
        max_entries: int | None = None,
        task_hash: str = "",
        include_pinned: bool = False,
    ) -> PruneResult: ...
    def stats(self) -> dict[str, Any]: ...

class ChunkKvCacheManager(KvCacheManager):
    def move_block(
        self, task_hash: str, msg_hash: str, storage: str, staging_seq_id: int = -1
    ) -> bool: ...

class ReRopeKvCacheManager(ChunkKvCacheManager):
    def __init__(
        self,
        ctx: Context,
        pruning: CachePruningConfig = ...,
        max_tokens_per_chunk: int = 256,
        storage: str = "ram",
    ) -> None: ...

class HybridReRopeKvCacheManager(ChunkKvCacheManager):
    def __init__(
        self,
        ctx: Context,
        pruning: CachePruningConfig = ...,
        max_tokens_per_chunk: int = 256,
        storage: str = "ram",
        replay_window: int | None = None,
        probe_curve: Mapping[int, float] = ...,
        decay_threshold: float = 0.2,
        max_recr_checkpoints_per_task: int = 8,
    ) -> None: ...
    @property
    def replay_window(self) -> int: ...

class PrefixKvCacheManager(KvCacheManager):
    def __init__(
        self,
        ctx: Context,
        pruning: CachePruningConfig = ...,
        storage: str = "ram",
        enable_checkpoints: bool = True,
        max_slot_checkpoints: int = 8,
        enable_prefix_snapshots: bool = True,
    ) -> None: ...
    def move_snapshot(self, prefix_hash: str, storage: str, staging_seq_id: int = -1) -> bool: ...

class KvMemoryProfile:
    def __init__(
        self,
        attn_bytes_per_token: float = 0.0,
        recr_checkpoint_bytes: int = 0,
        n_ctx: int = 4096,
        is_hybrid: bool = False,
        is_recurrent: bool = False,
        n_swa: int = 0,
        swa_full: bool = True,
    ) -> None: ...
    def to_dict(self) -> dict[str, Any]: ...
    @staticmethod
    def from_dict(data: dict, n_ctx: int = 16384) -> KvMemoryProfile: ...

    attn_bytes_per_token: float

    recr_checkpoint_bytes: int

    n_ctx: int

    is_hybrid: bool

    is_recurrent: bool

    n_swa: int

    swa_full: bool

    replay_window: int | None

    decay_curve: dict[int, float]

    architecture: str

    description: str

    n_params: int

    n_params_active: int

    weights_bytes: int

    active_weights_bytes: int

    flops_per_token: int

    n_layer: int

    n_embd: int

    n_head: int

    n_head_kv: int

    n_ctx_train: int

    expert_count: int

    expert_used_count: int

    type_k: str

    type_v: str

    memory_can_shift: bool

    recommended_kv_mode: str

    state_header_bytes: int

class KvCacheSizingRecommendation:
    @property
    def recommended_bytes(self) -> int: ...
    @property
    def profile(self) -> KvMemoryProfile: ...
    @property
    def storage(self) -> str: ...
    @property
    def target_tokens(self) -> int: ...
    @property
    def attn_budget_bytes(self) -> int: ...
    @property
    def recr_budget_bytes(self) -> int: ...
    @property
    def cap_bytes(self) -> int: ...
    @property
    def capped(self) -> bool: ...
    @property
    def cap_reason(self) -> str: ...

def probe_kv_memory_profile(
    ctx: Context,
    type_k: str = "q8_0",
    type_v: str = "q8_0",
    probe_decay: bool = False,
    decay_threshold: float = 0.2,
) -> KvMemoryProfile: ...
def probe_recurrent_decay(
    ctx: Context, distances: Sequence[int] = ..., decay_threshold: float = 0.2
) -> tuple[int, dict[int, float]]: ...
def recommend_kv_cache_bytes(
    ctx: Context | None,
    storage: str = "ram",
    target_ctx_multiplier: float = 2.0,
    expected_active_tasks: int = 3,
    checkpoints_per_task: int = 8,
    profile: KvMemoryProfile | None = None,
    available_ram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
) -> KvCacheSizingRecommendation: ...

class NativeEngine:
    @property
    def model(self) -> Model: ...
    @staticmethod
    def from_json(config_json: str) -> NativeEngine: ...
    def chat_json(
        self,
        request_json: str,
        on_delta: object = None,
        on_event: object = None,
        cancel_token: CancelToken | None = None,
    ) -> str: ...
    def complete_json(
        self,
        request_json: str,
        on_delta: object = None,
        on_event: object = None,
        cancel_token: CancelToken | None = None,
    ) -> str: ...
    @property
    def model_id(self) -> str: ...
    def model_info_json(self) -> str: ...
    def profile_json(self) -> str: ...
    def kv_status_json(self) -> str: ...
    def kv_clear(self, seq_id: int | None = None, task_hash: str = "") -> None: ...
    def kv_prune_json(self, prune_json: str = "{}") -> str: ...
    def metrics_json(self) -> str: ...
    def metrics_reset(self) -> None: ...
    def tokenize_json(self, req_json: str) -> str: ...
    def detokenize_json(self, req_json: str) -> str: ...
