from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ServerSettings(BaseSettings):
    """Runtime configuration for the covas-inference OpenAI server."""

    model_config = SettingsConfigDict(env_prefix="COVAS_", env_file=".env", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8000

    model_path: str | None = None
    model_alias: str | None = None
    n_gpu_layers: int = -1
    main_gpu: int = 0
    split_mode: int = 1
    check_tensors: bool = False

    n_ctx: int = 4096
    n_batch: int = 2048
    n_ubatch: int = 512
    n_seq_max: int = 8
    n_threads: int = 0
    n_threads_batch: int = 0
    flash_attn: int = -1
    offload_kqv: bool = True
    kv_unified: bool = True
    swa_full: bool = True
    type_k: str = "q8_0"
    type_v: str = "q8_0"
    kv_cache_mode: Literal["auto", "rerope", "prefix"] = "rerope"
    kv_cache_storage: Literal["ram", "vram"] = "ram"
    kv_cache_max_tokens_per_chunk: int = 256
    kv_cache_checkpoints: bool = True
    kv_cache_max_slot_checkpoints: int = 8
    kv_cache_prefix_snapshots: bool = True

    kv_cache_max_bytes: int | None = None
    kv_cache_target_ctx_multiplier: float = 2.0
    kv_cache_max_entries: int = 0
    kv_cache_target_ratio: float = 0.95
    kv_cache_recency_weight: float = 1.0
    kv_cache_frequency_weight: float = 0.5
    kv_cache_recency_half_life_seconds: float = 300.0
    kv_cache_recency_half_life_requests: int = 32
    kv_cache_min_age_seconds: float = 0.0
    kv_cache_pin_task_root: bool = False

    chat_template: str = ""
    default_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    normalize_requested_temperature: bool = True
    default_max_tokens: int = 512
    default_reasoning_format: Literal["auto", "none", "deepseek", "deepseek-legacy"] = "auto"
    default_enable_thinking: bool = True
    default_reasoning_effort: str | None = None
    reasoning_budget_minimal: int = 64
    reasoning_budget_low: int = 256
    reasoning_budget_medium: int = 1024
    reasoning_budget_high: int = 4096
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    log_level: str = "info"
    llama_log_level: str = "warn"
