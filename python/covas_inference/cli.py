from __future__ import annotations

import argparse
import json
import logging
import sys

import uvicorn

from covas_inference import _native
from covas_inference.api import create_app
from covas_inference.config import ServerSettings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="covas-server",
        description="Run the covas-inference llama.cpp OpenAI-compatible HTTP server.",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print native backend/GPU info and exit",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run the hardware-independent model/KV/decay probe on --model, print JSON, and exit",
    )
    parser.add_argument("--model", dest="model_path", help="Path to GGUF model file")
    parser.add_argument("--model-alias", dest="model_alias", help="Public model id for /v1/models")
    parser.add_argument("--host", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, help="Bind port (default: 8000)")
    parser.add_argument("--n-ctx", type=int, help="Total context length")
    parser.add_argument("--n-batch", type=int, help="Logical batch size")
    parser.add_argument("--n-ubatch", type=int, help="Physical ubatch size")
    parser.add_argument("--n-seq-max", type=int, help="Maximum concurrent/cached sequence slots")
    parser.add_argument("--n-gpu-layers", type=int, help="Number of layers to offload (-1 = all)")
    parser.add_argument("--flash-attn", type=int, choices=[-1, 0, 1], help="FlashAttention mode")
    parser.add_argument("--type-k", help="K cache ggml type (e.g. f16, q8_0)")
    parser.add_argument("--type-v", help="V cache ggml type (e.g. f16, q8_0)")
    parser.add_argument(
        "--swa-full",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allocate full-size SWA KV cache (default: true; disable to save VRAM on SWA models)",
    )
    parser.add_argument(
        "--kv-cache-mode",
        choices=["auto", "rerope", "prefix"],
        help=(
            "KV caching strategy (default: rerope; auto-falls back to prefix "
            "on recurrent/hybrid/non-shiftable models)"
        ),
    )
    parser.add_argument(
        "--kv-cache-storage",
        choices=["ram", "vram"],
        help=(
            "Backing storage for cached KV chunks and checkpoints: 'ram' (host RAM, default) "
            "or 'vram' (device GPU memory for faster device-to-device restore)"
        ),
    )
    parser.add_argument(
        "--kv-cache-max-tokens-per-chunk",
        type=int,
        help=(
            "Max tokens per Re-RoPE cached chunk; longer cacheable messages are split "
            "into chunks of this size (default: 256; 0 = disable)"
        ),
    )
    parser.add_argument(
        "--kv-cache-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable in-slot partial checkpoints for SWA/recurrent rollback "
            "in prefix mode (default: true)"
        ),
    )
    parser.add_argument(
        "--kv-cache-max-slot-checkpoints",
        type=int,
        help="Max per-slot partial checkpoints retained for SWA/recurrent rollback (default: 8)",
    )
    parser.add_argument(
        "--kv-cache-prefix-snapshots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable RAM full-state prefix snapshots in prefix mode (default: true)",
    )
    size_group = parser.add_mutually_exclusive_group()
    size_group.add_argument(
        "--kv-cache-max-mb",
        type=float,
        help=(
            "Max KV cache store size in MiB before pruning "
            "(default: auto-sized from model KV/recurrent footprint; 0 = unlimited)"
        ),
    )
    size_group.add_argument(
        "--kv-cache-max-bytes",
        type=int,
        help=(
            "Max KV cache store size in bytes before pruning "
            "(default: auto-sized from model KV/recurrent footprint; 0 = unlimited)"
        ),
    )
    parser.add_argument(
        "--kv-cache-target-ctx-multiplier",
        type=float,
        help=(
            "Target cached token capacity as a multiple of n_ctx when auto-sizing "
            "the KV cache budget (default: 2.0)"
        ),
    )
    parser.add_argument(
        "--kv-cache-max-entries",
        type=int,
        help="Max Re-RoPE cached message entries before pruning (0 = unlimited)",
    )
    parser.add_argument(
        "--kv-cache-target-ratio",
        type=float,
        help="Low-watermark fill ratio in (0, 1] drained down to during pruning (default: 0.95)",
    )
    parser.add_argument(
        "--kv-cache-recency-weight",
        type=float,
        help="Weight for recency component in eviction score (default: 1.0)",
    )
    parser.add_argument(
        "--kv-cache-frequency-weight",
        type=float,
        help="Weight for reuse-density component in eviction score (default: 0.5)",
    )
    parser.add_argument(
        "--kv-cache-half-life-seconds",
        dest="kv_cache_recency_half_life_seconds",
        type=float,
        help="Time half-life in seconds for recency decay (default: 300.0)",
    )
    parser.add_argument(
        "--kv-cache-half-life-requests",
        dest="kv_cache_recency_half_life_requests",
        type=int,
        help="Request-count half-life for recency decay (default: 32)",
    )
    parser.add_argument(
        "--kv-cache-min-age-seconds",
        type=float,
        help="Minimum age in seconds before soft-watermark eviction (default: 0.0)",
    )
    parser.add_argument(
        "--kv-cache-pin-task-root",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Legacy option, accepted for compatibility. Cache entries are never pinned.",
    )
    parser.add_argument("--chat-template", help="Override chat template name/Jinja string")
    parser.add_argument(
        "--default-temperature",
        type=float,
        help="Override the model temperature (0 to 2)",
    )
    parser.add_argument(
        "--normalize-requested-temperature",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Multiply the requested temperature by the model default (enabled by default)",
    )
    parser.add_argument(
        "--reasoning-format",
        dest="default_reasoning_format",
        choices=["auto", "none", "deepseek", "deepseek-legacy"],
        help="Default reasoning extraction format (default: auto)",
    )
    parser.add_argument(
        "--enable-thinking",
        dest="default_enable_thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable template thinking blocks by default (default: true)",
    )
    parser.add_argument(
        "--reasoning-effort",
        dest="default_reasoning_effort",
        help="Default OpenAI reasoning_effort level when omitted by clients",
    )
    parser.add_argument(
        "--reasoning-budget-minimal",
        type=int,
        help="Default thinking token budget for reasoning_effort='minimal' (default: 64)",
    )
    parser.add_argument(
        "--reasoning-budget-low",
        type=int,
        help="Default thinking token budget for reasoning_effort='low' (default: 256)",
    )
    parser.add_argument(
        "--reasoning-budget-medium",
        type=int,
        help="Default thinking token budget for reasoning_effort='medium' (default: 1024)",
    )
    parser.add_argument(
        "--reasoning-budget-high",
        type=int,
        help="Default thinking token budget for reasoning_effort='high' (default: 4096)",
    )
    parser.add_argument("--log-level", help="Uvicorn log level (info, warning, debug)")
    parser.add_argument(
        "--llama-log-level",
        choices=["error", "warn", "info", "debug"],
        help="Native llama.cpp log verbosity",
    )
    return parser


def _print_backend_info() -> None:
    _native.init_backend()
    info = _native.get_backend_info()
    payload = {
        "llama_version": info.llama_version,
        "supports_gpu_offload": info.supports_gpu_offload,
        "supports_mmap": info.supports_mmap,
        "supports_mlock": info.supports_mlock,
        "max_devices": info.max_devices,
        "max_parallel_sequences": info.max_parallel_sequences,
        "devices": [
            {
                "name": d.name,
                "description": d.description,
                "type": d.type,
                "memory_free_mib": round(d.memory_free / (1024 * 1024), 1),
                "memory_total_mib": round(d.memory_total / (1024 * 1024), 1),
            }
            for d in info.devices
        ],
        "system_info": info.system_info.strip(),
    }
    print(json.dumps(payload, indent=2))


def _settings_from_args(args: argparse.Namespace) -> ServerSettings:
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k not in ("info", "probe") and v is not None
    }
    max_mb = overrides.pop("kv_cache_max_mb", None)
    if max_mb is not None:
        if max_mb < 0:
            raise ValueError("--kv-cache-max-mb must be >= 0")
        overrides["kv_cache_max_bytes"] = int(max_mb * 1024 * 1024)
    return ServerSettings(**overrides)


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    pkg_logger = logging.getLogger("covas_inference")
    pkg_logger.setLevel(level)
    if not pkg_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s: %(message)s"))
        pkg_logger.addHandler(handler)
    pkg_logger.propagate = False


def _run_probe(settings: ServerSettings) -> None:
    if not settings.model_path:
        raise SystemExit("--probe requires --model /path/to/model.gguf")
    from pathlib import Path

    from covas_inference.kv import probe_kv_memory_profile

    _native.init_backend()
    _native.set_log_level(_native.LogLevel.ERROR)
    model_path = Path(settings.model_path)
    model = _native.Model.load(
        _native.ModelConfig(
            model_path=str(model_path),
            n_gpu_layers=settings.n_gpu_layers,
            main_gpu=settings.main_gpu,
            split_mode=settings.split_mode,
        )
    )
    info = model.info()
    # Small n_ctx (2048) is enough for both the 2-token KV probe and the 1024-token decay probe.
    probe_ctx_len = max(2048, min(settings.n_ctx, 4096))
    ctx = _native.Context(
        model,
        _native.ContextConfig(
            n_ctx=probe_ctx_len,
            n_batch=min(settings.n_batch, probe_ctx_len),
            n_ubatch=min(settings.n_ubatch, 512),
            n_seq_max=2,
            kv_unified=True,
            swa_full=settings.swa_full,
            type_k=settings.type_k,
            type_v=settings.type_v,
        ),
    )
    prof = probe_kv_memory_profile(
        ctx,
        type_k=settings.type_k,
        type_v=settings.type_v,
        probe_decay=bool(info.is_hybrid and not info.is_recurrent),
    )
    out = prof.to_dict()
    out["filename"] = model_path.name
    print(json.dumps(out, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.info:
        _print_backend_info()
        return 0

    settings = _settings_from_args(args)
    if args.probe:
        _run_probe(settings)
        return 0
    _configure_logging(settings.log_level)
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
