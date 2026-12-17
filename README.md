# covas-inference

An OpenAI-compatible inference server built on llama.cpp. The standalone server and Python frontend share one C++20 engine for generation, prompt compilation, KV caching, sizing, and metrics.

## Architecture

```
FastAPI HTTP/SSE → NativeEngineAdapter → nanobind ─┐
                                                   ├→ libcovas_native → llama.cpp → ggml
Standalone HTTP/SSE server ────────────────────────┘
```

## Build & Setup

By default, `CMakeLists.txt` (`COVAS_AUTO_VULKAN=ON`) automatically detects the Vulkan SDK and `glslc` and builds `ggml-vulkan` alongside the CPU backend.

```bash
# Create .venv, compile llama.cpp + libcovas_native + _native, and install dependencies
uv sync

# Inspect detected native backends & GPUs
uv run covas-server --info
```

### Standalone CMake Presets (Optional C++ Builds)

Presets in `CMakePresets.json` support explicit backends:

```bash
cmake --preset vulkan && cmake --build --preset vulkan   # Vulkan GPU
cmake --preset cpu    && cmake --build --preset cpu      # CPU only
cmake --preset rocm   && cmake --build --preset rocm     # AMD ROCm / HIP (gfx1030 target)
cmake --preset cuda   && cmake --build --preset cuda     # NVIDIA CUDA
```

You can also force a specific backend in Python builds via `CMAKE_ARGS`, e.g.:

```bash
CMAKE_ARGS="-DGGML_VULKAN=OFF" uv sync --reinstall-package covas-inference
```

## Running the Server

```bash
uv run covas-server \
  --model /path/to/model.gguf \
  --host 127.0.0.1 \
  --port 8000 \
  --n-ctx 8192 \
  --n-seq-max 8 \
  --kv-cache-mode rerope \
  --n-gpu-layers -1
```

Example OpenAI request:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [
      {"role": "system", "content": "You are concise."},
      {"role": "user", "content": "Hello!"}
    ],
    "stream": false
  }'
```

### Sampling defaults

Both servers match the GGUF filename against the [model catalog](python/covas_inference/data/model_profiles.json). Each entry includes its sampling parameters and source links. Rebuild the native engine after editing the catalog. See `GET /v1/models/profile` for the loaded model’s startup values.

- Qwen3 and Qwen3.5 use the general-purpose settings for the active thinking mode. The `non_thinking` block overrides only the listed fields. Raw text completions use the startup mode.
- Gemma 4 and Nemotron Bolt use temperature 1, top-p 0.95 and top-k 64. Ministral 3 Instruct uses temperature 0.1. Its model cards give no specific top-p or top-k targets, so both filters are disabled. The catalog disables min-p unless explicitly requested.
- Unknown filenames keep the engine defaults, including temperature 0.7, top-p 0.95, top-k 40 and min-p 0.05. Model aliases do not affect lookup.

**Normalize requested temperature** is on by default for chat and text completions. Omit `temperature` or send `1` to use the model default. Sending `0.5` with a default of `0.7` produces `0.35`. Zero selects greedy decoding. Other sampling fields override the corresponding default individually.

To set one base temperature for both modes, enter **Default temperature** in advanced setup or pass `--default-temperature` at startup. To use client temperatures directly, uncheck **Normalize requested temperature** or pass `--no-normalize-requested-temperature`. The Python server also accepts `COVAS_DEFAULT_TEMPERATURE` and `COVAS_NORMALIZE_REQUESTED_TEMPERATURE=false`.

### Endpoints

- `GET /` / `GET /ui` — Static real-time KV Cache & Request Visualizer (live chunk hits/misses, PP sweep, TG blocks, cache grid & evictions, KPIs, and log stream)
- `GET /health` — Backend/device status and loaded model state
- `GET /v1/models` — Loaded model card and context limits
- `POST /v1/chat/completions` — OpenAI Chat Completions (JSON + SSE `stream=true` + `stream_options.include_usage` + `prompt_tokens_details.cached_tokens`)
- `POST /v1/completions` — OpenAI Text Completions (JSON + SSE)
- `POST /v1/tokenize` / `POST /v1/detokenize` — Model tokenizer access
- `GET /v1/kv/status` / `POST /v1/kv/clear` / `POST /v1/kv/prune` — Inspect, clear, or prune KV cache entries and slots
- `GET /v1/metrics` / `POST /v1/metrics/reset` — Aggregate & per-task cache, latency (TTFB/PP/TG), and eviction metrics
- `GET /v1/metrics/stream` / `GET /v1/logs/stream` — Live SSE streams for metrics updates and structured per-request `[kv]`/`[pp]`/`[tg]`/`[cache]` processing events

## Using the engine from Python

```python
from covas_inference import GenerationRequest, InferenceEngine, ServerSettings

async def run(model_path: str) -> str:
    engine = InferenceEngine.from_settings(ServerSettings(model_path=model_path))
    try:
        result = await engine.generate(GenerationRequest(prompt="Hello", max_tokens=16))
        return result.text
    finally:
        engine.close()
```

`InferenceEngine` is the async adapter for the native engine. Use `create_app(settings=settings)` to let FastAPI manage its lifetime. Direct imports from `covas_inference.engine` and the old constructor accepting Python prompt and KV implementations have been removed. The `covas_inference.prompt` and `covas_inference.kv` packages expose the native compiler and cache managers for inspection and tests. Change inference behavior in `native/src` so both frontends use it.

### Per-Task Re-RoPE KV Cache (`ReRopeKvCacheManager`, default)

Designed for global-attention and full-SWA RoPE models (such as Gemma 4, Nemotron 3.5 Bolt, and Qwen3) while remaining KV-cache format agnostic (`q8_0` default, `f16`, `q4_0`, etc.):
- **Task identity** comes from the original system message, falling back to the first message when the system role is absent. The canonical SHA-256 digest covers role and text. Tools and chat templates can change individual chunks while the task stays the same.
- **Attention sinks** require an original position-zero chunk at position zero. A chunk from position zero can move forward. Reuse always requires matching chunk tokens.
- **Chunked message & tool snapshots in host RAM**: Long cacheable messages are split into `max_tokens_per_chunk` chunks (default `256`), and tool declarations (both JSON `<tools>` and Gemma 4 `<|tool>declaration:...<tool|>`) are split into individual `tool_def` chunks. Snapshots live in host RAM while GPU VRAM only holds the active sequence.
- **Single-pass delta Re-RoPE + mid-prompt SWA pre-capture**: Hits are restored from host RAM into a staging slot, shifted once by `target_pos - base_pos` via `kv_seq_add` (skipped when `delta == 0`), and copied into the active sequence. On SWA models (`n_swa > 0`), newly decoded mid-prompt chunks are pre-captured immediately after decode before later positions advance past the SWA window.
- **Global eviction** ranks incoming and resident chunks and recurrent checkpoints together under the configured byte and entry limits. Priority decays with elapsed time and requests since last use, and rises with reuse per lifetime window. No task has a reservation or pinned root. Up to 4,096 evicted or rejected entries retain history so repeated requests can earn admission. Manual pruning is available via `POST /v1/kv/prune`.
- **Telemetry**: `GET /v1/kv/status`, `GET /v1/metrics`, and SSE endpoints (`/v1/metrics/stream`, `/v1/logs/stream`) report per-task hit rates, TTFB/PP/TG timings, cache pressure, ordered cache blocks, and eviction volume.

### Hybrid Re-RoPE + Split-Restore KV Cache (`HybridReRopeKvCacheManager`)

Automatically selected for shiftable hybrid attention + recurrent models (e.g. **Qwen3.5** with 24 Gated DeltaNet + 8 Full-Attention layers) under `--kv-cache-mode auto` or `rerope`:
- **Split `ATTN_ONLY` + `PARTIAL_ONLY` serialization**: Full-attention KV chunks (`STATE_SEQ_FLAG_ATTN_ONLY`, only `17.0 KiB/tok` on Qwen3.5-9B at `q8_0`) are cached and M-RoPE position-shifted independently of the fixed-size recurrent state (`STATE_SEQ_FLAG_PARTIAL_ONLY`, `~50.3 MiB` on Qwen3.5-9B).
- **Runtime impulse-response decay probe**: On startup (when `replay_window` is not explicitly set), measures the model's empirical recurrent memory decay (`W_replay`) with zero model-specific tensor names.
- **Checkpoint reuse** validates the ordered prefix or a matching suffix at least `W_replay` tokens long after the last edit. The latest usable checkpoint serves the request. Each usable checkpoint gets credit once per request, including earlier matches. Long prefills can also save a fallback checkpoint at least `max(512, W_replay)` tokens before the final cacheable boundary.

### Prefix KV Cache (`PrefixKvCacheManager`)

Available via `--kv-cache-mode prefix` (`COVAS_KV_CACHE_MODE=prefix`), and automatically selected as a fallback (`--kv-cache-mode auto`) for purely recurrent or non-shiftable models:
The native manager reuses the longest valid prefix and trims divergent tokens. Partial checkpoints support rollback on sliding-window and recurrent models. Full prefix snapshots allow switching between conversations on the same slot. Low-level sequence operations are available on `_native.Context`.

## Model Support & Compatibility Findings

Benchmarked on **AMD RX 6700 XT (12 GiB VRAM, Vulkan)** + **Ryzen 9 5900X (31 GiB RAM)** by replaying the **full 213-request COVAS Elite: Dangerous sample set** (`covas_combat`: 28, `covas_mining`: 52, `covas_tools`: 133 — ~1.05M–1.18M total prompt tokens per model) with `n_ctx=16384`, `q8_0` KV cache (`--type-k q8_0 --type-v q8_0`), and `enable_thinking=False`.

### Verified Models (Full 213-Request COVAS Benchmark)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark-vram-latency-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/benchmark-vram-latency-light.png">
  <img alt="Local Model VRAM vs. Aligned p50 Latency — COVAS Cache vs. llama.cpp Default" src="docs/benchmark-vram-latency-dark.png">
</picture>

| Model & GGUF URL | Weights | Arch | Observed KV / Token (`q8_0`) | Standalone VRAM (`16k`, `q8_0`) | Cache Mode & Budget | Cache Hit % | Eff. Prefill (Raw) | TG Speed | TTFB p50 | Recommended Parameters |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| **Gemma 4 E2B** ([`gemma-4-E2B-it-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/blob/main/gemma-4-E2B-it-Q4_K_M.gguf)) | 2.9 GiB | `gemma4` (35L, SWA 512) | `9.6 KiB/tok` | **2.12 GiB** | Re-RoPE `512 MiB` | **86.8%** | **29,485 tok/s** *(7,438)* | **100.9 tok/s** | **194 ms** | `--n-ctx 16384 --kv-cache-mode rerope --kv-cache-max-mb 512` |
| **Gemma 4 E4B** ([`gemma-4-E4B-it-Q4_K_M.gguf`](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-Q4_K_M.gguf)) | 4.7 GiB | `gemma4` (42L, SWA 512) | `29.8 KiB/tok` | **3.89 GiB** | Re-RoPE `512 MiB` | **86.7%** | **11,289 tok/s** *(2,806)* | **58.0 tok/s** | **425 ms** | `--n-ctx 16384 --kv-cache-mode rerope --kv-cache-max-mb 512` |
| **NVIDIA Nemotron 3.5 Bolt E4B** ([`NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/blob/main/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf)) | 4.8 GiB | `gemma4 E4B` (42L, SWA 512) | `29.8 KiB/tok` | **4.30 GiB** | Re-RoPE `512 MiB` | **86.7%** | **11,239 tok/s** *(2,776)* | **53.9 tok/s** | **426 ms** | `--n-ctx 16384 --kv-cache-mode rerope --kv-cache-max-mb 512` |
| **Qwen3.5-4B** ([`Qwen3.5-4B-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-UD-Q4_K_XL.gguf)) | 2.7 GiB | `qwen35` (32L: 24 DeltaNet + 8 Full) | `17.0 KiB/tok` *(attn)* + `50.3 MiB` *(recr)* | **3.68 GiB** | **Hybrid Re-RoPE** `2048 MiB` *(auto)* | **81.8%** | **5,763 tok/s** *(1,433)* | **76.7 tok/s** | **592 ms** | `--n-ctx 16384 --kv-cache-mode auto --kv-cache-max-mb 2048` |
| **Qwen3-4B** ([`Qwen3-4B-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q4_K_M.gguf)) | 2.4 GiB | `qwen3` (36L, pure GQA) | `76.5 KiB/tok` | **3.84 GiB** | Re-RoPE `1024 MiB` | **77.1%** | **3,496 tok/s** *(1,036)* | 37.6 tok/s | 847 ms | `--n-ctx 16384 --kv-cache-mode rerope --kv-cache-max-mb 1024` |
| **Qwen3.5-9B** ([`Qwen3.5-9B-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/main/Qwen3.5-9B-UD-Q4_K_XL.gguf)) | 5.6 GiB | `qwen35` (32L: 24 DeltaNet + 8 Full) | `17.0 KiB/tok` *(attn)* + `50.3 MiB` *(recr)* | **6.01 GiB** | **Hybrid Re-RoPE** `2048 MiB` *(auto)* | **81.5%** | **3,326 tok/s** *(797)* | **48.2 tok/s** | **992 ms** | `--n-ctx 16384 --kv-cache-mode auto --kv-cache-max-mb 2048` |
| **Ministral-3-8B\*** ([`Ministral-3-8B-Instruct-2512-Q4_K_M.gguf`](https://huggingface.co/unsloth/Ministral-3-8B-Instruct-2512-GGUF/blob/main/Ministral-3-8B-Instruct-2512-Q4_K_M.gguf)) | 4.9 GiB | `mistral3` (34L, pure GQA) | `72.3 KiB/tok` | **5.98 GiB** | Re-RoPE `2048 MiB`\* | **89.3%** | **4,715 tok/s** *(634)* | 38.1 tok/s | **877 ms** | `--n-ctx 16384 --kv-cache-mode rerope --kv-cache-max-mb 2048` *(needs template + delimiter fix)* |
| **Gemma 4 12B IT QAT** ([`gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/blob/main/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf)) | 6.3 GiB | `gemma4` (48L, SWA 1024) | `178.5 KiB/tok` | **9.61 GiB** | Re-RoPE `2048 MiB` | **86.2%** | **2,778 tok/s** *(935)* | 20.9 tok/s | 1,658 ms | `--n-ctx 16384 --kv-cache-mode rerope --kv-cache-max-mb 2048` *(or `4096`)* |

> **Hybrid Re-RoPE on `Qwen3.5-9B`**: 75% of Qwen3.5-9B's layers (24/32) are recurrent **Gated DeltaNet** layers (`is_hybrid=True`). With `HybridReRopeKvCacheManager` (split `ATTN_ONLY` M-RoPE shifting + `PARTIAL_ONLY` recurrent checkpoint restore past `W_replay`), COVAS's volatile `message_1_user` (live ship status) no longer forces full re-prefill. Because each `PARTIAL_ONLY` DeltaNet checkpoint is `~50.3 MiB` while full-attention KV is tiny (`17.0 KiB/tok`), sizing the cache at `2048 MiB` eliminates checkpoint churn (`0.06×` turnover vs `5.73×` at `1024 MiB`), pushing hit rate to **81.5%**, effective prefill to **3,326 tok/s**, and p50 TTFB to **992 ms** (`7m 07s` total 213-request wall time) — outperforming Gemma 4 12B QAT (`2,778 tok/s`, `1,658 ms` TTFB, `20.9 tok/s` TG) while using **3.6 GiB less VRAM**.

### Template & Architecture Audit (Code / Template Review)

| Model & Reference | Arch (`llama.cpp b12977`) | Status | Expected KV / VRAM (`16k`, `q8_0` KV) | Findings for COVAS Workloads |
|---|---|---|---|---|
| **Qwen3-8B** ([`Qwen3-8B-Q4_K_M.gguf`](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q4_K_M.gguf)) | `qwen3` (36L, pure GQA) | **OOTB (Re-RoPE)** | `76.5 KiB/tok` · **~6.2 GiB VRAM** | Same architecture & ChatML + JSON `<tools>` template as Qwen3-4B; keeps consecutive `user` messages separate; `_find_tool_json_spans` splits tools cleanly. Recommend `--kv-cache-max-mb 1024` (or `2048`). |
| **gpt-oss-20b** ([`gpt-oss-20b-MXFP4.gguf`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/blob/main/gpt-oss-20b-MXFP4.gguf), [`gpt-oss-20b-Q4_K_M.gguf`](https://huggingface.co/unsloth/gpt-oss-20b-GGUF/blob/main/gpt-oss-20b-Q4_K_M.gguf)) | `gpt-oss` (24L MoE 32×, ~3.6B active, 1:1 SWA 128 + Full) | **OOTB (Re-RoPE)** | **`25.5 KiB/tok`** · **~12.0–12.5 GiB VRAM** | Tiny KV (`~408 MiB` @ 16k), learned attention sinks, Harmony template keeps consecutive `user` turns separate & shares `pos=0` `system` across 0/32-tool turns. Fits 16–24 GiB GPUs (e.g. RX 7900 XTX) at full speed, or 12 GiB GPUs via `Q4_K_M` + `--n-gpu-layers 22` (`--n-ctx 12288`). |
| **Ministral-3-8B / 3B (`2512`)** ([`Ministral-3-8B-Instruct-2512`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512), [`Ministral-3-3B-Instruct-2512`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512)) | `mistral3` (34L GQA) | **Needs template + delimiter fix** | `72.3 KiB/tok` · **5.98 GiB** (8B) / ~3 GiB (3B) | Unsloth's GGUF template enforces strict user/assistant alternation (rejects COVAS's consecutive `user` preamble messages unless that guard is removed), and `llama.cpp`'s `ministral3.cpp` parser omits `message_delimiters`. With both fixed (benchmark row above\*), `[SYSTEM_PROMPT]` stays identical across 0/32-tool turns and Re-RoPE reaches **89.3% hit** / **877 ms TTFB p50** (5.1× faster than `llama.cpp` LCP). |
| **Ministral-8B-Instruct-2410** ([`Ministral-8B-Instruct-2410`](https://huggingface.co/mistralai/Ministral-8B-Instruct-2410)) | `llama` (SWA 32k) | **Incompatible OOTB** | ~6–7 GiB | Jinja template raises an exception on consecutive `user` messages (`"conversation roles must alternate user/assistant/..."`), which breaks COVAS's multi-user-message preamble unless a custom template is supplied. |
| **Hybrid attention + recurrent models** (Qwen3.5 DeltaNet, etc.) | `is_hybrid` + shiftable attn | **OOTB (Hybrid Re-RoPE)** | Model-dependent | Automatically selects `HybridReRopeKvCacheManager`: splits `ATTN_ONLY` M-RoPE-shifted KV from `PARTIAL_ONLY` recurrent checkpoints with runtime decay probing (`W_replay`). |
| **Purely recurrent / non-shiftable models** (Mamba, RWKV, etc.) | `is_recurrent` | **Auto-fallback to Prefix** | Model-dependent | Falls back to `PrefixKvCacheManager` with partial-state checkpoints and RAM prefix snapshots. |

### Key KV & Memory Takeaways

- **Default `q8_0` KV cache (`--type-k q8_0 --type-v q8_0`)**: Keeps active GPU VRAM, host-RAM/VRAM Re-RoPE cache storage (`512 MiB` holds **~17,600 tokens** on Gemma 4 E4B / Nemotron 3.5 Bolt E4B), and PCIe restore traffic lean with practically lossless quality.
- **Host-RAM restore speed**: Restoring ~4,800 cached tokens from host RAM over PCIe 4.0 takes `~37–72 ms` (+ `~6 ms` Re-RoPE) vs `~2,000+ ms` to recompute — a **20×–50×** prefill speedup while keeping GPU VRAM free for larger weights/context.
- **Gemma 4 / Nemotron 3.5 Bolt** split tool declarations and the system footer into reusable chunks. Mid-prompt SWA capture preserves earlier chunks before the sliding window advances.

## Testing & Benchmarking

```bash
# Run C++ native tests and full pytest suite
./scripts/build.sh

# Benchmark the per-task Re-RoPE KV cache (synthetic tiny model, real GGUF, or running server)
uv run python scripts/benchmark_rerope.py --synthetic
uv run python scripts/benchmark_rerope.py --model /path/to/qwen3-4b.gguf --n-ctx 8192
uv run python scripts/benchmark_rerope.py --base-url http://127.0.0.1:8000 --clear-first

# Benchmark a continuous 200-entry chat with a 50-entry sliding window (Re-RoPE vs Prefix)
uv run python scripts/benchmark_sliding_chat.py --model /path/to/qwen3-4b.gguf --kv-mode both
```
