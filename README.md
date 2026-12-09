# covas-inference

Custom `llama.cpp`-based OpenAI-compatible inference server featuring a C++20 native API (`libcovas_native` + `nanobind` module `covas_inference._native`), pluggable prompt & KV-cache management layers, and a FastAPI HTTP/SSE frontend.

## Architecture

```
HTTP / SSE (OpenAI API) ─▶ FastAPI (covas_inference.api)
                                 │
                                 ▼
                         InferenceEngine (async lock + worker thread, GIL released)
                           ├── PromptPipeline (covas_inference.prompt)
                           ├── KvCacheManager  (covas_inference.kv: LCP reuse, shift, cp, snapshots)
                           └── covas_inference._native (nanobind)
                                 └── libcovas_native.so (C++20 RAII API)
                                       └── llama.cpp (v1.1.1) + ggml (Vulkan / CPU / ROCm / CUDA)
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
    "temperature": 0.7,
    "stream": false
  }'
```

### Endpoints

- `GET /health` — Backend/device status and loaded model state
- `GET /v1/models` — Loaded model card and context limits
- `POST /v1/chat/completions` — OpenAI Chat Completions (JSON + SSE `stream=true` + `stream_options.include_usage` + `prompt_tokens_details.cached_tokens`)
- `POST /v1/completions` — OpenAI Text Completions (JSON + SSE)
- `POST /v1/tokenize` / `POST /v1/detokenize` — Model tokenizer access
- `GET /v1/kv/status` / `POST /v1/kv/clear` / `POST /v1/kv/prune` — Inspect, clear, or prune KV cache entries and slots

## Customizing Prompt & KV Handling

Subclass or implement the `PromptPipeline` (`covas_inference.prompt`) and `KvCacheManager` (`covas_inference.kv`) protocols and pass them directly into `InferenceEngine(..., prompt_pipeline=..., kv_manager=...)` and `create_app(engine=...)`.

### Per-Task Re-RoPE KV Cache (`ReRopeKvCacheManager`, default)

Designed for global-attention RoPE models (such as Qwen3-4B) while remaining KV-cache format agnostic (`f16`, `q8_0`, `q4_0`, etc.):
- **Task isolation**: Every request is grouped into an independent task cache keyed by the canonical SHA-256 hash of its first message (typically the system prompt).
- **Message-level original-position snapshots**: After prompt evaluation, each newly computed message segment is detached at its evaluated `base_pos` (`start_pos`) with zero store-time RoPE rotation and serialized alongside its message hash, `base_pos`, `reuse_count`, immutable `first_inserted_at` timestamp, `last_used_at` timestamp, and `pinned` flag (`--kv-cache-pin-task-root`).
- **Single-pass delta Re-RoPE on cache hit**: Incoming requests look up each individual message hash in the task's cache; hits are restored and shifted once by the signed delta `target_pos - base_pos` via `kv_seq_add` (skipped entirely when `delta == 0`), while only missing messages are evaluated.
- **Size-pressure pruning**: When configured via `--kv-cache-max-mb`, `--kv-cache-max-bytes`, or `--kv-cache-max-entries` (with low-watermark hysteresis `--kv-cache-target-ratio`, default `0.85`), entries above budget are automatically pruned by a composite retention score balancing time/request recency against reuse density (`reuse_count` normalized over lifetime since `first_inserted_at`). Manual eviction is also available via `POST /v1/kv/prune`.
- **Telemetry**: `GET /v1/kv/status` reports per-task entry counts, byte sizes, `first_inserted_at`, `last_used_at`, `age_seconds`, `idle_seconds`, `retention_score`, `cache_pressure`, and eviction totals; `POST /v1/kv/clear` supports clearing a specific `task_hash`, `seq_id`, or all caches.

### Prefix KV Cache (`PrefixKvCacheManager`)

Available via `--kv-cache-mode prefix` (`COVAS_KV_CACHE_MODE=prefix`), exposing native `llama.cpp` operations:
- `prepare()` / `commit_tokens()` — Longest-common-prefix KV reuse and surgical divergence trimming (`kv_seq_rm`)
- `shift_window()` — Sliding-window eviction + position shifting (`kv_seq_rm` + `kv_seq_add`)
- `copy_seq()` — Sequence branching (`kv_seq_cp`)
- `snapshot_seq()` / `restore_seq()` / `save_seq_file()` / `load_seq_file()` — Sequence state serialization in RAM or on disk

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
