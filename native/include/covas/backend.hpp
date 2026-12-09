#pragma once

#include "covas/types.hpp"

namespace covas {

/// Initialize the llama.cpp and ggml backends (thread-safe, idempotent).
COVAS_API void init_backend();

/// Set the minimum log level forwarded by the native llama/ggml log callback.
COVAS_API void set_log_level(LogLevel level);

/// Query backend capabilities and enumerated compute devices (CPU, Vulkan/CUDA/HIP GPUs).
COVAS_API BackendInfo get_backend_info();

} // namespace covas
