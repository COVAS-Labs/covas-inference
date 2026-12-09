#include "covas/backend.hpp"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

#include "ggml-backend.h"
#include "llama.h"

namespace covas {
namespace {

std::once_flag g_backend_init_once;
std::atomic<int32_t> g_log_level{static_cast<int32_t>(LogLevel::Warn)};
thread_local bool g_last_log_accepted = false;

int32_t ggml_level_rank(enum ggml_log_level level) {
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: return 0;
        case GGML_LOG_LEVEL_WARN:  return 1;
        case GGML_LOG_LEVEL_INFO:  return 2;
        case GGML_LOG_LEVEL_DEBUG: return 3;
        case GGML_LOG_LEVEL_NONE:  return 4;
        case GGML_LOG_LEVEL_CONT:  return -1;
    }
    return 2;
}

void covas_log_callback(enum ggml_log_level level, const char* text, void* /*user_data*/) {
    if (!text) {
        return;
    }
    if (level == GGML_LOG_LEVEL_CONT) {
        if (g_last_log_accepted) {
            std::fputs(text, stderr);
        }
        return;
    }
    const int32_t rank = ggml_level_rank(level);
    const int32_t threshold = g_log_level.load(std::memory_order_relaxed);
    g_last_log_accepted = (rank <= threshold);
    if (g_last_log_accepted) {
        std::fputs(text, stderr);
    }
}

std::string device_type_to_string(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "cpu";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "gpu";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "igpu";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "accel";
        case GGML_BACKEND_DEVICE_TYPE_META:  return "meta";
    }
    return "unknown";
}

} // namespace

ggml_type parse_kv_cache_type(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char c : name) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }

    if (lower == "f32")    return GGML_TYPE_F32;
    if (lower == "f16")    return GGML_TYPE_F16;
    if (lower == "bf16")   return GGML_TYPE_BF16;
    if (lower == "q8_0")   return GGML_TYPE_Q8_0;
    if (lower == "q4_0")   return GGML_TYPE_Q4_0;
    if (lower == "q4_1")   return GGML_TYPE_Q4_1;
    if (lower == "q5_0")   return GGML_TYPE_Q5_0;
    if (lower == "q5_1")   return GGML_TYPE_Q5_1;
    if (lower == "iq4_nl") return GGML_TYPE_IQ4_NL;

    throw std::invalid_argument("Unsupported KV cache type: '" + name + "'");
}

void init_backend() {
    std::call_once(g_backend_init_once, []() {
        llama_log_set(covas_log_callback, nullptr);
        llama_backend_init();
    });
}

void set_log_level(LogLevel level) {
    g_log_level.store(static_cast<int32_t>(level), std::memory_order_relaxed);
}

BackendInfo get_backend_info() {
    init_backend();

    BackendInfo info;
    const char* ver = llama_version();
    info.llama_version = ver ? ver : "";
    const char* sys = llama_print_system_info();
    info.system_info = sys ? sys : "";
    info.supports_gpu_offload = llama_supports_gpu_offload();
    info.supports_mmap = llama_supports_mmap();
    info.supports_mlock = llama_supports_mlock();
    info.max_devices = static_cast<uint32_t>(llama_max_devices());
    info.max_parallel_sequences = static_cast<uint32_t>(llama_max_parallel_sequences());

    const size_t dev_count = ggml_backend_dev_count();
    info.devices.reserve(dev_count);
    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) {
            continue;
        }
        DeviceInfo d;
        const char* name = ggml_backend_dev_name(dev);
        const char* desc = ggml_backend_dev_description(dev);
        d.name = name ? name : "";
        d.description = desc ? desc : "";
        d.type = device_type_to_string(ggml_backend_dev_type(dev));
        size_t mem_free = 0;
        size_t mem_total = 0;
        ggml_backend_dev_memory(dev, &mem_free, &mem_total);
        d.memory_free = static_cast<uint64_t>(mem_free);
        d.memory_total = static_cast<uint64_t>(mem_total);
        info.devices.push_back(std::move(d));
    }

    return info;
}

} // namespace covas
