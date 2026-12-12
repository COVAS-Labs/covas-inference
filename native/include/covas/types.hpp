#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "llama.h"

#if defined(COVAS_STATIC)
#  define COVAS_API
#elif defined(_WIN32)
#  if defined(COVAS_BUILDING_SHARED)
#    define COVAS_API __declspec(dllexport)
#  else
#    define COVAS_API __declspec(dllimport)
#  endif
#else
#  define COVAS_API __attribute__((visibility("default")))
#endif

namespace covas {

enum class LogLevel : int32_t {
    Error = 0,
    Warn  = 1,
    Info  = 2,
    Debug = 3,
};

struct DeviceInfo {
    std::string name;
    std::string description;
    std::string type; // "cpu" | "gpu" | "igpu" | "accel" | "meta"
    uint64_t memory_free = 0;
    uint64_t memory_total = 0;
};

struct BackendInfo {
    std::string llama_version;
    std::string system_info;
    bool supports_gpu_offload = false;
    bool supports_mmap = false;
    bool supports_mlock = false;
    uint32_t max_devices = 0;
    uint32_t max_parallel_sequences = 0;
    std::vector<DeviceInfo> devices;
};

struct ModelConfig {
    std::string model_path;
    int32_t n_gpu_layers = -1;
    int32_t main_gpu = 0;
    int32_t split_mode = 1; // 0 = none, 1 = layer, 2 = row, 3 = tensor
    std::string device;     // empty = auto, "cpu" = CPU-only, or ggml device name (e.g. "Vulkan0")
    bool vocab_only = false;
    bool check_tensors = false;
};

struct ModelInfo {
    std::string description;
    std::string chat_template;
    int32_t n_vocab = 0;
    int32_t n_ctx_train = 0;
    int32_t n_embd = 0;
    int32_t n_layer = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    uint64_t n_params = 0;
    uint64_t size_bytes = 0;
    int32_t bos_token = LLAMA_TOKEN_NULL;
    int32_t eos_token = LLAMA_TOKEN_NULL;
    int32_t eot_token = LLAMA_TOKEN_NULL;
    bool add_bos = false;
    bool add_eos = false;
    bool has_encoder = false;
    bool has_decoder = false;
    bool is_recurrent = false;
    bool is_hybrid = false;
    int32_t n_swa = 0;
};

struct ContextConfig {
    uint32_t n_ctx = 4096;
    uint32_t n_batch = 2048;
    uint32_t n_ubatch = 512;
    uint32_t gpu_yield_ms = 0;   // optional sleep (ms) between GPU micro-batches/tokens to leave headroom for games
    uint32_t n_seq_max = 4;
    int32_t n_threads = 0;       // 0 = auto
    int32_t n_threads_batch = 0; // 0 = auto
    int32_t flash_attn = -1;     // -1 = auto, 0 = disabled, 1 = enabled
    bool offload_kqv = true;
    bool kv_unified = false;
    bool swa_full = true;
    std::string type_k = "f16";
    std::string type_v = "f16";
    bool embeddings = false;
    bool no_perf = false;
};

struct BatchEntry {
    int32_t token = LLAMA_TOKEN_NULL;
    int32_t pos = 0;
    std::vector<int32_t> seq_ids = {0};
    bool output_logits = false;
};

struct SamplerConfig {
    uint32_t seed = LLAMA_DEFAULT_SEED;
    float temperature = 0.7f;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float typical_p = 1.0f;
    int32_t penalty_last_n = 64;
    float repeat_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    std::vector<std::pair<int32_t, float>> logit_bias;
    std::string grammar;
    std::string grammar_root = "root";
    int32_t reasoning_budget_tokens = -1; // -1 = disabled/unlimited, >= 0 = token budget
    std::string reasoning_budget_start_tag;
    std::vector<std::string> reasoning_budget_end_tags;
    std::string reasoning_budget_message =
        "\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";
};

struct ChatToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
    std::string tool_call_id;
    std::string tool_name;
};

struct ChatTool {
    std::string name;
    std::string description;
    std::string parameters_json = "{}";
};

struct ChatTemplateCaps {
    bool supports_tools = false;
    bool supports_tool_calls = false;
    bool supports_system_role = false;
    bool supports_parallel_tool_calls = false;
    bool supports_preserve_reasoning = false;
    bool supports_reasoning_effort = false;
    bool supports_string_content = true;
    bool supports_typed_content = false;
    bool supports_object_arguments = false;
    bool supports_thinking = false;
    bool supports_enable_thinking = false;
    std::vector<std::string> reasoning_effort_levels;
    std::vector<std::string> reasoning_effort_rejected;
};

struct ChatMessageSpan {
    std::string role;
    size_t pos = 0;
    size_t len = 0;
};

struct ChatSessionConfig {
    std::vector<ChatMessage> messages;
    std::vector<ChatTool> tools;
    std::string tool_choice = "auto"; // "auto" | "required" | "none"
    std::vector<std::string> allowed_tools;
    bool parallel_tool_calls = false;
    bool add_generation_prompt = true;
    bool enable_thinking = true;
    std::string reasoning_format = "auto"; // "auto" | "none" | "deepseek" | "deepseek-legacy"
    std::string custom_template;
    std::map<std::string, std::string> chat_template_kwargs; // JSON-encoded values
    std::string grammar;
    std::string json_schema;
    bool use_jinja = true;
};

struct ParsedChatMessage {
    std::string role = "assistant";
    std::string content;
    std::string reasoning_content;
    std::vector<ChatToolCall> tool_calls;
};

struct ParsedChatDelta {
    std::string reasoning_content_delta;
    std::string content_delta;
    int32_t tool_call_index = -1;
    ChatToolCall tool_call_delta;
};

struct TokenLogprob {
    int32_t token = LLAMA_TOKEN_NULL;
    std::string piece_bytes;
    float logprob = 0.0f;
};

struct KvSeqBounds {
    int32_t seq_id = 0;
    int32_t pos_min = -1;
    int32_t pos_max = -1;
    bool empty = true;
};

struct PerfStats {
    double t_start_ms = 0.0;
    double t_load_ms = 0.0;
    double t_p_eval_ms = 0.0;
    double t_eval_ms = 0.0;
    int32_t n_p_eval = 0;
    int32_t n_eval = 0;
    int32_t n_reused = 0;
};

/// Parse a string KV cache quantization/type name (e.g. "f16", "q8_0") to ggml_type.
COVAS_API ggml_type parse_kv_cache_type(const std::string& name);

} // namespace covas
