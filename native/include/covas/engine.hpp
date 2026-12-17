#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "covas/context.hpp"
#include "covas/kv_cache.hpp"
#include "covas/kv_sizing.hpp"
#include "covas/metrics.hpp"
#include "covas/model.hpp"
#include "covas/prompt.hpp"
#include "covas/types.hpp"

namespace covas {

using DeltaCallback = std::function<void(const std::string& delta_json)>;

COVAS_API ChatSessionConfig chat_config_from_json(const std::string& request_json);

struct EngineConfig {
    std::string model_path;
    std::string model_alias;
    int32_t n_gpu_layers = -1;
    int32_t main_gpu = 0;
    int32_t split_mode = 1;
    std::string device; // empty = auto, "cpu" = CPU-only, or ggml device name (e.g. "Vulkan0")
    bool check_tensors = false;

    uint32_t n_ctx = 4096;
    uint32_t n_batch = 2048;
    uint32_t n_ubatch = 512;
    uint32_t gpu_yield_ms = 0;
    std::string vk_queue_priority; // "" / "default" | "low" (sets GGML_VK_QUEUE_PRIORITY before Vulkan init)
    uint32_t n_seq_max = 4;
    int32_t n_threads = 0;
    int32_t n_threads_batch = 0;
    int32_t flash_attn = -1;
    bool offload_kqv = true;
    bool kv_unified = true;
    bool swa_full = true;
    std::string type_k = "q8_0";
    std::string type_v = "q8_0";

    bool kv_cache_enabled = true;
    std::string kv_cache_mode = "auto";      // "auto" | "rerope" | "prefix"
    std::string kv_cache_storage = "ram";    // "ram" | "vram"
    std::optional<uint64_t> kv_cache_max_bytes; // nullopt = auto-size, 0 = unlimited
    double kv_cache_target_ctx_multiplier = 2.0;
    int32_t kv_cache_max_tokens_per_chunk = 256;
    bool kv_cache_checkpoints = true;
    int32_t kv_cache_max_slot_checkpoints = 8;
    bool kv_cache_prefix_snapshots = true;
    CachePruningConfig pruning;

    std::string chat_template;
    std::vector<TemplatePatch> chat_template_patches;
    std::vector<std::string> split_tokens;
    std::optional<float> default_temperature; // unset uses the model's sampling profile
    bool normalize_requested_temperature = true;
    int32_t default_max_tokens = 512;
    bool default_enable_thinking = true;
    std::string default_reasoning_effort;
    std::string default_reasoning_format = "auto";
    int32_t reasoning_budget_minimal = 64;
    int32_t reasoning_budget_low = 256;
    int32_t reasoning_budget_medium = 1024;
    int32_t reasoning_budget_high = 4096;
};

/// Complete native inference engine owning Model, Context, PromptPipeline,
/// KvCacheManager (ReRope / HybridReRope / Prefix), KvMemoryProfile, and Metrics.
/// Thread-safe via internal single-writer request lock.
class COVAS_API NativeEngine {
public:
    explicit NativeEngine(const EngineConfig& config);
    static std::shared_ptr<NativeEngine> from_json(const std::string& config_json);
    ~NativeEngine();

    NativeEngine(const NativeEngine&) = delete;
    NativeEngine& operator=(const NativeEngine&) = delete;

    /// Run a chat completion from OpenAI-style JSON request.
    /// Streams incremental JSON deltas via `on_delta` and telemetry via `on_event`.
    /// Returns the final completion JSON object (message, tool_calls, usage, finish_reason, timings).
    std::string chat_json(
        const std::string& request_json,
        const DeltaCallback& on_delta = nullptr,
        const EventCallback& on_event = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr
    );

    /// Run a raw text completion from OpenAI-style JSON request.
    std::string complete_json(
        const std::string& request_json,
        const DeltaCallback& on_delta = nullptr,
        const EventCallback& on_event = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr
    );

    std::string model_info_json() const;
    std::string profile_json() const;
    std::string kv_status_json() const;
    void kv_clear(std::optional<int32_t> seq_id = std::nullopt, const std::string& task_hash = "");
    std::string kv_prune_json(const std::string& prune_json = "{}");
    std::string metrics_json() const;
    void metrics_reset();
    std::string tokenize_json(const std::string& req_json) const;
    std::string detokenize_json(const std::string& req_json) const;

    const std::string& model_id() const noexcept { return model_id_; }
    std::shared_ptr<Model> model() const noexcept { return model_; }
    std::shared_ptr<Context> context() const noexcept { return ctx_; }
    const KvMemoryProfile& profile() const noexcept { return profile_; }

private:
    int32_t resolve_reasoning_budget(const std::string& effort, bool enable_thinking) const;
    void refresh_kv_snapshot_locked() const;

    EngineConfig config_;
    SamplerConfig thinking_defaults_;
    SamplerConfig non_thinking_defaults_;
    std::string model_id_;
    std::string filename_;
    std::shared_ptr<Model> model_;
    std::shared_ptr<Context> ctx_;
    std::unique_ptr<PromptPipeline> pipeline_;
    std::unique_ptr<IKvCacheManager> kv_;
    KvMemoryProfile profile_;
    MetricsCollector metrics_;
    mutable std::mutex engine_mu_;
    mutable std::mutex snapshot_mu_;
    mutable std::string last_kv_status_json_ = "{}";
};

} // namespace covas
