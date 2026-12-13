#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "covas/context.hpp"
#include "covas/types.hpp"

namespace covas {

struct KvMemoryProfile {
    double attn_bytes_per_token = 0.0;
    uint64_t recr_checkpoint_bytes = 0;
    uint32_t n_ctx = 4096;
    bool is_hybrid = false;
    bool is_recurrent = false;
    int32_t n_swa = 0;
    bool swa_full = true;
    std::optional<int32_t> replay_window;
    std::map<int32_t, double> decay_curve;

    std::string architecture;
    std::string description;
    uint64_t n_params = 0;
    uint64_t n_params_active = 0;
    uint64_t weights_bytes = 0;
    uint64_t active_weights_bytes = 0;
    uint64_t flops_per_token = 0;
    int32_t n_layer = 0;
    int32_t n_embd = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t n_ctx_train = 0;
    int32_t expert_count = 0;
    int32_t expert_used_count = 0;
    std::string type_k = "q8_0";
    std::string type_v = "q8_0";
    bool memory_can_shift = true;
    std::string recommended_kv_mode = "rerope";
    uint64_t state_header_bytes = 0;
};

struct KvCacheSizingRecommendation {
    uint64_t recommended_bytes = 0;
    KvMemoryProfile profile;
    std::string storage = "ram";
    uint32_t target_tokens = 0;
    uint64_t attn_budget_bytes = 0;
    uint64_t recr_budget_bytes = 0;
    uint64_t cap_bytes = 0;
    bool capped = false;
    std::string cap_reason;
};

COVAS_API std::pair<int32_t, std::map<int32_t, double>> probe_recurrent_decay(
    Context& ctx,
    const std::vector<int32_t>& distances = {0, 64, 128, 256, 512, 1024},
    double decay_threshold = 0.20
);

COVAS_API KvMemoryProfile probe_kv_memory_profile(
    Context& ctx,
    const std::string& type_k = "q8_0",
    const std::string& type_v = "q8_0",
    bool probe_decay = false,
    double decay_threshold = 0.20
);

COVAS_API KvCacheSizingRecommendation recommend_kv_cache_bytes(
    Context& ctx,
    const std::string& storage = "ram",
    double target_ctx_multiplier = 2.0,
    int32_t expected_active_tasks = 3,
    int32_t checkpoints_per_task = 8,
    const KvMemoryProfile* precomputed_profile = nullptr
);

COVAS_API KvCacheSizingRecommendation size_kv_cache(
    const KvMemoryProfile& profile,
    const std::string& storage,
    double target_ctx_multiplier,
    int32_t expected_active_tasks,
    int32_t checkpoints_per_task,
    std::optional<uint64_t> available_ram_bytes = {},
    std::optional<uint64_t> free_vram_bytes = {}
);

COVAS_API std::string kv_memory_profile_to_json(
    const KvMemoryProfile& profile,
    const std::string& filename = ""
);

} // namespace covas
