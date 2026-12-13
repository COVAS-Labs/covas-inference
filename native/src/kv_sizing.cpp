#include "covas/kv_sizing.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

#include "covas/backend.hpp"
#include "nlohmann/json.hpp"

#if defined(__unix__) || defined(__APPLE__)
#  include <unistd.h>
#endif

namespace covas {
namespace {

using json = nlohmann::json;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

const char* kProbeFillerSentences[] = {
    "Orbital telemetry confirms nominal thermal balance across port radiator manifolds.",
    "Long-range sensors detected an uncharted metallic asteroid belt near the fourth moon.",
    "Navigation computer updated hyperspace jump vectors for the upcoming departure window.",
    "Communications array received an encrypted relay packet from the regional outpost.",
    "Reactor output remains steady at eighty-four percent with minimal harmonic drift.",
    "Cargo manifest audit completed with zero discrepancies in refinery storage bays.",
    "Shield capacitor recharge rate stabilized after routing auxiliary power to systems.",
    "Docking controller cleared pad seven for inbound freighter traffic on vector north.",
    "Atmospheric entry guidance calibrated for high-gravity planetary approach profile.",
    "Life support scrubbers reported clean oxygen mixture and normal cabin pressure.",
    "Deep-space beacon signal locked at twelve light-years with strong carrier clarity.",
    "Fuel scoop intake closed automatically after reaching full main tank capacity.",
};

uint64_t read_available_ram_bytes() {
#if defined(__linux__)
    std::ifstream fh("/proc/meminfo");
    std::string line;
    while (std::getline(fh, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            uint64_t kb = 0;
            if (iss >> kb && kb > 0) {
                return kb * 1024ULL;
            }
        }
    }
#endif
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGE_SIZE)
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
#endif
    return 8ULL * kGiB;
}

uint64_t read_free_vram_bytes() {
    try {
        const auto info = get_backend_info();
        uint64_t best_dgpu = 0;
        uint64_t best_igpu = 0;
        for (const auto& d : info.devices) {
            if (d.type == "gpu" && d.memory_free > best_dgpu) {
                best_dgpu = d.memory_free;
            } else if (d.type == "igpu" && d.memory_free > best_igpu) {
                best_igpu = d.memory_free;
            }
        }
        return best_dgpu > 0 ? best_dgpu : best_igpu;
    } catch (...) {
        return 0;
    }
}

double partial_state_rel_l2(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t n_bytes = std::min(a.size(), b.size());
    constexpr size_t kStart = 256;
    if (n_bytes <= kStart + 4) {
        return 0.0;
    }
    const size_t n_floats = (n_bytes - kStart) / sizeof(float);
    const size_t step = std::max<size_t>(1, n_floats / 65536);
    double diff_sq = 0.0;
    double norm_sq = 0.0;
    for (size_t i = 0; i < n_floats; i += step) {
        float ai = 0.0f;
        float bi = 0.0f;
        std::memcpy(&ai, a.data() + kStart + i * sizeof(float), sizeof(float));
        std::memcpy(&bi, b.data() + kStart + i * sizeof(float), sizeof(float));
        if (std::isfinite(ai) && std::isfinite(bi) && std::fabs(ai) < 1e6f && std::fabs(bi) < 1e6f) {
            const double d = static_cast<double>(ai) - static_cast<double>(bi);
            diff_sq += d * d;
            norm_sq += static_cast<double>(ai) * static_cast<double>(ai);
        }
    }
    return std::sqrt(diff_sq) / (std::sqrt(norm_sq) + 1e-9);
}

int32_t safe_meta_int(const Model& model, const std::string& key) {
    try {
        const std::string raw = model.meta_value(key);
        return raw.empty() ? 0 : std::stoi(raw);
    } catch (...) {
        return 0;
    }
}

uint64_t round_up(uint64_t v, uint64_t step) {
    if (v == 0 || step == 0) {
        return v;
    }
    return ((v + step - 1) / step) * step;
}

} // namespace

std::pair<int32_t, std::map<int32_t, double>> probe_recurrent_decay(
    Context& ctx,
    const std::vector<int32_t>& distances,
    double decay_threshold
) {
    auto model = ctx.model();
    const int32_t n_ctx_seq = static_cast<int32_t>(ctx.n_ctx_seq());
    int32_t max_dist = 0;
    for (int32_t d : distances) {
        max_dist = std::max(max_dist, d);
    }
    const int32_t max_len = std::min(max_dist, std::max<int32_t>(128, n_ctx_seq - 128));
    std::vector<int32_t> valid_dists;
    for (int32_t d : distances) {
        if (d <= max_len) {
            valid_dists.push_back(d);
        }
    }
    if (valid_dists.empty() || valid_dists.back() < 64) {
        return {512, {}};
    }

    auto prefix = model->tokenize("System initialization context for decay probe.", true, true);
    auto pert_a = model->tokenize(
        "Status: Docked at Sol station, balance 754989 credits, fuel 8.0 tons, hull 99.",
        false,
        true
    );
    if (pert_a.size() > 32) {
        pert_a.resize(32);
    }
    auto pert_b = model->tokenize(
        "Alert: UnderAttack in Lave sector, balance 421900 credits, fuel 1.4 tons, hull 37.",
        false,
        true
    );
    if (pert_b.size() > pert_a.size()) {
        pert_b.resize(pert_a.size());
    }
    while (pert_b.size() < pert_a.size() && !pert_b.empty()) {
        pert_b.push_back(pert_b.back());
    }

    std::vector<int32_t> filler;
    filler.reserve(static_cast<size_t>(max_len) + 64);
    size_t sent_idx = 0;
    constexpr size_t kNumSent = sizeof(kProbeFillerSentences) / sizeof(kProbeFillerSentences[0]);
    while (static_cast<int32_t>(filler.size()) < max_len) {
        const std::string line =
            " [" + std::to_string(sent_idx + 1) + "] " + kProbeFillerSentences[sent_idx % kNumSent];
        auto toks = model->tokenize(line, false, true);
        filler.insert(filler.end(), toks.begin(), toks.end());
        ++sent_idx;
    }
    filler.resize(static_cast<size_t>(max_len));

    auto run_one = [&](const std::vector<int32_t>& pert) -> std::map<int32_t, std::vector<uint8_t>> {
        ctx.kv_clear(false);
        std::vector<int32_t> head = prefix;
        head.insert(head.end(), pert.begin(), pert.end());
        int32_t pos = 0;
        if (ctx.decode_tokens(head, pos, 0, false) != 0) {
            return {};
        }
        pos += static_cast<int32_t>(head.size());
        std::map<int32_t, std::vector<uint8_t>> snaps;
        int32_t prev_d = 0;
        for (int32_t d : valid_dists) {
            if (d > prev_d) {
                std::vector<int32_t> slice(filler.begin() + prev_d, filler.begin() + d);
                if (ctx.decode_tokens(slice, pos, 0, false) != 0) {
                    return {};
                }
                pos += d - prev_d;
                prev_d = d;
            }
            snaps[d] = ctx.state_seq_get_bytes(0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
        return snaps;
    };

    const auto snaps_a = run_one(pert_a);
    const auto snaps_b = run_one(pert_b);
    ctx.kv_clear(false);

    int32_t chosen = 512;
    std::map<int32_t, double> curve;
    if (!snaps_a.empty() && !snaps_b.empty() && snaps_a.count(0) && snaps_b.count(0)) {
        const double d0 = std::max(partial_state_rel_l2(snaps_a.at(0), snaps_b.at(0)), 1e-9);
        int32_t picked = -1;
        for (int32_t d : valid_dists) {
            const double rel = partial_state_rel_l2(snaps_a.at(d), snaps_b.at(d));
            const double norm = std::round((rel / d0) * 10000.0) / 10000.0;
            curve[d] = norm;
            if (picked < 0 && d >= 128 && norm <= decay_threshold) {
                picked = d;
            }
        }
        chosen = picked >= 0 ? picked : std::min<int32_t>(512, valid_dists.back());
    }
    return {chosen, curve};
}

KvMemoryProfile probe_kv_memory_profile(
    Context& ctx,
    const std::string& type_k,
    const std::string& type_v,
    bool probe_decay,
    double decay_threshold
) {
    auto model = ctx.model();
    const ModelInfo info = model->info();

    KvMemoryProfile prof;
    prof.n_ctx = ctx.n_ctx();
    prof.is_hybrid = info.is_hybrid;
    prof.is_recurrent = info.is_recurrent;
    prof.n_swa = info.n_swa;
    prof.swa_full = ctx.swa_full();
    prof.memory_can_shift = ctx.memory_can_shift();
    prof.architecture = model->meta_value("general.architecture");
    prof.description = info.description;
    prof.n_params = info.n_params;
    prof.weights_bytes = info.size_bytes;
    prof.n_layer = info.n_layer;
    prof.n_embd = info.n_embd;
    prof.n_head = info.n_head;
    prof.n_head_kv = info.n_head_kv;
    prof.n_ctx_train = info.n_ctx_train;
    prof.type_k = type_k;
    prof.type_v = type_v;

    if (!prof.architecture.empty()) {
        prof.expert_count = safe_meta_int(*model, prof.architecture + ".expert_count");
        prof.expert_used_count = safe_meta_int(*model, prof.architecture + ".expert_used_count");
    }
    if (prof.expert_count > 1 && prof.expert_used_count > 0 && prof.expert_used_count < prof.expert_count) {
        const double ratio = std::min(
            1.0,
            (static_cast<double>(prof.expert_used_count) / static_cast<double>(prof.expert_count)) * 0.85 + 0.15
        );
        prof.n_params_active = static_cast<uint64_t>(std::llround(static_cast<double>(prof.n_params) * ratio));
        prof.active_weights_bytes = static_cast<uint64_t>(std::llround(static_cast<double>(prof.weights_bytes) * ratio));
    } else {
        prof.n_params_active = prof.n_params;
        prof.active_weights_bytes = prof.weights_bytes;
    }
    prof.flops_per_token = 2ULL * prof.n_params_active;

    if (prof.memory_can_shift && !prof.is_recurrent && !prof.is_hybrid) {
        prof.recommended_kv_mode = "rerope";
    } else if (prof.memory_can_shift && prof.is_hybrid && !prof.is_recurrent) {
        prof.recommended_kv_mode = "hybrid_rerope";
    } else {
        prof.recommended_kv_mode = "prefix";
    }

    const int32_t bos = info.bos_token >= 0 ? info.bos_token : 1;
    ctx.kv_clear(false);
    try {
        ctx.decode_tokens({bos}, 0, 0, false);
        if (prof.is_hybrid) {
            const uint64_t s1 = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY);
            prof.recr_checkpoint_bytes = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            ctx.decode_tokens({bos}, 1, 0, false);
            const uint64_t s2 = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY);
            prof.attn_bytes_per_token = s2 > s1 ? static_cast<double>(s2 - s1) : 0.0;
            prof.state_header_bytes = s1 > static_cast<uint64_t>(prof.attn_bytes_per_token)
                ? (s1 - static_cast<uint64_t>(prof.attn_bytes_per_token))
                : 0;
        } else if (prof.is_recurrent) {
            prof.recr_checkpoint_bytes = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        } else {
            const uint64_t s1 = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (prof.n_swa > 0 && !prof.swa_full) {
                prof.recr_checkpoint_bytes = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
            ctx.decode_tokens({bos}, 1, 0, false);
            const uint64_t s2 = ctx.state_seq_get_size(0, LLAMA_STATE_SEQ_FLAGS_NONE);
            prof.attn_bytes_per_token = s2 > s1 ? static_cast<double>(s2 - s1) : 0.0;
            prof.state_header_bytes = s1 > static_cast<uint64_t>(prof.attn_bytes_per_token)
                ? (s1 - static_cast<uint64_t>(prof.attn_bytes_per_token))
                : 0;
        }
    } catch (...) {
        ctx.kv_clear(false);
        throw;
    }
    ctx.kv_clear(false);

    if (probe_decay && prof.is_hybrid && !prof.is_recurrent) {
        auto [win, curve] = probe_recurrent_decay(ctx, {0, 64, 128, 256, 512, 1024}, decay_threshold);
        prof.replay_window = win;
        prof.decay_curve = std::move(curve);
    }

    return prof;
}

KvCacheSizingRecommendation recommend_kv_cache_bytes(
    Context& ctx,
    const std::string& storage,
    double target_ctx_multiplier,
    int32_t expected_active_tasks,
    int32_t checkpoints_per_task,
    const KvMemoryProfile* precomputed_profile
) {
    return size_kv_cache(precomputed_profile ? *precomputed_profile : probe_kv_memory_profile(ctx),
                         storage, target_ctx_multiplier, expected_active_tasks, checkpoints_per_task);
}

KvCacheSizingRecommendation size_kv_cache(
    const KvMemoryProfile& profile, const std::string& storage, double target_ctx_multiplier,
    int32_t expected_active_tasks, int32_t checkpoints_per_task,
    std::optional<uint64_t> available_ram_bytes, std::optional<uint64_t> free_vram_bytes
) {
    KvCacheSizingRecommendation rec;
    rec.storage = storage;
    rec.profile = profile;

    const double mult = std::max(0.25, target_ctx_multiplier);
    rec.target_tokens = std::max<uint32_t>(
        512u, static_cast<uint32_t>(std::llround(static_cast<double>(rec.profile.n_ctx) * mult))
    );
    rec.attn_budget_bytes = static_cast<uint64_t>(
        std::llround(static_cast<double>(rec.target_tokens) * rec.profile.attn_bytes_per_token)
    );
    rec.recr_budget_bytes = rec.profile.recr_checkpoint_bytes > 0
        ? rec.profile.recr_checkpoint_bytes *
              static_cast<uint64_t>(std::max(1, checkpoints_per_task)) *
              static_cast<uint64_t>(std::max(1, expected_active_tasks))
        : 0ULL;

    const uint64_t raw_bytes = rec.attn_budget_bytes + rec.recr_budget_bytes;
    const uint64_t min_bytes = uint64_t{64} * kMiB;
    const uint64_t step = raw_bytes >= uint64_t{128} * kMiB ? (uint64_t{64} * kMiB) : (uint64_t{16} * kMiB);
    rec.recommended_bytes = std::max<uint64_t>(min_bytes, round_up(raw_bytes, step));

    if (storage == "vram") {
        const uint64_t free_vram = free_vram_bytes ? *free_vram_bytes : read_free_vram_bytes();
        const uint64_t headroom = uint64_t{512} * kMiB;
        if (free_vram > 0) {
            const uint64_t usable = free_vram > headroom ? (free_vram - headroom) : uint64_t{0};
            rec.cap_bytes = std::max<uint64_t>(
                min_bytes, ((usable / uint64_t{2}) / (uint64_t{16} * kMiB)) * (uint64_t{16} * kMiB)
            );
        } else {
            rec.cap_bytes = std::max<uint64_t>(
                min_bytes, std::min<uint64_t>(rec.recommended_bytes, uint64_t{512} * kMiB)
            );
        }
        if (rec.recommended_bytes > rec.cap_bytes) {
            rec.recommended_bytes = rec.cap_bytes;
            rec.capped = true;
            rec.cap_reason = "capped to preserve VRAM headroom";
        }
    } else {
        const uint64_t avail_ram = available_ram_bytes ? *available_ram_bytes : read_available_ram_bytes();
        const uint64_t max_cap = std::min<uint64_t>(uint64_t{8} * kGiB, avail_ram / uint64_t{4});
        rec.cap_bytes = std::max<uint64_t>(
            min_bytes, (max_cap / (uint64_t{64} * kMiB)) * (uint64_t{64} * kMiB)
        );
        if (rec.recommended_bytes > rec.cap_bytes) {
            rec.recommended_bytes = rec.cap_bytes;
            rec.capped = true;
            rec.cap_reason = "capped to host RAM fraction";
        }
    }

    return rec;
}

std::string kv_memory_profile_to_json(
    const KvMemoryProfile& profile,
    const std::string& filename
) {
    json curve = json::object();
    for (const auto& [k, v] : profile.decay_curve) {
        curve[std::to_string(k)] = v;
    }
    json j = {
        {"architecture", profile.architecture},
        {"description", profile.description},
        {"n_params", profile.n_params},
        {"n_params_active", profile.n_params_active},
        {"weights_bytes", profile.weights_bytes},
        {"active_weights_bytes", profile.active_weights_bytes},
        {"flops_per_token", profile.flops_per_token},
        {"n_layer", profile.n_layer},
        {"n_embd", profile.n_embd},
        {"n_head", profile.n_head},
        {"n_head_kv", profile.n_head_kv},
        {"n_ctx_train", profile.n_ctx_train},
        {"expert_count", profile.expert_count},
        {"expert_used_count", profile.expert_used_count},
        {"is_hybrid", profile.is_hybrid},
        {"is_recurrent", profile.is_recurrent},
        {"n_swa", profile.n_swa},
        {"swa_full", profile.swa_full},
        {"memory_can_shift", profile.memory_can_shift},
        {"recommended_kv_mode", profile.recommended_kv_mode},
        {"type_k", profile.type_k},
        {"type_v", profile.type_v},
        {"attn_bytes_per_token", std::round(profile.attn_bytes_per_token * 100.0) / 100.0},
        {"state_header_bytes", profile.state_header_bytes},
        {"recr_checkpoint_bytes", profile.recr_checkpoint_bytes},
        {"replay_window", profile.replay_window.has_value() ? json(*profile.replay_window) : json(nullptr)},
        {"decay_curve", curve},
    };
    if (!filename.empty()) {
        j["filename"] = filename;
    }
    return j.dump(2);
}

} // namespace covas
