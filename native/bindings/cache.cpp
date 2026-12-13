#include <algorithm>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "covas/engine.hpp"

namespace nb = nanobind;
using namespace covas;
using namespace nb::literals;

namespace {
nb::object loads(const std::string& data) {
    return nb::module_::import_("json").attr("loads")(data);
}
} // namespace

void bind_cache(nb::module_& m) {
    m.def("task_message_hash", &task_message_hash, "role"_a, "content"_a);
    nb::class_<PromptSegment>(m, "PromptSegment")
        .def(nb::init<std::string, std::string, std::string, std::vector<int32_t>, std::string, bool, bool>(),
             "name"_a, "role"_a, "text"_a, "tokens"_a, "content_hash"_a = "",
             "cacheable"_a = true, "pinned"_a = false)
        .def_ro("name", &PromptSegment::name)
        .def_ro("role", &PromptSegment::role)
        .def_ro("text", &PromptSegment::text)
        .def_ro("tokens", &PromptSegment::tokens)
        .def_ro("content_hash", &PromptSegment::content_hash)
        .def_ro("cacheable", &PromptSegment::cacheable)
        .def_ro("pinned", &PromptSegment::pinned);

    nb::class_<CompiledPrompt>(m, "CompiledPrompt")
        .def(nb::init<std::string, std::vector<int32_t>, std::string, std::vector<PromptSegment>>(),
             "formatted_text"_a, "tokens"_a, "task_hash"_a = "", "segments"_a = std::vector<PromptSegment>{})
        .def_ro("formatted_text", &CompiledPrompt::formatted_text)
        .def_ro("tokens", &CompiledPrompt::tokens)
        .def_ro("task_hash", &CompiledPrompt::task_hash)
        .def_ro("segments", &CompiledPrompt::segments)
        .def_ro("chat_session", &CompiledPrompt::chat_session)
        .def_ro("mode", &CompiledPrompt::mode)
        .def_ro("template_name", &CompiledPrompt::template_name)
        .def_ro("format_name", &CompiledPrompt::format_name)
        .def_ro("supports_thinking", &CompiledPrompt::supports_thinking);

    nb::class_<PromptPipeline>(m, "PromptPipeline")
        .def(nb::init<std::shared_ptr<Model>, std::string>(), "model"_a, "default_chat_template"_a = "")
        .def("compile_chat", &PromptPipeline::compile_chat, "config"_a)
        .def("compile_text", &PromptPipeline::compile_text, "prompt"_a, "add_special"_a = true);
    m.def("chat_config_from_json", &chat_config_from_json);

    nb::class_<CachePruningConfig>(m, "CachePruningConfig")
        .def("__init__", [](CachePruningConfig* self, int64_t bytes, int64_t entries, double ratio,
                            double recency, double frequency, double seconds, int32_t requests,
                            double min_age, bool pin) {
            if (bytes < 0 || entries < 0) throw nb::value_error("max_bytes and max_entries must be >= 0");
            if (!(ratio > 0 && ratio <= 1)) throw nb::value_error("target_ratio must be in (0, 1]");
            if (recency < 0 || frequency < 0 || seconds < 0 || requests < 0 || min_age < 0)
                throw nb::value_error("weights and intervals must be >= 0");
            if (recency == 0 && frequency == 0) throw nb::value_error("weights cannot both be 0");
            new (self) CachePruningConfig{uint64_t(bytes), uint64_t(entries), ratio, recency,
                                          frequency, seconds, requests, min_age, pin};
        }, "max_bytes"_a = 0, "max_entries"_a = 0, "target_ratio"_a = 0.95,
           "recency_weight"_a = 1., "frequency_weight"_a = 0.5,
           "recency_half_life_seconds"_a = 300., "recency_half_life_requests"_a = 32,
           "min_age_seconds"_a = 0., "pin_task_root"_a = false)
        .def_ro("max_bytes", &CachePruningConfig::max_bytes)
        .def_ro("max_entries", &CachePruningConfig::max_entries)
        .def_ro("target_ratio", &CachePruningConfig::target_ratio)
        .def_ro("recency_weight", &CachePruningConfig::recency_weight)
        .def_ro("frequency_weight", &CachePruningConfig::frequency_weight)
        .def_ro("recency_half_life_seconds", &CachePruningConfig::recency_half_life_seconds)
        .def_ro("recency_half_life_requests", &CachePruningConfig::recency_half_life_requests);
    nb::class_<SegmentCacheEvent>(m, "SegmentCacheEvent")
        .def_ro("index", &SegmentCacheEvent::index)
        .def_ro("name", &SegmentCacheEvent::name)
        .def_ro("role", &SegmentCacheEvent::role)
        .def_ro("msg_hash", &SegmentCacheEvent::msg_hash)
        .def_ro("start_pos", &SegmentCacheEvent::start_pos)
        .def_ro("end_pos", &SegmentCacheEvent::end_pos)
        .def_ro("n_tokens", &SegmentCacheEvent::n_tokens)
        .def_ro("status", &SegmentCacheEvent::status)
        .def_ro("rerope_shift", &SegmentCacheEvent::rerope_shift)
        .def_ro("cached_base_pos", &SegmentCacheEvent::cached_base_pos)
        .def_ro("reuse_count", &SegmentCacheEvent::reuse_count)
        .def_ro("kv_bytes", &SegmentCacheEvent::kv_bytes)
        .def_ro("restore_ms", &SegmentCacheEvent::restore_ms)
        .def_ro("first_inserted_at", &SegmentCacheEvent::first_inserted_at)
        .def_ro("last_used_at", &SegmentCacheEvent::last_used_at);
    nb::class_<PrefillResult>(m, "PrefillResult")
        .def_ro("seq_id", &PrefillResult::seq_id)
        .def_ro("prompt_tokens", &PrefillResult::prompt_tokens)
        .def_ro("cached_tokens", &PrefillResult::cached_tokens)
        .def_ro("decoded_tokens", &PrefillResult::decoded_tokens)
        .def_ro("task_hash", &PrefillResult::task_hash)
        .def_ro("mode", &PrefillResult::mode)
        .def_ro("cache_enabled", &PrefillResult::cache_enabled)
        .def_ro("cache_hits", &PrefillResult::cache_hits)
        .def_ro("cache_misses", &PrefillResult::cache_misses)
        .def_ro("aborted", &PrefillResult::aborted)
        .def_ro("segments", &PrefillResult::segments)
        .def_ro("prefill_total_ms", &PrefillResult::prefill_total_ms)
        .def_ro("prefill_decode_ms", &PrefillResult::prefill_decode_ms)
        .def_ro("cache_restore_ms", &PrefillResult::cache_restore_ms)
        .def_ro("cache_rerope_ms", &PrefillResult::cache_rerope_ms);
    nb::class_<FinalizeResult>(m, "FinalizeResult")
        .def_ro("stored_entries", &FinalizeResult::stored_entries)
        .def_ro("stored_bytes", &FinalizeResult::stored_bytes)
        .def_ro("task_entry_count", &FinalizeResult::task_entry_count)
        .def_ro("task_total_bytes", &FinalizeResult::task_total_bytes)
        .def_ro("evicted_entries", &FinalizeResult::evicted_entries)
        .def_ro("evicted_bytes", &FinalizeResult::evicted_bytes)
        .def_ro("cache_total_entries", &FinalizeResult::cache_total_entries)
        .def_ro("cache_total_bytes", &FinalizeResult::cache_total_bytes)
        .def_ro("cache_pressure", &FinalizeResult::cache_pressure)
        .def_ro("cache_store_ms", &FinalizeResult::cache_store_ms)
        .def_ro("cache_serialize_ms", &FinalizeResult::cache_serialize_ms)
        .def_ro("cache_prune_ms", &FinalizeResult::cache_prune_ms);
    nb::class_<PruneResult>(m, "PruneResult")
        .def_ro("evicted_entries", &PruneResult::evicted_entries)
        .def_ro("evicted_bytes", &PruneResult::evicted_bytes)
        .def_ro("evicted_ids", &PruneResult::evicted_ids)
        .def_ro("evicted_hashes", &PruneResult::evicted_hashes)
        .def_ro("remaining_entries", &PruneResult::remaining_entries)
        .def_ro("remaining_bytes", &PruneResult::remaining_bytes)
        .def_ro("pressure_before", &PruneResult::pressure_before)
        .def_ro("pressure_after", &PruneResult::pressure_after)
        .def_ro("prune_ms", &PruneResult::prune_ms);

    nb::class_<IKvCacheManager>(m, "KvCacheManager")
        .def("prefill", [](IKvCacheManager& kv, const CompiledPrompt& prompt, int32_t seq, bool cache) {
            size_t pos = 0;
            for (const auto& seg : prompt.segments) {
                if (pos + seg.tokens.size() > prompt.tokens.size() ||
                    !std::equal(seg.tokens.begin(), seg.tokens.end(), prompt.tokens.begin() + pos))
                    throw nb::value_error("prompt segments do not match tokens");
                pos += seg.tokens.size();
            }
            if (!prompt.segments.empty() && pos != prompt.tokens.size())
                throw nb::value_error("prompt segments do not cover all tokens");
            return kv.prefill(prompt, seq, cache);
        }, "prompt"_a, "seq_id"_a = 0, "use_cache"_a = true)
        .def("finalize_request", [](IKvCacheManager& kv, const PrefillResult& result) {
            return kv.finalize_request(result);
        })
        .def("commit_tokens", &IKvCacheManager::commit_tokens, "seq_id"_a, "new_tokens"_a)
        .def("clear", &IKvCacheManager::clear, "seq_id"_a = nb::none(), "task_hash"_a = "")
        .def("prune", &IKvCacheManager::prune, "target_bytes"_a = nb::none(),
             "max_entries"_a = nb::none(), "task_hash"_a = "", "include_pinned"_a = false)
        .def("stats", [](const IKvCacheManager& kv) { return loads(kv.stats_json()); });
    nb::class_<ChunkKvCacheManager, IKvCacheManager>(m, "ChunkKvCacheManager")
        .def("move_block", &ChunkKvCacheManager::move_block, "task_hash"_a, "msg_hash"_a,
             "storage"_a, "staging_seq_id"_a = -1);
    nb::class_<ReRopeKvCacheManager, ChunkKvCacheManager>(m, "ReRopeKvCacheManager")
        .def(nb::init<std::shared_ptr<Context>, CachePruningConfig, int32_t, std::string>(),
             "ctx"_a, "pruning"_a = CachePruningConfig{}, "max_tokens_per_chunk"_a = 256,
             "storage"_a = "ram");
    nb::class_<HybridReRopeKvCacheManager, ChunkKvCacheManager>(m, "HybridReRopeKvCacheManager")
        .def(nb::init<std::shared_ptr<Context>, CachePruningConfig, int32_t, std::string,
                      std::optional<int32_t>, std::map<int32_t, double>, double, int32_t>(),
             "ctx"_a, "pruning"_a = CachePruningConfig{}, "max_tokens_per_chunk"_a = 256,
             "storage"_a = "ram", "replay_window"_a = nb::none(),
             "probe_curve"_a = std::map<int32_t, double>{}, "decay_threshold"_a = 0.20,
             "max_recr_checkpoints_per_task"_a = 8)
        .def_prop_ro("replay_window", &HybridReRopeKvCacheManager::replay_window);
    nb::class_<PrefixKvCacheManager, IKvCacheManager>(m, "PrefixKvCacheManager")
        .def(nb::init<std::shared_ptr<Context>, CachePruningConfig, std::string, bool, int32_t, bool>(),
             "ctx"_a, "pruning"_a = CachePruningConfig{}, "storage"_a = "ram",
             "enable_checkpoints"_a = true, "max_slot_checkpoints"_a = 8, "enable_prefix_snapshots"_a = true)
        .def("move_snapshot", &PrefixKvCacheManager::move_snapshot, "prefix_hash"_a, "storage"_a,
             "staging_seq_id"_a = -1);

    nb::class_<KvMemoryProfile>(m, "KvMemoryProfile")
        .def(nb::init<double, uint64_t, uint32_t, bool, bool, int32_t, bool>(),
             "attn_bytes_per_token"_a = 0., "recr_checkpoint_bytes"_a = 0, "n_ctx"_a = 4096,
             "is_hybrid"_a = false, "is_recurrent"_a = false, "n_swa"_a = 0, "swa_full"_a = true)
        .def("to_dict", [](const KvMemoryProfile& p) { return loads(kv_memory_profile_to_json(p)); })
        .def_static("from_dict", [](nb::dict data, uint32_t n_ctx) {
            nb::object obj = nb::cast(KvMemoryProfile{});
            auto& profile = nb::cast<KvMemoryProfile&>(obj);
            profile.n_ctx = n_ctx;
            for (auto [key, val] : data) {
                const auto k = nb::cast<std::string>(key);
                if (k == "decay_curve") {
                    std::map<int32_t, double> curve;
                    for (auto [dist, value] : nb::cast<nb::dict>(val))
                        curve[std::stoi(nb::cast<std::string>(nb::str(dist)))] = nb::cast<double>(value);
                    profile.decay_curve = std::move(curve);
                } else if (!k.empty() && k.front() != '_' && nb::hasattr(obj, k.c_str()) &&
                           !PyCallable_Check(obj.attr(k.c_str()).ptr())) {
                    obj.attr(k.c_str()) = val;
                }
            }
            return obj;
        }, "data"_a, "n_ctx"_a = 16384)
        .def_rw("attn_bytes_per_token", &KvMemoryProfile::attn_bytes_per_token)
        .def_rw("recr_checkpoint_bytes", &KvMemoryProfile::recr_checkpoint_bytes)
        .def_rw("n_ctx", &KvMemoryProfile::n_ctx)
        .def_rw("is_hybrid", &KvMemoryProfile::is_hybrid)
        .def_rw("is_recurrent", &KvMemoryProfile::is_recurrent)
        .def_rw("n_swa", &KvMemoryProfile::n_swa)
        .def_rw("swa_full", &KvMemoryProfile::swa_full)
        .def_rw("replay_window", &KvMemoryProfile::replay_window)
        .def_rw("decay_curve", &KvMemoryProfile::decay_curve)
        .def_rw("architecture", &KvMemoryProfile::architecture)
        .def_rw("description", &KvMemoryProfile::description)
        .def_rw("n_params", &KvMemoryProfile::n_params)
        .def_rw("n_params_active", &KvMemoryProfile::n_params_active)
        .def_rw("weights_bytes", &KvMemoryProfile::weights_bytes)
        .def_rw("active_weights_bytes", &KvMemoryProfile::active_weights_bytes)
        .def_rw("flops_per_token", &KvMemoryProfile::flops_per_token)
        .def_rw("n_layer", &KvMemoryProfile::n_layer)
        .def_rw("n_embd", &KvMemoryProfile::n_embd)
        .def_rw("n_head", &KvMemoryProfile::n_head)
        .def_rw("n_head_kv", &KvMemoryProfile::n_head_kv)
        .def_rw("n_ctx_train", &KvMemoryProfile::n_ctx_train)
        .def_rw("expert_count", &KvMemoryProfile::expert_count)
        .def_rw("expert_used_count", &KvMemoryProfile::expert_used_count)
        .def_rw("type_k", &KvMemoryProfile::type_k)
        .def_rw("type_v", &KvMemoryProfile::type_v)
        .def_rw("memory_can_shift", &KvMemoryProfile::memory_can_shift)
        .def_rw("recommended_kv_mode", &KvMemoryProfile::recommended_kv_mode)
        .def_rw("state_header_bytes", &KvMemoryProfile::state_header_bytes);
    nb::class_<KvCacheSizingRecommendation>(m, "KvCacheSizingRecommendation")
        .def_ro("recommended_bytes", &KvCacheSizingRecommendation::recommended_bytes)
        .def_ro("profile", &KvCacheSizingRecommendation::profile)
        .def_ro("storage", &KvCacheSizingRecommendation::storage)
        .def_ro("target_tokens", &KvCacheSizingRecommendation::target_tokens)
        .def_ro("attn_budget_bytes", &KvCacheSizingRecommendation::attn_budget_bytes)
        .def_ro("recr_budget_bytes", &KvCacheSizingRecommendation::recr_budget_bytes)
        .def_ro("cap_bytes", &KvCacheSizingRecommendation::cap_bytes)
        .def_ro("capped", &KvCacheSizingRecommendation::capped)
        .def_ro("cap_reason", &KvCacheSizingRecommendation::cap_reason);

    m.def("probe_kv_memory_profile", &probe_kv_memory_profile, "ctx"_a, "type_k"_a = "q8_0",
          "type_v"_a = "q8_0", "probe_decay"_a = false, "decay_threshold"_a = 0.20);
    m.def("probe_recurrent_decay", &probe_recurrent_decay, "ctx"_a,
          "distances"_a = std::vector<int32_t>{0, 64, 128, 256, 512, 1024}, "decay_threshold"_a = 0.20);
    m.def("recommend_kv_cache_bytes", [](Context* ctx, const std::string& storage, double mult,
              int32_t tasks, int32_t checkpoints, const KvMemoryProfile* profile,
              std::optional<uint64_t> ram, std::optional<uint64_t> vram) {
        if (!ctx && !profile) throw nb::value_error("ctx or profile is required");
        return size_kv_cache(profile ? *profile : probe_kv_memory_profile(*ctx),
                             storage, mult, tasks, checkpoints, ram, vram);
    }, "ctx"_a.none(), "storage"_a = "ram", "target_ctx_multiplier"_a = 2.,
       "expected_active_tasks"_a = 3, "checkpoints_per_task"_a = 8, "profile"_a = nb::none(),
       "available_ram_bytes"_a = nb::none(), "free_vram_bytes"_a = nb::none());
}
