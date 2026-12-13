#include "covas/kv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <tuple>

#include "covas/kv_sizing.hpp"
#include "covas/sha256.hpp"
#include "nlohmann/json.hpp"

namespace covas {
namespace {

using json = nlohmann::json;
using steady_clock_t = std::chrono::steady_clock;
using system_clock_t = std::chrono::system_clock;

double now_wall_s() {
    return std::chrono::duration<double>(system_clock_t::now().time_since_epoch()).count();
}

double now_mono_s() {
    return std::chrono::duration<double>(steady_clock_t::now().time_since_epoch()).count();
}

double elapsed_ms(steady_clock_t::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock_t::now() - t0).count();
}

} // namespace

HybridReRopeKvCacheManager::HybridReRopeKvCacheManager(
    std::shared_ptr<Context> ctx,
    CachePruningConfig pruning,
    int32_t max_tokens_per_chunk,
    std::string storage,
    std::optional<int32_t> replay_window,
    std::map<int32_t, double> probe_curve,
    double decay_threshold,
    int32_t /*max_recr_checkpoints_per_task*/
)
    : ChunkKvCacheManager(std::move(ctx), pruning, max_tokens_per_chunk, std::move(storage), true),
      decay_threshold_(decay_threshold) {
    replay_window_ = replay_window;
    probe_curve_ = std::move(probe_curve);
}

int32_t HybridReRopeKvCacheManager::replay_window() {
    if (!replay_window_.has_value()) {
        auto [win, curve] = probe_recurrent_decay(*ctx_, {0, 64, 128, 256, 512, 1024}, decay_threshold_);
        replay_window_ = win;
        probe_curve_ = std::move(curve);
    }
    return *replay_window_;
}

void HybridReRopeKvCacheManager::restore_shifted_recr(
    int32_t seq_id,
    int32_t staging_seq,
    const Entry& ckpt,
    int32_t target_pos_end
) {
    const int32_t delta = target_pos_end - ckpt.base_pos;
    if (delta == 0) {
        ctx_->state_seq_load_blob(seq_id, *ckpt.blob, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        return;
    }
    ctx_->kv_seq_rm(staging_seq, -1, -1);
    ctx_->state_seq_load_blob(staging_seq, *ckpt.blob, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    ctx_->kv_seq_add(staging_seq, -1, -1, delta);
    auto shifted = ctx_->state_seq_save_blob(staging_seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
    ctx_->kv_seq_rm(staging_seq, -1, -1);
    try {
        ctx_->state_seq_load_blob(seq_id, *shifted, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    } catch (...) {
        shifted->release();
        throw;
    }
    shifted->release();
}

PrefillResult HybridReRopeKvCacheManager::prefill(
    const CompiledPrompt& prompt,
    int32_t seq_id,
    bool use_cache,
    const std::atomic<bool>* cancel_flag,
    const EventCallback& on_event
) {
    const auto t_start = steady_clock_t::now();
    const auto& tokens = prompt.tokens;
    const int32_t n_total = static_cast<int32_t>(tokens.size());
    const std::string task_hash = !prompt.task_hash.empty()
        ? prompt.task_hash
        : hash_message("fallback", prompt.formatted_text);
    const std::string task_tag = task_hash.substr(0, std::min<size_t>(12, task_hash.size()));

    PrefillResult res;
    res.seq_id = seq_id;
    res.prompt_tokens = n_total;
    res.task_hash = task_hash;
    res.mode = "hybrid_rerope";
    res.cache_enabled = use_cache;

    if (n_total == 0) {
        return res;
    }
    const int32_t max_ctx = static_cast<int32_t>(ctx_->n_ctx_seq());
    if (n_total > max_ctx) {
        throw std::invalid_argument(
            "Prompt length (" + std::to_string(n_total) + " tokens) exceeds context size (" +
            std::to_string(max_ctx) + " tokens). Increase Context Size in Setup."
        );
    }

    ctx_->kv_clear(false);
    if (!use_cache) {
        double dec_ms = 0.0;
        const int32_t rc = decode_chunked(
            tokens, 0, seq_id, true, cancel_flag, dec_ms, on_event, task_tag, 0, n_total
        );
        if (rc == 1) {
            throw std::runtime_error(
                "Context KV cache full while prefilling " + std::to_string(n_total) +
                " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
            );
        }
        res.decoded_tokens = rc == 0 ? n_total : 0;
        res.aborted = (rc == 2);
        res.prefill_decode_ms = dec_ms;
        res.prefill_total_ms = elapsed_ms(t_start);
        if (on_event) {
            on_event(json{
                {"type", "pp_done"},
                {"task_hash", task_hash},
                {"decoded_tokens", res.decoded_tokens},
                {"total_ms", std::round(res.prefill_total_ms * 100.0) / 100.0},
            }.dump());
        }
        return res;
    }

    const int32_t w_replay = replay_window();
    const double now_wall = now_wall_s();
    const double now_mono = now_mono_s();
    ++access_seq_;

    auto& task = tasks_[task_hash];

    const auto segs = effective_segments(prompt);
    const int32_t staging_seq = (seq_id == 0) ? 1 : 0;

    struct SegInfo {
        int32_t orig_idx;
        PromptSegment seg;
        int32_t s_pos;
        int32_t e_pos;
        Entry* hit;
    };
    std::vector<SegInfo> infos;
    infos.reserve(segs.size());
    int32_t cursor = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
        const int32_t sl = static_cast<int32_t>(segs[i].tokens.size());
        Entry* hit = nullptr;
        if (segs[i].cacheable && !segs[i].content_hash.empty()) {
            auto it = task.find(segs[i].content_hash);
            if (it != task.end() && it->second.matches(segs[i], cursor)) {
                hit = &it->second;
            }
        }
        infos.push_back({static_cast<int32_t>(i), segs[i], cursor, cursor + sl, hit});
        cursor += sl;
    }

    // Compute ordered prefix fingerprints (rolling hash of chunk hashes 0..i) so checkpoints
    // from different conversation histories ending in the same chunk never collide.
    std::vector<std::string> cur_chunk_hashes;
    std::vector<std::string> cur_prefix_hashes;
    cur_chunk_hashes.reserve(infos.size());
    cur_prefix_hashes.reserve(infos.size());
    std::string rolling_prefix;
    for (const auto& inf : infos) {
        const std::string ch = inf.seg.content_hash.empty()
            ? hash_chunk_tokens(inf.seg.role, inf.seg.tokens)
            : inf.seg.content_hash;
        cur_chunk_hashes.push_back(ch);
        rolling_prefix = sha256_hex(rolling_prefix + "|" + ch);
        cur_prefix_hashes.push_back(rolling_prefix);
    }

    // Check every usable anchor, including ones superseded by a later match.
    // Count each checkpoint at most once even when its anchor repeats.
    std::unordered_multimap<std::string, Entry*> anchors;
    for (auto& [_, entry] : task) {
        if (entry.is_checkpoint()) anchors.emplace(entry.chunk_hashes.back(), &entry);
    }
    Entry* root_ckpt = nullptr;
    Entry* best_ckpt = nullptr;
    int32_t best_info_idx = -1;
    int32_t best_end_pos = 0;
    bool best_is_exact = false;
    int32_t last_miss_end = -1;
    for (int32_t i = 0; i < static_cast<int32_t>(infos.size()); ++i) {
        const auto& inf = infos[i];
        if (!inf.hit) {
            last_miss_end = inf.e_pos;
            continue;
        }
        inf.hit->usage.touch(access_seq_, now_wall, now_mono);
        if (inf.e_pos >= n_total) continue;

        const auto prefix_key = "recr:" + cur_prefix_hashes[i];
        auto [first, last] = anchors.equal_range(cur_chunk_hashes[i]);
        for (auto it = first; it != last; ++it) {
            auto& ck = *it->second;
            const bool exact = last_miss_end < 0 && ck.msg_hash == prefix_key;
            if (!exact) {
                // Both a missing attention chunk and a different ordered history
                // require a matching suffix at least as long as the decay window.
                int32_t ci = i;
                int32_t ki = static_cast<int32_t>(ck.chunk_hashes.size()) - 1;
                while (ci >= 0 && ki >= 0 && cur_chunk_hashes[ci] == ck.chunk_hashes[ki]) {
                    --ci;
                    --ki;
                }
                const int32_t divergence = std::max(last_miss_end, ci >= 0 ? infos[ci].e_pos : 0);
                if (inf.e_pos - divergence < w_replay) continue;
            }
            if (i == 0 && exact) root_ckpt = &ck;
            if (!best_ckpt || i > best_info_idx || (exact && !best_is_exact) ||
                (exact == best_is_exact && ck.insert_order > best_ckpt->insert_order)) {
                best_ckpt = &ck;
                best_info_idx = i;
                best_end_pos = inf.e_pos;
                best_is_exact = exact;
            }
            ck.usage.touch(access_seq_, now_wall, now_mono);
        }
    }

    // Compute last cacheable segment end for recurrent checkpoint capture
    int32_t lc_idx = -1;
    int32_t lc_end = 0;
    for (size_t i = 0; i < infos.size(); ++i) {
        const auto& inf = infos[i];
        if (inf.seg.cacheable && !inf.seg.content_hash.empty()) {
            lc_idx = static_cast<int32_t>(i);
            lc_end = inf.e_pos;
        }
    }

    int32_t plan_decode = n_total;
    int32_t plan_cached = 0;
    if (best_ckpt != nullptr) {
        plan_decode = n_total - best_end_pos;
        for (int32_t j = 0; j <= best_info_idx; ++j) {
            if (!infos[j].hit) {
                plan_decode += infos[j].e_pos - infos[j].s_pos;
            } else {
                plan_cached += infos[j].e_pos - infos[j].s_pos;
            }
        }
    }

    if (on_event) {
        json segs_json = json::array();
        int32_t plan_hits = 0;
        int32_t plan_misses = 0;
        for (size_t i = 0; i < infos.size(); ++i) {
            const auto& inf = infos[i];
            const int32_t sl = inf.e_pos - inf.s_pos;
            const bool is_hit = (best_ckpt != nullptr && static_cast<int32_t>(i) <= best_info_idx && inf.hit != nullptr);
            if (is_hit) ++plan_hits; else ++plan_misses;
            const std::string bid = inf.seg.content_hash.empty()
                ? std::string{}
                : (task_hash + ":" + inf.seg.content_hash);
            segs_json.push_back({
                {"index", inf.orig_idx},
                {"id", bid},
                {"name", inf.seg.name},
                {"role", inf.seg.role},
                {"msg_hash", inf.seg.content_hash},
                {"start_pos", inf.s_pos},
                {"end_pos", inf.e_pos},
                {"n_tokens", sl},
                {"status", is_hit ? "hit" : (inf.seg.cacheable ? "miss" : "uncacheable")},
                {"shift", is_hit ? (inf.s_pos - inf.hit->base_pos) : 0},
                {"reuse_count", is_hit ? inf.hit->usage.reuse_count : 0},
                {"pinned", false},
            });
        }
        on_event(json{
            {"type", "kv_plan"},
            {"task_hash", task_hash},
            {"task_tag", task_tag},
            {"prompt_tokens", n_total},
            {"cached_tokens", plan_cached},
            {"remaining_pp", plan_decode},
            {"hits", plan_hits},
            {"misses", plan_misses},
            {"hit_pct", n_total > 0 ? std::round((100.0 * plan_cached / n_total) * 10.0) / 10.0 : 0.0},
            {"segments", segs_json},
        }.dump());
    }

    std::unordered_map<std::string, bool> seen_new;
    auto capture = [&](int32_t idx) {
        const auto key = "recr:" + cur_prefix_hashes[idx];
        if (task.contains(key)) return;
        auto blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
        res.checkpoints.push_back({
            key, {cur_chunk_hashes.begin(), cur_chunk_hashes.begin() + idx + 1},
            infos[idx].e_pos, std::move(blob)
        });
    };

    auto decode_to_end_and_capture = [&](int32_t start) -> int32_t {
        auto decode_until = [&](int32_t end) {
            std::vector<int32_t> part(tokens.begin() + start, tokens.begin() + end);
            double ms = 0;
            const auto rc = decode_chunked(part, start, seq_id, end == n_total, cancel_flag, ms,
                                           on_event, task_tag, res.decoded_tokens, plan_decode);
            res.prefill_decode_ms += ms;
            if (rc == 0) {
                res.decoded_tokens += end - start;
                start = end;
            }
            return rc;
        };
        // Leave a fallback before the mutable tail of long prompts. A recent
        // edit can invalidate the last checkpoint even with a fully cached prefix.
        const int32_t gap = std::max(512, w_replay);
        for (int32_t i = lc_idx - 1; i > 0 && infos[i].e_pos >= start + gap; --i) {
            if (!infos[i].seg.cacheable || lc_end - infos[i].e_pos < gap) continue;
            const auto rc = decode_until(infos[i].e_pos);
            if (rc != 0) return rc;
            capture(i);
            break;
        }
        if (lc_end > start) {
            const auto rc = decode_until(lc_end);
            if (rc != 0) return rc;
            capture(lc_idx);
        }
        return start < n_total ? decode_until(n_total) : 0;
    };

    if (best_ckpt != nullptr) {
        if (best_is_exact) {
            ++exact_prefix_restores_;
        } else {
            ++split_restores_;
        }

        // Phase A: decode any pre-misses before best_info_idx
        std::vector<int32_t> pre_miss_indices;
        for (int32_t i = 0; i <= best_info_idx; ++i) {
            if (!infos[i].hit) {
                pre_miss_indices.push_back(i);
            }
        }
        const bool restored_seg0_for_miss = !pre_miss_indices.empty() && root_ckpt != nullptr && infos[0].hit != nullptr;
        if (restored_seg0_for_miss) {
            const auto t_r = steady_clock_t::now();
            ctx_->state_seq_load_blob(seq_id, *infos[0].hit->blob, LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY);
            ctx_->state_seq_load_blob(seq_id, *root_ckpt->blob, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            res.cache_restore_ms += elapsed_ms(t_r);
        }
        size_t mi = 0;
        while (mi < pre_miss_indices.size()) {
            const int32_t r_start = infos[pre_miss_indices[mi]].s_pos;
            int32_t r_end = infos[pre_miss_indices[mi]].e_pos;
            std::vector<int32_t> run_idxs = {pre_miss_indices[mi]};
            while (mi + 1 < pre_miss_indices.size() && infos[pre_miss_indices[mi + 1]].s_pos == r_end) {
                ++mi;
                r_end = infos[pre_miss_indices[mi]].e_pos;
                run_idxs.push_back(pre_miss_indices[mi]);
            }
            std::vector<int32_t> slice(tokens.begin() + r_start, tokens.begin() + r_end);
            double d_ms = 0.0;
            const int32_t rc = decode_chunked(
                slice, r_start, seq_id, false, cancel_flag, d_ms, on_event, task_tag, res.decoded_tokens, plan_decode
            );
            res.prefill_decode_ms += d_ms;
            if (rc == 1) {
                throw std::runtime_error("Context KV cache full while prefilling attention misses");
            }
            if (rc == 2) {
                res.aborted = true;
                return res;
            }
            res.decoded_tokens += r_end - r_start;
            for (int32_t idx : run_idxs) {
                const auto& inf = infos[idx];
                if (inf.seg.cacheable && !inf.seg.content_hash.empty() && !seen_new[inf.seg.content_hash]) {
                    seen_new[inf.seg.content_hash] = true;
                    res.new_segments.push_back({inf.seg, inf.s_pos, inf.e_pos});
                    ctx_->kv_seq_rm(staging_seq, -1, -1);
                    ctx_->kv_seq_cp(seq_id, staging_seq, inf.s_pos, inf.e_pos);
                    res.pre_serialized_kv[inf.seg.content_hash] =
                        ctx_->state_seq_save_blob(staging_seq, LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY, storage_);
                    ctx_->kv_seq_rm(staging_seq, -1, -1);
                }
            }
            ++mi;
        }

        // Restore all HIT attention chunks in [0 .. best_info_idx]
        bool needs_shift_flush = false;
        for (int32_t i = 0; i <= best_info_idx; ++i) {
            const auto& inf = infos[i];
            const int32_t sl = inf.e_pos - inf.s_pos;
            if (inf.hit != nullptr) {
                const int32_t delta = inf.s_pos - inf.hit->base_pos;
                const auto t_r = steady_clock_t::now();
                if (!(i == 0 && restored_seg0_for_miss)) {
                    ctx_->kv_seq_rm(staging_seq, -1, -1);
                    ctx_->state_seq_load_blob(staging_seq, *inf.hit->blob, LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY);
                    if (delta != 0) {
                        ctx_->kv_seq_add(staging_seq, -1, -1, delta);
                        needs_shift_flush = true;
                    }
                    ctx_->kv_seq_cp(staging_seq, seq_id, -1, -1);
                    ctx_->kv_seq_rm(staging_seq, -1, -1);
                }
                const double seg_r_ms = elapsed_ms(t_r);
                res.cache_restore_ms += seg_r_ms;
                res.cached_tokens += sl;
                ++res.cache_hits;
                res.segments.push_back({
                    inf.orig_idx, inf.seg.name, inf.seg.role, inf.seg.content_hash,
                    inf.s_pos, inf.e_pos, sl, "hit", delta, inf.hit->base_pos,
                    inf.hit->usage.reuse_count, inf.hit->blob ? inf.hit->blob->size_bytes() : 0, seg_r_ms, false,
                    inf.hit->usage.first_inserted_at, inf.hit->usage.last_used_at
                });
            } else {
                const bool is_c = inf.seg.cacheable && !inf.seg.content_hash.empty();
                if (is_c) {
                    ++res.cache_misses;
                }
                res.segments.push_back({
                    inf.orig_idx, inf.seg.name, inf.seg.role, inf.seg.content_hash,
                    inf.s_pos, inf.e_pos, sl, is_c ? "miss" : "uncacheable", 0,
                    is_c ? std::optional<int32_t>(inf.s_pos) : std::nullopt, 0, 0, 0.0, false
                });
            }
        }

        if (needs_shift_flush) {
            const auto t_sh = steady_clock_t::now();
            ctx_->kv_update(false);
            res.cache_rerope_ms += elapsed_ms(t_sh);
        }

        // Phase B: Restore shifted PARTIAL_ONLY recurrent state AFTER all kv_seq_cp calls!
        const auto t_rc = steady_clock_t::now();
        restore_shifted_recr(seq_id, staging_seq, *best_ckpt, best_end_pos);
        res.cache_restore_ms += elapsed_ms(t_rc);

        // Phase C: Decode remaining tail [best_end_pos .. n_total)
        const int32_t tail_rc = decode_to_end_and_capture(best_end_pos);
        if (tail_rc == 2) {
            res.aborted = true;
            return res;
        }
        if (tail_rc == 1) {
            throw std::runtime_error(
                "Context KV cache full while prefilling " + std::to_string(n_total) +
                " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
            );
        }
        for (int32_t i = best_info_idx + 1; i < static_cast<int32_t>(infos.size()); ++i) {
            const auto& inf = infos[i];
            const int32_t sl = inf.e_pos - inf.s_pos;
            const bool is_c = inf.seg.cacheable && !inf.seg.content_hash.empty();
            if (is_c) {
                ++res.cache_misses;
                if (!seen_new[inf.seg.content_hash]) {
                    seen_new[inf.seg.content_hash] = true;
                    res.new_segments.push_back({inf.seg, inf.s_pos, inf.e_pos});
                }
            }
            res.segments.push_back({
                inf.orig_idx, inf.seg.name, inf.seg.role, inf.seg.content_hash,
                inf.s_pos, inf.e_pos, sl, is_c ? "miss" : "uncacheable", 0,
                is_c ? std::optional<int32_t>(inf.s_pos) : std::nullopt, 0, 0, 0.0, false
            });
        }
    } else {
        // Cold start: decode seg[0] first to capture the first recurrent checkpoint
        if (!infos.empty() && infos[0].e_pos < n_total && infos[0].seg.cacheable && !infos[0].seg.content_hash.empty()) {
            const int32_t first_end = infos[0].e_pos;
            std::vector<int32_t> head(tokens.begin(), tokens.begin() + first_end);
            double d0 = 0.0;
            const int32_t rc0 = decode_chunked(head, 0, seq_id, false, cancel_flag, d0, on_event, task_tag, 0, n_total);
            if (rc0 == 2) {
                res.aborted = true;
                return res;
            }
            if (rc0 == 1) {
                throw std::runtime_error(
                    "Context KV cache full while prefilling " + std::to_string(n_total) +
                    " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
                );
            }
            res.prefill_decode_ms += d0;
            res.decoded_tokens += first_end;
            capture(0);
            const int32_t rc1 = decode_to_end_and_capture(first_end);
            if (rc1 == 2) {
                res.aborted = true;
                return res;
            }
            if (rc1 == 1) {
                throw std::runtime_error(
                    "Context KV cache full while prefilling " + std::to_string(n_total) +
                    " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
                );
            }
        } else {
            const int32_t rc1 = decode_to_end_and_capture(0);
            if (rc1 == 2) {
                res.aborted = true;
                return res;
            }
            if (rc1 == 1) {
                throw std::runtime_error(
                    "Context KV cache full while prefilling " + std::to_string(n_total) +
                    " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
                );
            }
        }
        for (const auto& inf : infos) {
            const int32_t sl = inf.e_pos - inf.s_pos;
            const bool is_c = inf.seg.cacheable && !inf.seg.content_hash.empty();
            if (is_c) {
                ++res.cache_misses;
                if (!seen_new[inf.seg.content_hash]) {
                    seen_new[inf.seg.content_hash] = true;
                    res.new_segments.push_back({inf.seg, inf.s_pos, inf.e_pos});
                }
            }
            res.segments.push_back({
                inf.orig_idx, inf.seg.name, inf.seg.role, inf.seg.content_hash,
                inf.s_pos, inf.e_pos, sl, is_c ? "miss" : "uncacheable", 0,
                is_c ? std::optional<int32_t>(inf.s_pos) : std::nullopt, 0, 0, 0.0, false
            });
        }
    }

    res.prefill_total_ms = elapsed_ms(t_start);
    if (on_event) {
        on_event(json{
            {"type", "pp_done"},
            {"task_hash", task_hash},
            {"decoded_tokens", res.decoded_tokens},
            {"total_ms", std::round(res.prefill_total_ms * 100.0) / 100.0},
        }.dump());
    }
    ++requests_prepared_;
    total_prompt_tokens_ += static_cast<uint64_t>(n_total);
    total_cached_tokens_ += static_cast<uint64_t>(res.cached_tokens);
    return res;
}

} // namespace covas
