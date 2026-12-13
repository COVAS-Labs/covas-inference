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
    int32_t max_recr_checkpoints_per_task
)
    : ctx_(std::move(ctx)),
      pruning_(pruning),
      max_tokens_per_chunk_(max_tokens_per_chunk),
      storage_(std::move(storage)),
      replay_window_(replay_window),
      probe_curve_(std::move(probe_curve)),
      decay_threshold_(decay_threshold),
      max_recr_checkpoints_per_task_(std::max(2, max_recr_checkpoints_per_task)) {
    if (!ctx_) {
        throw std::invalid_argument("HybridReRopeKvCacheManager requires non-null Context");
    }
    if (storage_ != "ram" && storage_ != "vram") {
        throw std::invalid_argument("storage must be 'ram' or 'vram'");
    }
    if (ctx_->n_seq_max() < 2 || !ctx_->memory_can_shift()) {
        throw std::runtime_error("HybridReRopeKvCacheManager requires n_seq_max>=2 and shiftable attention");
    }
}

HybridReRopeKvCacheManager::~HybridReRopeKvCacheManager() {
    clear();
}

int32_t HybridReRopeKvCacheManager::replay_window() {
    if (!replay_window_.has_value()) {
        auto [win, curve] = probe_recurrent_decay(*ctx_, {0, 64, 128, 256, 512, 1024}, decay_threshold_);
        replay_window_ = win;
        probe_curve_ = std::move(curve);
    }
    return *replay_window_;
}

std::vector<PromptSegment> HybridReRopeKvCacheManager::effective_segments(const CompiledPrompt& prompt) const {
    if (prompt.segments.empty()) {
        return {PromptSegment{"prompt", "user", prompt.formatted_text, prompt.tokens, "", false, false}};
    }
    if (max_tokens_per_chunk_ <= 0) {
        return prompt.segments;
    }
    std::vector<PromptSegment> out;
    for (const auto& seg : prompt.segments) {
        if (!seg.cacheable || static_cast<int32_t>(seg.tokens.size()) <= max_tokens_per_chunk_) {
            out.push_back(seg);
            continue;
        }
        int32_t chunk_idx = 0;
        for (size_t off = 0; off < seg.tokens.size(); off += static_cast<size_t>(max_tokens_per_chunk_)) {
            const size_t end = std::min(seg.tokens.size(), off + static_cast<size_t>(max_tokens_per_chunk_));
            std::vector<int32_t> chunk_toks(seg.tokens.begin() + off, seg.tokens.begin() + end);
            out.push_back(PromptSegment{
                seg.name + "#chunk" + std::to_string(chunk_idx),
                seg.role,
                "",
                chunk_toks,
                hash_chunk_tokens(seg.role, chunk_toks),
                true,
                seg.pinned && chunk_idx == 0,
            });
            ++chunk_idx;
        }
    }
    return out;
}

std::pair<uint64_t, uint64_t> HybridReRopeKvCacheManager::total_usage() const {
    uint64_t entries = 0;
    uint64_t bytes = 0;
    for (const auto& [_, t] : tasks_) {
        entries += t.entries.size();
        for (const auto& [__, e] : t.entries) {
            bytes += e.blob ? e.blob->size_bytes() : 0;
        }
    }
    for (const auto& [_, ckpts] : recr_ckpts_) {
        for (const auto& [__, c] : ckpts) {
            bytes += c.blob ? c.blob->size_bytes() : 0;
        }
    }
    return {entries, bytes};
}

void HybridReRopeKvCacheManager::record_ghost(const std::string& task_hash, const Entry& e) {
    if (e.msg_hash.empty()) return;
    const std::string key = task_hash + ":" + e.msg_hash;
    auto& g = ghosts_[key];
    g.reuse_count = std::max(g.reuse_count, e.reuse_count);
    if (g.first_inserted_at <= 0.0 || (e.first_inserted_at > 0.0 && e.first_inserted_at < g.first_inserted_at)) {
        g.first_inserted_at = e.first_inserted_at;
    }
    if (g.first_inserted_mono <= 0.0 || (e.first_inserted_mono > 0.0 && e.first_inserted_mono < g.first_inserted_mono)) {
        g.first_inserted_mono = e.first_inserted_mono;
    }
    g.last_used_at = std::max(g.last_used_at, e.last_used_at);
    g.last_used_seq = std::max(g.last_used_seq, e.last_used_seq);
    ++g.eviction_count;
    trim_ghosts();
}

void HybridReRopeKvCacheManager::trim_ghosts() {
    if (ghosts_.size() <= kMaxGhostEntries) return;
    std::vector<std::pair<int64_t, std::string>> order;
    order.reserve(ghosts_.size());
    for (const auto& [k, g] : ghosts_) {
        order.emplace_back(g.last_used_seq, k);
    }
    const size_t to_drop = ghosts_.size() - kMaxGhostEntries;
    std::nth_element(order.begin(), order.begin() + to_drop, order.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < to_drop; ++i) {
        ghosts_.erase(order[i].second);
    }
}

void HybridReRopeKvCacheManager::store_recr_checkpoint(
    const std::string& task_hash,
    const std::string& anchor_hash,
    const std::string& prefix_hash,
    std::vector<std::string> chunk_hashes,
    int32_t base_pos_end,
    std::shared_ptr<StateBlob> blob,
    bool pinned
) {
    if (anchor_hash.empty() || prefix_hash.empty() || !blob || blob->size_bytes() == 0) {
        if (blob) {
            blob->release();
        }
        return;
    }
    auto& ckpts = recr_ckpts_[task_hash];
    bool was_pinned = false;
    if (auto it = ckpts.find(prefix_hash); it != ckpts.end()) {
        was_pinned = it->second.pinned;
        if (it->second.blob) {
            it->second.blob->release();
        }
    }
    ckpts[prefix_hash] = RecrCheckpoint{
        anchor_hash,
        prefix_hash,
        std::move(chunk_hashes),
        base_pos_end,
        std::move(blob),
        pinned || was_pinned,
        access_seq_,
    };
    while (static_cast<int32_t>(ckpts.size()) > max_recr_checkpoints_per_task_) {
        std::string victim_key;
        int64_t best_seq = INT64_MAX;
        for (const auto& [k, c] : ckpts) {
            if (!c.pinned && k != prefix_hash && c.last_used_seq < best_seq) {
                best_seq = c.last_used_seq;
                victim_key = k;
            }
        }
        if (victim_key.empty()) {
            break;
        }
        if (ckpts[victim_key].blob) {
            ckpts[victim_key].blob->release();
        }
        ckpts.erase(victim_key);
    }
}

void HybridReRopeKvCacheManager::restore_shifted_recr(
    int32_t seq_id,
    int32_t staging_seq,
    const RecrCheckpoint& ckpt,
    int32_t target_pos_end
) {
    const int32_t delta = target_pos_end - ckpt.base_pos_end;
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

int32_t HybridReRopeKvCacheManager::decode_chunked(
    const std::vector<int32_t>& tokens,
    int32_t start_pos,
    int32_t seq_id,
    bool output_last_logits,
    const std::atomic<bool>* cancel_flag,
    double& decode_ms_out,
    const EventCallback& on_event,
    const std::string& task_tag,
    int32_t pp_done_before,
    int32_t pp_total
) {
    if (tokens.empty()) {
        return 0;
    }
    const size_t step = std::max<size_t>(1, std::min<size_t>(ctx_->n_ubatch(), ctx_->n_batch()));
    size_t off = 0;
    while (off < tokens.size()) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            return 2;
        }
        const size_t end = std::min(tokens.size(), off + step);
        const bool is_last = (end == tokens.size());
        std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + end);
        const auto t0 = steady_clock_t::now();
        const int32_t rc = ctx_->decode_tokens(
            chunk, start_pos + static_cast<int32_t>(off), seq_id, output_last_logits && is_last
        );
        decode_ms_out += elapsed_ms(t0);
        if (rc != 0) {
            return rc;
        }
        off = end;
        if (on_event && pp_total > 0) {
            const int32_t done = pp_done_before + static_cast<int32_t>(off);
            on_event(json{
                {"type", "pp_progress"},
                {"task_tag", task_tag},
                {"decoded", done},
                {"total", pp_total},
                {"pct", std::round(1000.0 * done / pp_total) / 10.0},
            }.dump());
        }
    }
    return 0;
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
    if (task.task_hash.empty()) {
        task.task_hash = task_hash;
    }
    ++task.request_count;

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
            auto it = task.entries.find(segs[i].content_hash);
            if (it != task.entries.end() &&
                static_cast<int32_t>(it->second.tokens.size()) == sl &&
                ((it->second.base_pos == 0) == (cursor == 0))) {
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

    // Choose best recurrent checkpoint:
    //  - Exact match: ordered prefix_hash matches AND all chunks 0..i are attention hits.
    //  - Approximate match: anchor chunk matches AND all history divergence (misses OR different
    //    preceding chunk hashes vs the checkpoint's recorded history) is >= w_replay tokens away.
    auto& ckpts = recr_ckpts_[task_hash];
    RecrCheckpoint* root_ckpt = nullptr;
    if (!cur_prefix_hashes.empty()) {
        if (auto it = ckpts.find(cur_prefix_hashes[0]); it != ckpts.end()) {
            root_ckpt = &it->second;
        }
    }

    RecrCheckpoint* best_ckpt = nullptr;
    int32_t best_info_idx = -1;
    int32_t best_end_pos = 0;
    bool best_is_exact = false;

    for (int32_t i = static_cast<int32_t>(infos.size()) - 1; i >= 0; --i) {
        const auto& inf = infos[i];
        if (!inf.hit || inf.e_pos >= n_total) {
            continue;
        }
        // Check last attention miss at or before i
        int32_t last_miss_end = -1;
        for (int32_t j = 0; j <= i; ++j) {
            if (infos[j].hit == nullptr) {
                last_miss_end = infos[j].e_pos;
            }
        }
        // 1. Try exact ordered prefix match first
        if (last_miss_end < 0) {
            if (auto ck_it = ckpts.find(cur_prefix_hashes[i]); ck_it != ckpts.end()) {
                best_ckpt = &ck_it->second;
                best_info_idx = i;
                best_end_pos = inf.e_pos;
                best_is_exact = true;
                break;
            }
        }
        // 2. Try approximate split-restore: compare trailing chunk history against checkpoint's
        //    recorded chunk_hashes so any divergence (even from cached chunks of another branch)
        //    must be >= w_replay tokens before inf.e_pos.
        RecrCheckpoint* approx_best = nullptr;
        int64_t approx_best_seq = -1;
        for (auto& [_, ck] : ckpts) {
            if (ck.anchor_hash != inf.seg.content_hash || ck.chunk_hashes.empty()) {
                continue;
            }
            // Walk backwards from index i in cur_chunk_hashes and back of ck.chunk_hashes
            int32_t ci = i;
            int32_t ki = static_cast<int32_t>(ck.chunk_hashes.size()) - 1;
            while (ci >= 0 && ki >= 0 && cur_chunk_hashes[ci] == ck.chunk_hashes[ki]) {
                --ci;
                --ki;
            }
            const int32_t hist_div_end = (ci >= 0) ? infos[ci].e_pos : (ki >= 0 ? 0 : -1);
            const int32_t eff_div_end = std::max(last_miss_end, hist_div_end);
            const int32_t dist_after_div = (eff_div_end < 0) ? inf.e_pos : (inf.e_pos - eff_div_end);
            if (dist_after_div >= w_replay && ck.last_used_seq > approx_best_seq) {
                approx_best = &ck;
                approx_best_seq = ck.last_used_seq;
            }
        }
        if (approx_best != nullptr) {
            best_ckpt = approx_best;
            best_info_idx = i;
            best_end_pos = inf.e_pos;
            best_is_exact = false;
            break;
        }
    }

    // Compute last cacheable segment end for recurrent checkpoint capture
    std::string lc_hash;
    int32_t lc_idx = -1;
    int32_t lc_end = 0;
    for (size_t i = 0; i < infos.size(); ++i) {
        const auto& inf = infos[i];
        if (inf.seg.cacheable && !inf.seg.content_hash.empty()) {
            lc_hash = inf.seg.content_hash;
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
                {"reuse_count", is_hit ? inf.hit->reuse_count : 0},
                {"pinned", is_hit ? inf.hit->pinned : inf.seg.pinned},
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

    struct PendingRecrAnchor {
        std::string anchor_hash;
        std::string prefix_hash;
        std::vector<std::string> chunk_hashes;
        int32_t end_pos;
        std::shared_ptr<StateBlob> blob;
        bool pinned;
    };
    std::vector<PendingRecrAnchor> new_recr_anchors;
    std::unordered_map<std::string, bool> seen_new;

    auto push_recr_anchor = [&](int32_t idx, const std::string& a_hash, int32_t end_p, std::shared_ptr<StateBlob> blob, bool pin) {
        if (idx < 0 || idx >= static_cast<int32_t>(cur_prefix_hashes.size())) return;
        std::vector<std::string> ch(cur_chunk_hashes.begin(), cur_chunk_hashes.begin() + idx + 1);
        new_recr_anchors.push_back(PendingRecrAnchor{
            a_hash, cur_prefix_hashes[idx], std::move(ch), end_p, std::move(blob), pin
        });
    };

    auto decode_to_end_and_capture = [&](int32_t start_p) -> int32_t {
        if (start_p >= n_total) {
            return 0;
        }
        if (!lc_hash.empty() && lc_end > start_p && lc_end < n_total) {
            std::vector<int32_t> part1(tokens.begin() + start_p, tokens.begin() + lc_end);
            double d1 = 0.0;
            int32_t rc1 = decode_chunked(
                part1, start_p, seq_id, false, cancel_flag, d1, on_event, task_tag, res.decoded_tokens, plan_decode
            );
            res.prefill_decode_ms += d1;
            if (rc1 != 0) {
                return rc1;
            }
            res.decoded_tokens += lc_end - start_p;
            auto c_blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
            push_recr_anchor(lc_idx, lc_hash, lc_end, std::move(c_blob), false);

            std::vector<int32_t> part2(tokens.begin() + lc_end, tokens.end());
            double d2 = 0.0;
            int32_t rc2 = decode_chunked(
                part2, lc_end, seq_id, true, cancel_flag, d2, on_event, task_tag, res.decoded_tokens, plan_decode
            );
            res.prefill_decode_ms += d2;
            if (rc2 != 0) {
                return rc2;
            }
            res.decoded_tokens += n_total - lc_end;
            return 0;
        }
        std::vector<int32_t> tail(tokens.begin() + start_p, tokens.end());
        double d_ms = 0.0;
        int32_t rc = decode_chunked(
            tail, start_p, seq_id, true, cancel_flag, d_ms, on_event, task_tag, res.decoded_tokens, plan_decode
        );
        res.prefill_decode_ms += d_ms;
        if (rc != 0) {
            return rc;
        }
        res.decoded_tokens += n_total - start_p;
        if (!lc_hash.empty() && lc_end == n_total) {
            auto c_blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
            push_recr_anchor(lc_idx, lc_hash, lc_end, std::move(c_blob), false);
        }
        return 0;
    };

    if (best_ckpt != nullptr) {
        if (best_is_exact) {
            ++exact_prefix_restores_;
        } else {
            ++split_restores_;
        }
        best_ckpt->last_used_seq = access_seq_;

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
                ++inf.hit->reuse_count;
                inf.hit->last_used_at = now_wall;
                inf.hit->last_used_seq = access_seq_;
                inf.hit->last_used_task_req = task.request_count;
                res.cached_tokens += sl;
                ++res.cache_hits;
                res.segments.push_back({
                    inf.orig_idx, inf.seg.name, inf.seg.role, inf.seg.content_hash,
                    inf.s_pos, inf.e_pos, sl, "hit", delta, inf.hit->base_pos,
                    inf.hit->reuse_count, inf.hit->blob ? inf.hit->blob->size_bytes() : 0, seg_r_ms, false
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
        // Cold start: decode seg[0] first to capture pinned root recurrent checkpoint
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
            auto r_blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
            push_recr_anchor(0, infos[0].seg.content_hash, first_end, std::move(r_blob), true);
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

    for (auto& a : new_recr_anchors) {
        store_recr_checkpoint(
            task_hash, a.anchor_hash, a.prefix_hash, std::move(a.chunk_hashes), a.end_pos, std::move(a.blob), a.pinned
        );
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
    task.total_prompt_tokens += static_cast<uint64_t>(n_total);
    task.total_cached_tokens += static_cast<uint64_t>(res.cached_tokens);
    return res;
}

void HybridReRopeKvCacheManager::commit_tokens(int32_t, const std::vector<int32_t>&) {}

FinalizeResult HybridReRopeKvCacheManager::finalize_request(
    const PrefillResult& result,
    const EventCallback& on_event
) {
    FinalizeResult fin;
    if (result.aborted || result.task_hash.empty() || !result.cache_enabled) {
        ctx_->kv_clear(false);
        return fin;
    }
    auto tit = tasks_.find(result.task_hash);
    if (tit == tasks_.end()) {
        ctx_->kv_clear(false);
        return fin;
    }
    auto& task = tit->second;
    const auto t0 = steady_clock_t::now();
    const double now_wall = now_wall_s();
    const double now_mono = now_mono_s();
    const int32_t scratch_seq = (result.seq_id == 0) ? 1 : 0;

    struct PendingAdmit {
        std::string hash;
        std::string name;
        std::string role;
        std::vector<int32_t> tokens;
        std::shared_ptr<StateBlob> blob;
        int32_t start_pos = 0;
        uint64_t sz = 0;
        std::string blob_storage;
        bool is_pinned = false;
    };
    std::vector<PendingAdmit> pending;
    uint64_t pending_bytes = 0;

    for (const auto& nr : result.new_segments) {
        const auto& seg = nr.segment;
        if (seg.content_hash.empty() || task.entries.count(seg.content_hash)) {
            continue;
        }
        std::shared_ptr<StateBlob> blob;
        if (auto pre_it = result.pre_serialized_kv.find(seg.content_hash);
            pre_it != result.pre_serialized_kv.end() && pre_it->second) {
            blob = pre_it->second;
        } else {
            ctx_->kv_seq_rm(scratch_seq, -1, -1);
            ctx_->kv_seq_cp(result.seq_id, scratch_seq, nr.start_pos, nr.end_pos);
            const auto t_ser = steady_clock_t::now();
            blob = ctx_->state_seq_save_blob(scratch_seq, LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY, storage_);
            fin.cache_serialize_ms += elapsed_ms(t_ser);
            ctx_->kv_seq_rm(scratch_seq, -1, -1);
        }
        const uint64_t sz = blob ? blob->size_bytes() : 0;
        if (pruning_.max_bytes > 0 && sz > pruning_.max_bytes) {
            if (blob) {
                blob->release();
            }
            continue;
        }
        const std::string blob_storage = (blob && blob->is_on_device()) ? "vram" : "ram";
        const bool is_pinned = pruning_.pin_task_root &&
            (seg.pinned || seg.content_hash == result.task_hash);
        pending_bytes += sz;
        pending.push_back(PendingAdmit{
            seg.content_hash, seg.name, seg.role, seg.tokens, std::move(blob),
            nr.start_pos, sz, blob_storage, is_pinned,
        });
    }

    ctx_->kv_clear(false);

    // Evict BEFORE admitting new entries so space is freed first and brand-new chunks
    // are never immediately evicted in the same commit.
    PruneResult pr;
    {
        auto [cur_e, cur_b] = total_usage();
        const bool need_b = pruning_.max_bytes > 0 && (cur_b + pending_bytes > pruning_.max_bytes);
        const bool need_e = pruning_.max_entries > 0 && (cur_e + pending.size() > pruning_.max_entries);
        if (need_b || need_e) {
            std::optional<uint64_t> tgt_b;
            std::optional<uint64_t> tgt_e;
            if (pruning_.max_bytes > 0) {
                tgt_b = (pruning_.max_bytes > pending_bytes)
                    ? (pruning_.max_bytes - pending_bytes)
                    : 1;
            }
            if (pruning_.max_entries > 0) {
                tgt_e = (pruning_.max_entries > pending.size())
                    ? (pruning_.max_entries - pending.size())
                    : 1;
            }
            pr = prune(tgt_b, tgt_e);
            auto [rem_e, rem_b] = total_usage();
            if ((pruning_.max_bytes > 0 && rem_b + pending_bytes > pruning_.max_bytes) ||
                (pruning_.max_entries > 0 && rem_e + pending.size() > pruning_.max_entries)) {
                const auto pr_pin = prune(tgt_b, tgt_e, "", /*include_pinned=*/true);
                pr.evicted_entries += pr_pin.evicted_entries;
                pr.evicted_bytes += pr_pin.evicted_bytes;
                pr.prune_ms += pr_pin.prune_ms;
                pr.evicted_hashes.insert(pr.evicted_hashes.end(), pr_pin.evicted_hashes.begin(), pr_pin.evicted_hashes.end());
                pr.evicted_ids.insert(pr.evicted_ids.end(), pr_pin.evicted_ids.begin(), pr_pin.evicted_ids.end());
            }
        }
    }

    json stored_items = json::array();
    auto [after_e, after_b] = total_usage();
    auto& task_ref = tasks_[result.task_hash];
    for (auto& pa : pending) {
        if (task_ref.entries.count(pa.hash)) {
            if (pa.blob) pa.blob->release();
            continue;
        }
        int32_t restored_reuse = 0;
        double first_at = now_wall;
        double first_mono = now_mono;
        const std::string gkey = result.task_hash + ":" + pa.hash;
        if (auto git = ghosts_.find(gkey); git != ghosts_.end()) {
            restored_reuse = git->second.reuse_count + 1;
            if (git->second.first_inserted_at > 0.0) first_at = git->second.first_inserted_at;
            if (git->second.first_inserted_mono > 0.0) first_mono = git->second.first_inserted_mono;
        }
        // Enforce total cache budget for ALL entries (including pinned) so budget is never exceeded.
        if ((pruning_.max_bytes > 0 && after_b + pa.sz > pruning_.max_bytes) ||
            (pruning_.max_entries > 0 && after_e + 1 > pruning_.max_entries)) {
            if (pa.blob) pa.blob->release();
            Entry ghost_e{
                pa.hash, pa.name, pa.role, {}, nullptr,
                pa.start_pos, restored_reuse, first_at, now_wall, first_mono,
                access_seq_, task_ref.request_count, false, 0
            };
            record_ghost(result.task_hash, ghost_e);
            continue;
        }
        ghosts_.erase(gkey);
        ++insert_order_;
        task_ref.entries[pa.hash] = Entry{
            pa.hash, pa.name, pa.role, std::move(pa.tokens), std::move(pa.blob),
            pa.start_pos, restored_reuse, first_at, now_wall, first_mono, access_seq_, task_ref.request_count,
            pa.is_pinned, insert_order_
        };
        ++after_e;
        after_b += pa.sz;
        ++fin.stored_entries;
        fin.stored_bytes += pa.sz;
        stored_items.push_back({
            {"id", result.task_hash + ":" + pa.hash},
            {"task_hash", result.task_hash},
            {"task_tag", result.task_hash.substr(0, std::min<size_t>(12, result.task_hash.size()))},
            {"msg_hash", pa.hash},
            {"name", pa.name},
            {"role", pa.role},
            {"n_tokens", static_cast<int32_t>(task_ref.entries[pa.hash].tokens.size())},
            {"size_bytes", pa.sz},
            {"storage", pa.blob_storage},
            {"reuse_count", restored_reuse},
            {"pinned", pa.is_pinned},
            {"insert_order", insert_order_},
        });
    }

    fin.evicted_entries = pr.evicted_entries;
    fin.evicted_bytes = pr.evicted_bytes;
    fin.cache_prune_ms = pr.prune_ms;
    auto [tot_e, tot_b] = total_usage();
    fin.cache_total_entries = static_cast<int32_t>(tot_e);
    fin.cache_total_bytes = tot_b;
    fin.cache_store_ms = elapsed_ms(t0);
    if (on_event) {
        on_event(json{
            {"type", "cache_admit"},
            {"task_hash", result.task_hash},
            {"stored_entries", fin.stored_entries},
            {"stored_bytes", fin.stored_bytes},
            {"stored_items", stored_items},
            {"evicted_entries", fin.evicted_entries},
            {"evicted_bytes", fin.evicted_bytes},
            {"evicted_ids", pr.evicted_ids},
            {"cache_total_entries", fin.cache_total_entries},
            {"cache_total_bytes", fin.cache_total_bytes},
            {"store_ms", std::round(fin.cache_store_ms * 100.0) / 100.0},
        }.dump());
    }
    return fin;
}

PruneResult HybridReRopeKvCacheManager::prune(
    std::optional<uint64_t> target_bytes,
    std::optional<uint64_t> max_entries,
    const std::string& task_hash,
    bool include_pinned
) {
    const auto t0 = steady_clock_t::now();
    const uint64_t lim_b = target_bytes.value_or(pruning_.max_bytes);
    const uint64_t lim_e = max_entries.value_or(pruning_.max_entries);
    auto [cur_e, cur_b] = total_usage();
    PruneResult res;
    res.remaining_entries = static_cast<int32_t>(cur_e);
    res.remaining_bytes = cur_b;
    if ((lim_b == 0 || cur_b <= lim_b) && (lim_e == 0 || cur_e <= lim_e)) {
        res.prune_ms = elapsed_ms(t0);
        return res;
    }
    const uint64_t soft_b = lim_b > 0 ? static_cast<uint64_t>(lim_b * pruning_.target_ratio) : 0;
    const uint64_t soft_e = lim_e > 0 ? static_cast<uint64_t>(lim_e * pruning_.target_ratio) : 0;

    // 1. Keep unpinned recurrent checkpoints bounded (at most 55% of max_bytes) so
    //    checkpoints never starve attention chunks, while protecting each active task's
    //    latest checkpoint over older intermediate checkpoints.
    auto evict_recr_checkpoints = [&](uint64_t byte_goal, bool allow_latest_per_task, bool stop_at_lim_b) {
        struct RCand {
            int tier; // 0 = redundant older checkpoint, 1 = task's latest checkpoint
            int64_t last_seq;
            std::string th;
            std::string ah;
        };
        std::vector<RCand> rcands;
        uint64_t recr_total_b = 0;
        for (const auto& [th, ckpts] : recr_ckpts_) {
            if (!task_hash.empty() && th != task_hash) continue;
            // Find the single most-recent unpinned checkpoint for this task
            std::string latest_ah;
            int64_t latest_seq = -1;
            for (const auto& [ah, c] : ckpts) {
                if (!c.pinned && c.last_used_seq >= latest_seq) {
                    latest_seq = c.last_used_seq;
                    latest_ah = ah;
                }
            }
            for (const auto& [ah, c] : ckpts) {
                const uint64_t sz = c.blob ? c.blob->size_bytes() : 0;
                recr_total_b += sz;
                if (c.pinned && !include_pinned) continue;
                const bool is_latest = (ah == latest_ah);
                if (is_latest && !allow_latest_per_task) continue;
                rcands.push_back({is_latest ? 1 : 0, c.last_used_seq, th, ah});
            }
        }
        std::sort(rcands.begin(), rcands.end(), [](const RCand& a, const RCand& b) {
            return std::tie(a.tier, a.last_seq) < std::tie(b.tier, b.last_seq);
        });
        for (const auto& rc : rcands) {
            if (recr_total_b <= byte_goal) break;
            if (stop_at_lim_b && lim_b > 0 && cur_b <= lim_b) break;
            auto tit = recr_ckpts_.find(rc.th);
            if (tit == recr_ckpts_.end()) continue;
            auto cit = tit->second.find(rc.ah);
            if (cit == tit->second.end()) continue;
            const uint64_t sz = cit->second.blob ? cit->second.blob->size_bytes() : 0;
            if (cit->second.blob) cit->second.blob->release();
            tit->second.erase(cit);
            if (tit->second.empty()) recr_ckpts_.erase(tit);
            recr_total_b = recr_total_b >= sz ? (recr_total_b - sz) : 0;
            cur_b = cur_b >= sz ? (cur_b - sz) : 0;
            total_evicted_bytes_ += sz;
            res.evicted_bytes += sz;
        }
    };

    if (pruning_.max_bytes > 0) {
        const uint64_t max_recr_b = static_cast<uint64_t>(pruning_.max_bytes * 0.55);
        evict_recr_checkpoints(max_recr_b, /*allow_latest_per_task=*/false, /*stop_at_lim_b=*/false);
    }

    // 2. Simple recency * frequency eviction across all unpinned attention chunks.
    const double hl_r = static_cast<double>(std::max<int32_t>(1, pruning_.recency_half_life_requests));
    auto score_entry = [&](const Entry& e) -> double {
        const int64_t idle_req = std::max<int64_t>(0, access_seq_ - e.last_used_seq);
        const double recency = std::pow(2.0, -std::min(static_cast<double>(idle_req) / hl_r, 500.0));
        return recency * (pruning_.recency_weight + pruning_.frequency_weight * std::log2(1.0 + static_cast<double>(e.reuse_count)));
    };

    struct Cand {
        int pinned_rank;
        double score;
        int64_t last_seq;
        std::string th;
        std::string mh;
    };
    std::vector<Cand> cands;
    for (const auto& [th, t] : tasks_) {
        if (!task_hash.empty() && th != task_hash) {
            continue;
        }
        for (const auto& [mh, e] : t.entries) {
            if (e.pinned && !include_pinned) {
                continue;
            }
            cands.push_back({e.pinned ? 1 : 0, score_entry(e), e.last_used_seq, th, mh});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return std::tie(a.pinned_rank, a.score, a.last_seq) < std::tie(b.pinned_rank, b.score, b.last_seq);
    });
    for (const auto& c : cands) {
        if ((lim_b == 0 || cur_b <= lim_b) && (lim_e == 0 || cur_e <= lim_e)) {
            break;
        }
        auto tit = tasks_.find(c.th);
        if (tit == tasks_.end()) {
            continue;
        }
        auto eit = tit->second.entries.find(c.mh);
        if (eit == tit->second.entries.end()) {
            continue;
        }
        const uint64_t sz = eit->second.blob ? eit->second.blob->size_bytes() : 0;
        record_ghost(c.th, eit->second);
        if (eit->second.blob) {
            eit->second.blob->release();
        }
        tit->second.entries.erase(eit);
        if (tit->second.entries.empty()) {
            tasks_.erase(tit);
        }
        ++total_evicted_entries_;
        total_evicted_bytes_ += sz;
        res.evicted_ids.push_back(c.th + ":" + c.mh);
        --cur_e;
        cur_b = cur_b >= sz ? (cur_b - sz) : 0;
        ++res.evicted_entries;
        res.evicted_bytes += sz;
        res.evicted_hashes.push_back(c.mh);
    }

    // 3. Final fallback: if still over byte limit, evict just enough remaining unpinned
    //    recurrent checkpoints to fit (older checkpoints first, then oldest task's latest).
    if (lim_b > 0 && cur_b > lim_b) {
        evict_recr_checkpoints(0, /*allow_latest_per_task=*/true, /*stop_at_lim_b=*/true);
    }

    if (res.evicted_entries > 0) {
        ++prune_count_;
    }
    res.remaining_entries = static_cast<int32_t>(cur_e);
    res.remaining_bytes = cur_b;
    res.prune_ms = elapsed_ms(t0);
    return res;
}

void HybridReRopeKvCacheManager::clear(
    std::optional<int32_t> seq_id,
    const std::string& task_hash
) {
    if (!task_hash.empty()) {
        if (auto it = tasks_.find(task_hash); it != tasks_.end()) {
            for (auto& [_, e] : it->second.entries) {
                if (e.blob) e.blob->release();
            }
            tasks_.erase(it);
        }
        if (auto it = recr_ckpts_.find(task_hash); it != recr_ckpts_.end()) {
            for (auto& [_, c] : it->second) {
                if (c.blob) c.blob->release();
            }
            recr_ckpts_.erase(it);
        }
        const std::string prefix = task_hash + ":";
        for (auto git = ghosts_.begin(); git != ghosts_.end(); ) {
            if (git->first.rfind(prefix, 0) == 0) git = ghosts_.erase(git);
            else ++git;
        }
        return;
    }
    if (seq_id.has_value()) {
        ctx_->kv_seq_rm(*seq_id, -1, -1);
        return;
    }
    ctx_->kv_clear(false);
    for (auto& [_, t] : tasks_) {
        for (auto& [__, e] : t.entries) {
            if (e.blob) e.blob->release();
        }
    }
    for (auto& [_, ckpts] : recr_ckpts_) {
        for (auto& [__, c] : ckpts) {
            if (c.blob) c.blob->release();
        }
    }
    tasks_.clear();
    recr_ckpts_.clear();
    ghosts_.clear();
}

std::string HybridReRopeKvCacheManager::stats_json() const {
    auto [tot_e, tot_b] = total_usage();
    uint64_t ram_b = 0;
    uint64_t vram_b = 0;
    uint64_t recr_cnt = 0;
    uint64_t recr_b = 0;
    std::vector<std::pair<int64_t, json>> blocks_raw;
    for (const auto& [th, t] : tasks_) {
        const std::string tag = th.substr(0, std::min<size_t>(12, th.size()));
        for (const auto& [_, e] : t.entries) {
            const uint64_t sz = e.blob ? e.blob->size_bytes() : 0;
            ram_b += e.blob ? e.blob->ram_bytes() : 0;
            vram_b += e.blob ? e.blob->vram_bytes() : 0;
            blocks_raw.push_back({
                e.insert_order,
                json{
                    {"id", th + ":" + e.msg_hash},
                    {"task_hash", th},
                    {"task_tag", tag},
                    {"msg_hash", e.msg_hash},
                    {"name", e.name},
                    {"role", e.role},
                    {"n_tokens", static_cast<int32_t>(e.tokens.size())},
                    {"size_bytes", sz},
                    {"storage", e.blob ? e.blob->storage() : "ram"},
                    {"reuse_count", e.reuse_count},
                    {"pinned", e.pinned},
                    {"insert_order", e.insert_order},
                },
            });
        }
    }
    std::sort(blocks_raw.begin(), blocks_raw.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    json blocks = json::array();
    for (auto& [_, b] : blocks_raw) {
        blocks.push_back(std::move(b));
    }
    for (const auto& [_, ckpts] : recr_ckpts_) {
        recr_cnt += ckpts.size();
        for (const auto& [__, c] : ckpts) {
            recr_b += c.blob ? c.blob->size_bytes() : 0;
            ram_b += c.blob ? c.blob->ram_bytes() : 0;
            vram_b += c.blob ? c.blob->vram_bytes() : 0;
        }
    }
    json curve = json::object();
    for (const auto& [k, v] : probe_curve_) {
        curve[std::to_string(k)] = v;
    }
    const double hit_ratio = total_prompt_tokens_ > 0
        ? static_cast<double>(total_cached_tokens_) / static_cast<double>(total_prompt_tokens_)
        : 0.0;
    return json{
        {"mode", "hybrid_rerope"},
        {"storage", storage_},
        {"ram_bytes", ram_b},
        {"vram_bytes", vram_b},
        {"n_ctx", ctx_->n_ctx()},
        {"n_ctx_seq", ctx_->n_ctx_seq()},
        {"n_seq_max", ctx_->n_seq_max()},
        {"memory_can_shift", ctx_->memory_can_shift()},
        {"replay_window", replay_window_.has_value() ? json(*replay_window_) : json(nullptr)},
        {"probe_curve", curve},
        {"split_restores", split_restores_},
        {"exact_prefix_restores", exact_prefix_restores_},
        {"recurrent_checkpoints", recr_cnt},
        {"recurrent_checkpoint_bytes", recr_b},
        {"task_count", tasks_.size()},
        {"total_entries", tot_e},
        {"total_bytes", tot_b},
        {"max_bytes", pruning_.max_bytes},
        {"total_evicted_entries", total_evicted_entries_},
        {"total_evicted_bytes", total_evicted_bytes_},
        {"ghost_entries", ghosts_.size()},
        {"requests_prepared", requests_prepared_},
        {"total_prompt_tokens", total_prompt_tokens_},
        {"total_cached_tokens", total_cached_tokens_},
        {"cache_hit_ratio", hit_ratio},
        {"blocks", std::move(blocks)},
    }.dump();
}

} // namespace covas
