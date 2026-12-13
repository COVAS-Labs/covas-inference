#include "covas/kv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>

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

PrefixKvCacheManager::PrefixKvCacheManager(
    std::shared_ptr<Context> ctx,
    CachePruningConfig pruning,
    std::string storage,
    bool enable_checkpoints,
    int32_t max_slot_checkpoints,
    bool enable_prefix_snapshots
)
    : ctx_(std::move(ctx)),
      pruning_(pruning),
      storage_(std::move(storage)),
      enable_checkpoints_(enable_checkpoints && max_slot_checkpoints > 0),
      max_slot_checkpoints_(max_slot_checkpoints),
      enable_prefix_snapshots_(enable_prefix_snapshots) {
    if (!ctx_) {
        throw std::invalid_argument("PrefixKvCacheManager requires non-null Context");
    }
    const ModelInfo info = ctx_->model()->info();
    is_recurrent_ = info.is_recurrent;
    is_hybrid_ = info.is_hybrid;
    n_swa_ = info.n_swa;
    needs_partial_checkpoints_ = is_recurrent_ || is_hybrid_ || (n_swa_ > 0 && !ctx_->swa_full());
}

PrefixKvCacheManager::~PrefixKvCacheManager() {
    clear();
}

void PrefixKvCacheManager::capture_checkpoint(int32_t seq_id) {
    if (!enable_checkpoints_ || !needs_partial_checkpoints_) {
        return;
    }
    auto& slot = slots_[seq_id];
    if (slot.tokens.empty()) {
        return;
    }
    const auto b = ctx_->kv_seq_bounds(seq_id);
    if (b.empty) {
        return;
    }
    const int32_t n_tok = static_cast<int32_t>(slot.tokens.size());
    const std::string phash = hash_tokens(slot.tokens);
    for (auto& c : slot.checkpoints) {
        if (c.n_tokens == n_tok) {
            if (c.prefix_hash == phash) {
                c.usage.touch(access_seq_, now_wall_s(), now_mono_s());
                return;
            }
            // Equal-length checkpoint from a different branch: replace it.
            auto blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
            if (!blob || blob->size_bytes() == 0) {
                return;
            }
            if (c.blob) c.blob->release();
            c.pos_min = b.pos_min;
            c.pos_max = b.pos_max;
            c.prefix_hash = phash;
            c.blob = std::move(blob);
            c.flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
            c.usage = {};
            c.usage.touch(access_seq_, now_wall_s(), now_mono_s());
            ++checkpoints_captured_;
            return;
        }
    }
    auto blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
    if (!blob || blob->size_bytes() == 0) {
        return;
    }
    slot.checkpoints.push_back(SlotCheckpoint{
        n_tok, b.pos_min, b.pos_max, phash, std::move(blob), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, {}
    });
    slot.checkpoints.back().usage.touch(access_seq_, now_wall_s(), now_mono_s());
    std::sort(slot.checkpoints.begin(), slot.checkpoints.end(), [](const auto& a, const auto& b) {
        return a.n_tokens < b.n_tokens;
    });
    while (static_cast<int32_t>(slot.checkpoints.size()) > max_slot_checkpoints_) {
        const auto now = now_mono_s();
        const auto victim = std::min_element(slot.checkpoints.begin(), slot.checkpoints.end(),
            [&](const auto& a, const auto& b) {
                return a.usage.score(pruning_, access_seq_, now) < b.usage.score(pruning_, access_seq_, now);
            });
        slot.checkpoints.erase(victim);
    }
    ++checkpoints_captured_;
}

void PrefixKvCacheManager::capture_snapshot(
    int32_t seq_id,
    const std::string& task_hash,
    const std::string& label
) {
    if (!enable_prefix_snapshots_) {
        return;
    }
    auto& slot = slots_[seq_id];
    if (slot.tokens.empty()) {
        return;
    }
    const std::string phash = hash_tokens(slot.tokens);
    if (auto it = snapshots_.find(phash); it != snapshots_.end()) {
        it->second.usage.touch(access_seq_, now_wall_s(), now_mono_s());
        return;
    }
    auto blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_NONE, storage_);
    if (!blob || blob->size_bytes() == 0) {
        return;
    }
    ++insert_order_;
    snapshots_[phash] = SnapshotEntry{
        phash, task_hash, label, slot.tokens, std::move(blob), insert_order_, {}
    };
    snapshots_[phash].usage.touch(access_seq_, now_wall_s(), now_mono_s());
    ++snapshots_stored_;
}

PrefillResult PrefixKvCacheManager::prefill(
    const CompiledPrompt& prompt,
    int32_t seq_id,
    bool use_cache,
    const std::atomic<bool>* cancel_flag,
    const EventCallback&
) {
    const auto t_start = steady_clock_t::now();
    const auto& tokens = prompt.tokens;
    const int32_t n_total = static_cast<int32_t>(tokens.size());

    PrefillResult res;
    res.seq_id = seq_id;
    res.prompt_tokens = n_total;
    res.task_hash = prompt.task_hash;
    res.mode = "prefix";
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

    auto& slot = slots_[seq_id];
    slot.seq_id = seq_id;
    const double now_w = now_wall_s();
    if (slot.first_inserted_at == 0.0) {
        slot.first_inserted_at = now_w;
    }
    slot.last_used_at = now_w;

    auto discard_checkpoints_after = [&](int32_t keep_n) {
        auto it = slot.checkpoints.begin();
        while (it != slot.checkpoints.end()) {
            if (it->n_tokens > keep_n) {
                if (it->blob) it->blob->release();
                it = slot.checkpoints.erase(it);
            } else {
                ++it;
            }
        }
    };

    const char* source = "kv_prefix";
    int32_t matched = 0;
    if (!use_cache) {
        ctx_->kv_seq_rm(seq_id, -1, -1);
        slot.tokens.clear();
        discard_checkpoints_after(0);
    } else {
        ++access_seq_;
        const double now_m = now_mono_s();
        const size_t max_lcp = std::min(slot.tokens.size(), tokens.size());
        size_t lcp = 0;
        while (lcp < max_lcp && slot.tokens[lcp] == tokens[lcp]) {
            ++lcp;
        }
        if (lcp == tokens.size() && lcp > 0) {
            --lcp; // keep at least 1 token to decode for output logits
        }

        // The live slot and every remaining checkpoint share the same prefix.
        const SlotCheckpoint* best_ck = nullptr;
        for (auto& c : slot.checkpoints) {
            if (c.n_tokens <= 0 || c.n_tokens > static_cast<int32_t>(lcp)) continue;
            if (c.prefix_hash != hash_tokens({tokens.begin(), tokens.begin() + c.n_tokens})) continue;
            c.usage.touch(access_seq_, now_w, now_m);
            best_ck = &c;
        }
        if (lcp > 0 && lcp < slot.tokens.size()) {
            // Removing the suffix cannot bring overwritten sliding-window cells back.
            const bool missing_window = n_swa_ > 0 && !ctx_->swa_full() &&
                ctx_->kv_seq_bounds(seq_id).pos_min > std::max(0, static_cast<int32_t>(lcp) - n_swa_ + 1);
            if (!missing_window && ctx_->kv_seq_rm(seq_id, static_cast<int32_t>(lcp), -1)) {
                slot.tokens.resize(lcp);
                matched = static_cast<int32_t>(lcp);
                discard_checkpoints_after(matched);
            } else {
                // Rollback via partial checkpoint whose prefix_hash matches tokens[0..n_tokens)
                if (best_ck && best_ck->blob) {
                    const auto t_r = steady_clock_t::now();
                    ctx_->state_seq_load_blob(seq_id, *best_ck->blob, best_ck->flags);
                    ctx_->kv_seq_rm(seq_id, best_ck->n_tokens, -1);
                    res.cache_restore_ms += elapsed_ms(t_r);
                    slot.tokens.resize(static_cast<size_t>(best_ck->n_tokens));
                    matched = best_ck->n_tokens;
                    discard_checkpoints_after(matched);
                    source = "kv_checkpoint";
                    ++checkpoints_restored_;
                } else {
                    ctx_->kv_seq_rm(seq_id, -1, -1);
                    slot.tokens.clear();
                    discard_checkpoints_after(0);
                    matched = 0;
                }
            }
        } else if (lcp == slot.tokens.size()) {
            matched = static_cast<int32_t>(lcp);
        } else {
            ctx_->kv_seq_rm(seq_id, -1, -1);
            slot.tokens.clear();
            discard_checkpoints_after(0);
            matched = 0;
        }

        // Try prefix snapshot if it beats live match
        if (enable_prefix_snapshots_) {
            SnapshotEntry* best_snap = nullptr;
            for (auto& [_, snap] : snapshots_) {
                const int32_t sn = static_cast<int32_t>(snap.tokens.size());
                if (sn < n_total &&
                    std::equal(snap.tokens.begin(), snap.tokens.end(), tokens.begin())) {
                    snap.usage.touch(access_seq_, now_w, now_m);
                    if (sn > matched && (!best_snap || sn > static_cast<int32_t>(best_snap->tokens.size()))) {
                        best_snap = &snap;
                    }
                }
            }
            if (best_snap && best_snap->blob) {
                const auto t_r = steady_clock_t::now();
                ctx_->kv_seq_rm(seq_id, -1, -1);
                ctx_->state_seq_load_blob(seq_id, *best_snap->blob, LLAMA_STATE_SEQ_FLAGS_NONE);
                res.cache_restore_ms += elapsed_ms(t_r);
                slot.tokens = best_snap->tokens;
                matched = static_cast<int32_t>(best_snap->tokens.size());
                discard_checkpoints_after(0);
                source = "kv_snapshot";
                ++snapshots_restored_;
            }
        }
    }

    // Decode uncached suffix [matched .. n_total)
    const int32_t first_end = (!prompt.segments.empty() && prompt.segments[0].cacheable)
        ? static_cast<int32_t>(prompt.segments[0].tokens.size())
        : 0;
    int32_t pos = matched;
    const auto decode_range = [&](int32_t to_pos, bool output_last) -> bool {
        if (to_pos <= pos) {
            return true;
        }
        const size_t step = std::max<size_t>(1, std::min<size_t>(ctx_->n_ubatch(), ctx_->n_batch()));
        while (pos < to_pos) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                res.aborted = true;
                return false;
            }
            const int32_t next_p = std::min(to_pos, pos + static_cast<int32_t>(step));
            std::vector<int32_t> slice(tokens.begin() + pos, tokens.begin() + next_p);
            const auto t_d = steady_clock_t::now();
            const int32_t rc = ctx_->decode_tokens(slice, pos, seq_id, output_last && next_p == to_pos);
            res.prefill_decode_ms += elapsed_ms(t_d);
            if (rc == 2) {
                res.aborted = true;
                return false;
            }
            if (rc != 0) {
                // Invalidate uncertain slot state so subsequent valid requests start cleanly.
                ctx_->kv_seq_rm(seq_id, -1, -1);
                slot.tokens.clear();
                discard_checkpoints_after(0);
                throw std::runtime_error(
                    "Context KV cache full while prefilling " + std::to_string(n_total) +
                    " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
                );
            }
            slot.tokens.insert(slot.tokens.end(), slice.begin(), slice.end());
            res.decoded_tokens += next_p - pos;
            pos = next_p;
        }
        return true;
    };

    if (use_cache && first_end > pos && first_end < n_total) {
        if (!decode_range(first_end, false)) {
            return res;
        }
        capture_checkpoint(seq_id);
        capture_snapshot(seq_id, prompt.task_hash, "task_root");
    }
    // Save the last cacheable boundary before the generation suffix. Recurrent
    // models cannot rewind the prompt-end state to recompute the final logits.
    if (use_cache && enable_checkpoints_ && needs_partial_checkpoints_) {
        int32_t end = 0;
        int32_t last_cacheable = 0;
        for (const auto& seg : prompt.segments) {
            end += static_cast<int32_t>(seg.tokens.size());
            if (seg.cacheable) last_cacheable = end;
        }
        if (last_cacheable > pos && last_cacheable < n_total) {
            if (!decode_range(last_cacheable, false)) return res;
            capture_checkpoint(seq_id);
        }
    }
    if (!decode_range(n_total, true)) {
        return res;
    }
    if (use_cache) {
        capture_checkpoint(seq_id);
    }

    if (matched > 0) {
        SegmentCacheEvent hit;
        hit.name = source;
        hit.status = "hit";
        hit.n_tokens = hit.end_pos = matched;
        hit.restore_ms = res.cache_restore_ms;
        res.segments.push_back(hit);
        ++res.cache_hits;
    }
    SegmentCacheEvent suffix;
    suffix.index = res.cache_hits;
    suffix.name = "prompt_suffix";
    suffix.start_pos = matched;
    suffix.end_pos = n_total;
    suffix.n_tokens = n_total - matched;
    suffix.status = use_cache ? "miss" : "uncacheable";
    res.segments.push_back(suffix);
    res.cache_misses = use_cache ? 1 : 0;
    res.cached_tokens = matched;
    res.prefill_total_ms = elapsed_ms(t_start);
    ++requests_prepared_;
    total_prompt_tokens_ += static_cast<uint64_t>(n_total);
    total_cached_tokens_ += static_cast<uint64_t>(matched);
    return res;
}

void PrefixKvCacheManager::commit_tokens(int32_t seq_id, const std::vector<int32_t>& new_tokens) {
    auto& slot = slots_[seq_id];
    slot.tokens.insert(slot.tokens.end(), new_tokens.begin(), new_tokens.end());
}

FinalizeResult PrefixKvCacheManager::finalize_request(const PrefillResult&, const EventCallback&) {
    FinalizeResult fin;
    const auto pr = prune();
    fin.evicted_entries = pr.evicted_entries;
    fin.evicted_bytes = pr.evicted_bytes;
    fin.cache_prune_ms = pr.prune_ms;
    fin.cache_total_entries = pr.remaining_entries;
    fin.cache_total_bytes = pr.remaining_bytes;
    return fin;
}

PruneResult PrefixKvCacheManager::prune(
    std::optional<uint64_t> target_bytes,
    std::optional<uint64_t> max_entries,
    const std::string& task_hash,
    bool /*include_pinned*/
) {
    const auto t0 = steady_clock_t::now();
    if (!target_bytes && !max_entries) {
        if (pruning_.max_bytes) target_bytes = pruning_.max_bytes;
        if (pruning_.max_entries) max_entries = pruning_.max_entries;
    }
    uint64_t cur_e = snapshots_.size();
    uint64_t cur_b = 0;
    for (const auto& [_, s] : snapshots_) {
        cur_b += s.blob ? s.blob->size_bytes() : 0;
    }
    PruneResult res;
    res.remaining_entries = static_cast<int32_t>(cur_e);
    res.remaining_bytes = cur_b;
    if ((!target_bytes || cur_b <= *target_bytes) && (!max_entries || cur_e <= *max_entries)) {
        res.prune_ms = elapsed_ms(t0);
        return res;
    }
    const auto now = now_mono_s();
    std::vector<std::pair<double, std::string>> cands;
    for (const auto& [k, s] : snapshots_) {
        if (!task_hash.empty() && s.task_hash != task_hash) continue;
        cands.emplace_back(s.usage.score(pruning_, access_seq_, now), k);
    }
    std::sort(cands.begin(), cands.end());
    for (const auto& [_, k] : cands) {
        if ((!target_bytes || cur_b <= *target_bytes) && (!max_entries || cur_e <= *max_entries)) {
            break;
        }
        auto it = snapshots_.find(k);
        if (it == snapshots_.end()) continue;
        const uint64_t sz = it->second.blob ? it->second.blob->size_bytes() : 0;
        if (it->second.blob) it->second.blob->release();
        snapshots_.erase(it);
        --cur_e;
        cur_b = cur_b >= sz ? (cur_b - sz) : 0;
        ++res.evicted_entries;
        res.evicted_bytes += sz;
        ++total_evicted_entries_;
        total_evicted_bytes_ += sz;
    }
    if (res.evicted_entries > 0) ++prune_count_;
    res.remaining_entries = static_cast<int32_t>(cur_e);
    res.remaining_bytes = cur_b;
    res.prune_ms = elapsed_ms(t0);
    return res;
}

void PrefixKvCacheManager::clear(
    std::optional<int32_t> seq_id,
    const std::string& task_hash
) {
    if (!task_hash.empty()) {
        for (auto it = snapshots_.begin(); it != snapshots_.end();) {
            if (it->second.task_hash == task_hash) {
                if (it->second.blob) it->second.blob->release();
                it = snapshots_.erase(it);
            } else {
                ++it;
            }
        }
        return;
    }
    if (seq_id.has_value()) {
        ctx_->kv_seq_rm(*seq_id, -1, -1);
        if (auto it = slots_.find(*seq_id); it != slots_.end()) {
            for (auto& c : it->second.checkpoints) {
                if (c.blob) c.blob->release();
            }
            slots_.erase(it);
        }
        return;
    }
    ctx_->kv_clear(false);
    for (auto& [_, slot] : slots_) {
        for (auto& c : slot.checkpoints) {
            if (c.blob) c.blob->release();
        }
    }
    for (auto& [_, snap] : snapshots_) {
        if (snap.blob) snap.blob->release();
    }
    slots_.clear();
    snapshots_.clear();
}

bool PrefixKvCacheManager::move_snapshot(const std::string& prefix_hash, const std::string& storage, int32_t staging_seq_id) {
    auto& blob = snapshots_.at(prefix_hash).blob;
    return blob->move_to(storage, *ctx_, staging_seq_id);
}

std::string PrefixKvCacheManager::stats_json() const {
    json active = json::array();
    json snapshots = json::array();
    for (const auto& [id, slot] : slots_) {
        if (!slot.tokens.empty()) active.push_back(id);
    }
    for (const auto& [key, snap] : snapshots_) {
        snapshots.push_back({{"prefix_hash", key}, {"task_hash", snap.task_hash},
                             {"storage", snap.blob->storage()}, {"reuse_count", snap.usage.reuse_count}});
    }
    uint64_t snap_b = 0;
    uint64_t ram_b = 0;
    uint64_t vram_b = 0;
    for (const auto& [_, s] : snapshots_) {
        snap_b += s.blob ? s.blob->size_bytes() : 0;
        ram_b += s.blob ? s.blob->ram_bytes() : 0;
        vram_b += s.blob ? s.blob->vram_bytes() : 0;
    }
    for (const auto& [_, slot] : slots_) {
        for (const auto& c : slot.checkpoints) {
            ram_b += c.blob ? c.blob->ram_bytes() : 0;
            vram_b += c.blob ? c.blob->vram_bytes() : 0;
        }
    }
    const double hit_ratio = total_prompt_tokens_ > 0
        ? static_cast<double>(total_cached_tokens_) / static_cast<double>(total_prompt_tokens_)
        : 0.0;
    return json{
        {"mode", "prefix"},
        {"active_slots", std::move(active)},
        {"memory_capabilities", {
            {"n_swa", n_swa_}, {"swa_full", ctx_->swa_full()},
            {"has_partial_swa", n_swa_ > 0 && !ctx_->swa_full()},
            {"needs_partial_checkpoints", needs_partial_checkpoints_},
        }},
        {"snapshots", std::move(snapshots)},
        {"total_entries", snapshots_.size()},
        {"total_bytes", snap_b},
        {"max_bytes", pruning_.max_bytes},
        {"max_entries", pruning_.max_entries},
        {"storage", storage_},
        {"ram_bytes", ram_b},
        {"vram_bytes", vram_b},
        {"n_ctx", ctx_->n_ctx()},
        {"n_ctx_seq", ctx_->n_ctx_seq()},
        {"n_seq_max", ctx_->n_seq_max()},
        {"requests_prepared", requests_prepared_},
        {"total_prompt_tokens", total_prompt_tokens_},
        {"total_cached_tokens", total_cached_tokens_},
        {"hit_ratio", hit_ratio},
        {"checkpoints_captured", checkpoints_captured_},
        {"checkpoints_restored", checkpoints_restored_},
        {"snapshots_stored", snapshots_stored_},
        {"snapshots_restored", snapshots_restored_},
        {"snapshot_entries", snapshots_.size()},
        {"snapshot_bytes", snap_b},
        {"evicted_entries", total_evicted_entries_},
        {"evicted_bytes", total_evicted_bytes_},
    }.dump();
}

} // namespace covas
