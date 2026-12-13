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

void PrefixKvCacheManager::capture_checkpoint(int32_t seq_id, bool pinned) {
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
                if (pinned) c.pinned = true;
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
            c.pinned = pinned;
            ++checkpoints_captured_;
            return;
        }
    }
    auto blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, storage_);
    if (!blob || blob->size_bytes() == 0) {
        return;
    }
    slot.checkpoints.push_back(SlotCheckpoint{
        n_tok, b.pos_min, b.pos_max, phash, std::move(blob), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, pinned
    });
    std::sort(slot.checkpoints.begin(), slot.checkpoints.end(), [](const auto& a, const auto& b) {
        return a.n_tokens < b.n_tokens;
    });
    while (static_cast<int32_t>(slot.checkpoints.size()) > max_slot_checkpoints_) {
        size_t drop = 0;
        for (size_t i = 0; i < slot.checkpoints.size(); ++i) {
            if (!slot.checkpoints[i].pinned) {
                drop = i;
                break;
            }
        }
        if (slot.checkpoints[drop].blob) {
            slot.checkpoints[drop].blob->release();
        }
        slot.checkpoints.erase(slot.checkpoints.begin() + drop);
    }
    ++checkpoints_captured_;
}

void PrefixKvCacheManager::capture_snapshot(
    int32_t seq_id,
    const std::string& task_hash,
    const std::string& label,
    bool pinned
) {
    if (!enable_prefix_snapshots_) {
        return;
    }
    auto& slot = slots_[seq_id];
    if (slot.tokens.empty()) {
        return;
    }
    const std::string phash = hash_tokens(slot.tokens);
    const double now_w = now_wall_s();
    ++access_seq_;
    if (auto it = snapshots_.find(phash); it != snapshots_.end()) {
        it->second.last_used_at = now_w;
        it->second.last_used_seq = access_seq_;
        if (pinned && pruning_.pin_task_root) {
            it->second.pinned = true;
        }
        return;
    }
    auto blob = ctx_->state_seq_save_blob(seq_id, LLAMA_STATE_SEQ_FLAGS_NONE, storage_);
    if (!blob || blob->size_bytes() == 0) {
        return;
    }
    ++insert_order_;
    snapshots_[phash] = SnapshotEntry{
        phash, task_hash, label, slot.tokens, std::move(blob), 0, now_w, now_w,
        access_seq_, insert_order_, pinned && pruning_.pin_task_root
    };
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

    int32_t matched = 0;
    if (!use_cache) {
        ctx_->kv_seq_rm(seq_id, -1, -1);
        slot.tokens.clear();
        discard_checkpoints_after(0);
    } else {
        const size_t max_lcp = std::min(slot.tokens.size(), tokens.size());
        size_t lcp = 0;
        while (lcp < max_lcp && slot.tokens[lcp] == tokens[lcp]) {
            ++lcp;
        }
        if (lcp == tokens.size() && lcp > 0) {
            --lcp; // keep at least 1 token to decode for output logits
        }

        if (lcp > 0 && lcp < slot.tokens.size()) {
            if (ctx_->kv_seq_rm(seq_id, static_cast<int32_t>(lcp), -1)) {
                slot.tokens.resize(lcp);
                matched = static_cast<int32_t>(lcp);
                discard_checkpoints_after(matched);
            } else {
                // Rollback via partial checkpoint whose prefix_hash matches tokens[0..n_tokens)
                const SlotCheckpoint* best_ck = nullptr;
                for (const auto& c : slot.checkpoints) {
                    if (c.n_tokens > 0 && c.n_tokens <= static_cast<int32_t>(lcp)) {
                        std::vector<int32_t> pref(tokens.begin(), tokens.begin() + c.n_tokens);
                        if (c.prefix_hash == hash_tokens(pref)) {
                            best_ck = &c;
                        }
                    }
                }
                if (best_ck && best_ck->blob) {
                    const auto t_r = steady_clock_t::now();
                    ctx_->state_seq_load_blob(seq_id, *best_ck->blob, best_ck->flags);
                    ctx_->kv_seq_rm(seq_id, best_ck->n_tokens, -1);
                    res.cache_restore_ms += elapsed_ms(t_r);
                    slot.tokens.resize(static_cast<size_t>(best_ck->n_tokens));
                    matched = best_ck->n_tokens;
                    discard_checkpoints_after(matched);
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
                if (sn > matched && sn < n_total &&
                    std::equal(snap.tokens.begin(), snap.tokens.end(), tokens.begin())) {
                    if (!best_snap || sn > static_cast<int32_t>(best_snap->tokens.size())) {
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
                ++best_snap->reuse_count;
                best_snap->last_used_at = now_w;
                ++access_seq_;
                best_snap->last_used_seq = access_seq_;
                ++snapshots_restored_;
            }
        }
    }

    // Decode uncached suffix [matched .. n_total)
    const int32_t pinned_end = (!prompt.segments.empty() && prompt.segments[0].pinned)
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

    if (use_cache && pinned_end > pos && pinned_end < n_total) {
        if (!decode_range(pinned_end, false)) {
            return res;
        }
        capture_checkpoint(seq_id, true);
        capture_snapshot(seq_id, prompt.task_hash, "task_root", true);
    }
    if (!decode_range(n_total, true)) {
        return res;
    }
    if (use_cache) {
        capture_checkpoint(seq_id, false);
    }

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
    bool include_pinned
) {
    const auto t0 = steady_clock_t::now();
    const uint64_t lim_b = target_bytes.value_or(pruning_.max_bytes);
    const uint64_t lim_e = max_entries.value_or(pruning_.max_entries);
    uint64_t cur_e = snapshots_.size();
    uint64_t cur_b = 0;
    for (const auto& [_, s] : snapshots_) {
        cur_b += s.blob ? s.blob->size_bytes() : 0;
    }
    PruneResult res;
    res.remaining_entries = static_cast<int32_t>(cur_e);
    res.remaining_bytes = cur_b;
    if ((lim_b == 0 || cur_b <= lim_b) && (lim_e == 0 || cur_e <= lim_e)) {
        res.prune_ms = elapsed_ms(t0);
        return res;
    }
    std::vector<std::pair<int64_t, std::string>> cands;
    for (const auto& [k, s] : snapshots_) {
        if (!task_hash.empty() && s.task_hash != task_hash) continue;
        if (s.pinned && !include_pinned) continue;
        cands.emplace_back(s.last_used_seq, k);
    }
    std::sort(cands.begin(), cands.end());
    for (const auto& [_, k] : cands) {
        if ((lim_b == 0 || cur_b <= lim_b) && (lim_e == 0 || cur_e <= lim_e)) {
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

std::string PrefixKvCacheManager::stats_json() const {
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
