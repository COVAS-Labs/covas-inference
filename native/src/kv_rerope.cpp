#include "covas/kv_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <tuple>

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

ChunkKvCacheManager::ChunkKvCacheManager(
    std::shared_ptr<Context> ctx,
    CachePruningConfig pruning,
    int32_t max_tokens_per_chunk,
    std::string storage,
    bool hybrid
)
    : ctx_(std::move(ctx)),
      pruning_(pruning),
      max_tokens_per_chunk_(max_tokens_per_chunk),
      storage_(std::move(storage)),
      hybrid_(hybrid) {
    if (!ctx_) {
        throw std::invalid_argument("ReRopeKvCacheManager requires non-null Context");
    }
    if (storage_ != "ram" && storage_ != "vram") {
        throw std::invalid_argument("storage must be 'ram' or 'vram'");
    }
    if (max_tokens_per_chunk_ < 0) throw std::invalid_argument("max_tokens_per_chunk must be >= 0");
    if (!ctx_->kv_unified()) throw std::invalid_argument("ReRopeKvCacheManager requires kv_unified=True");
    if (ctx_->n_seq_max() < 2) throw std::invalid_argument("ReRopeKvCacheManager requires n_seq_max >= 2");
    const ModelInfo info = ctx_->model()->info();
    if (!hybrid && (info.is_recurrent || info.is_hybrid)) {
        throw std::runtime_error("ReRopeKvCacheManager does not support recurrent or hybrid models");
    }
    if (!ctx_->memory_can_shift()) {
        throw std::runtime_error("Context memory does not support KV RoPE position shifting");
    }
    n_swa_ = hybrid ? 0 : info.n_swa;
}

ReRopeKvCacheManager::ReRopeKvCacheManager(
    std::shared_ptr<Context> ctx,
    CachePruningConfig pruning,
    int32_t max_tokens_per_chunk,
    std::string storage
) : ChunkKvCacheManager(std::move(ctx), pruning, max_tokens_per_chunk, std::move(storage), false) {
}

ChunkKvCacheManager::~ChunkKvCacheManager() {
    clear();
}

std::vector<PromptSegment> ChunkKvCacheManager::effective_segments(const CompiledPrompt& prompt) const {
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
                false,
            });
            ++chunk_idx;
        }
    }
    return out;
}

std::pair<uint64_t, uint64_t> ChunkKvCacheManager::total_usage() const {
    uint64_t entries = 0;
    uint64_t bytes = 0;
    for (const auto& [_, t] : tasks_) {
        entries += t.size();
        for (const auto& [__, e] : t) {
            bytes += e.blob ? e.blob->size_bytes() : 0;
        }
    }
    return {entries, bytes};
}

double ChunkKvCacheManager::pressure_for(
    uint64_t entries,
    uint64_t bytes,
    uint64_t max_b,
    uint64_t max_e
) const {
    const double pb = max_b > 0 ? static_cast<double>(bytes) / static_cast<double>(max_b) : 0.0;
    const double pe = max_e > 0 ? static_cast<double>(entries) / static_cast<double>(max_e) : 0.0;
    return std::max(pb, pe);
}

void CacheUsage::touch(int64_t seq, double wall, double mono) {
    if (last_used_seq == seq) return;
    if (first_inserted_seq == 0) {
        first_inserted_seq = seq;
        first_inserted_at = wall;
        first_inserted_mono = mono;
    } else {
        ++reuse_count;
    }
    last_used_seq = seq;
    last_used_at = wall;
    last_used_mono = mono;
}

double CacheUsage::score(const CachePruningConfig& config, int64_t seq, double mono) const {
    auto windows = [&](double since, int64_t request) {
        const double seconds = config.recency_half_life_seconds;
        const double requests = config.recency_half_life_requests;
        return std::max(seconds > 0 ? (mono - since) / seconds : 0.0,
                        requests > 0 ? (seq - request) / requests : 0.0);
    };
    const double idle = windows(last_used_mono, last_used_seq);
    const double age = std::max(1.0, windows(first_inserted_mono, first_inserted_seq));
    return std::exp2(-std::min(idle, 500.0)) *
        (config.recency_weight + config.frequency_weight * std::log2(1.0 + reuse_count / age));
}

void ChunkKvCacheManager::trim_ghosts() {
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

int32_t ChunkKvCacheManager::decode_chunked(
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

PrefillResult ReRopeKvCacheManager::prefill(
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
    res.mode = "rerope";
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
        return res;
    }

    const double now_wall = now_wall_s();
    const double now_mono = now_mono_s();
    ++access_seq_;

    auto& task = tasks_[task_hash];

    const auto segs = effective_segments(prompt);
    const int32_t staging_seq = (seq_id == 0) ? 1 : 0;

    // Plan hit/miss per segment (respecting pos=0 attention-sink guard)
    std::vector<int32_t> seg_starts(segs.size(), 0);
    std::vector<Entry*> seg_hits(segs.size(), nullptr);
    int32_t cursor = 0;
    int32_t plan_cached = 0;
    int32_t plan_decode = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
        seg_starts[i] = cursor;
        const int32_t sl = static_cast<int32_t>(segs[i].tokens.size());
        Entry* hit = nullptr;
        if (segs[i].cacheable && !segs[i].content_hash.empty()) {
            auto it = task.find(segs[i].content_hash);
            if (it != task.end() && it->second.matches(segs[i], cursor)) {
                hit = &it->second;
            }
        }
        seg_hits[i] = hit;
        if (hit) {
            plan_cached += sl;
        } else {
            plan_decode += sl;
        }
        cursor += sl;
    }

    if (on_event) {
        json segs_json = json::array();
        int32_t plan_hits = 0;
        int32_t plan_misses = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            const int32_t sl = static_cast<int32_t>(segs[i].tokens.size());
            const bool is_hit = seg_hits[i] != nullptr;
            if (is_hit) ++plan_hits; else ++plan_misses;
            const std::string bid = segs[i].content_hash.empty()
                ? std::string{}
                : (task_hash + ":" + segs[i].content_hash);
            segs_json.push_back({
                {"index", static_cast<int32_t>(i)},
                {"id", bid},
                {"name", segs[i].name},
                {"role", segs[i].role},
                {"msg_hash", segs[i].content_hash},
                {"start_pos", seg_starts[i]},
                {"end_pos", seg_starts[i] + sl},
                {"n_tokens", sl},
                {"status", is_hit ? "hit" : (segs[i].cacheable ? "miss" : "uncacheable")},
                {"shift", is_hit ? (seg_starts[i] - seg_hits[i]->base_pos) : 0},
                {"rerope_shift", is_hit ? (seg_starts[i] - seg_hits[i]->base_pos) : 0},
                {"reuse_count", is_hit ? seg_hits[i]->usage.reuse_count : 0},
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

    // Execute: restore hits & decode misses in order (keeping pending runs batched)
    bool needs_rerope_flush = false;
    std::vector<int32_t> pending_tokens;
    int32_t pending_start = 0;
    std::vector<NewSegmentRef> pending_new_segs;
    std::unordered_map<std::string, bool> seen_new;

    auto flush_pending = [&](bool is_final) -> int32_t {
        if (pending_tokens.empty()) {
            return 0;
        }
        if (needs_rerope_flush) {
            const auto t_r = steady_clock_t::now();
            ctx_->kv_update(false);
            res.cache_rerope_ms += elapsed_ms(t_r);
            needs_rerope_flush = false;
        }
        double dec_ms = 0.0;
        const int32_t rc = decode_chunked(
            pending_tokens,
            pending_start,
            seq_id,
            is_final,
            cancel_flag,
            dec_ms,
            on_event,
            task_tag,
            res.decoded_tokens,
            plan_decode
        );
        res.prefill_decode_ms += dec_ms;
        if (rc != 0) {
            return rc;
        }
        res.decoded_tokens += static_cast<int32_t>(pending_tokens.size());
        pending_tokens.clear();

        // Mid-prompt SWA pre-capture before later positions overwrite the SWA window
        if (n_swa_ > 0 && !is_final && !pending_new_segs.empty()) {
            for (const auto& nr : pending_new_segs) {
                if (res.pre_serialized_kv.count(nr.segment.content_hash)) {
                    continue;
                }
                ctx_->kv_seq_rm(staging_seq, -1, -1);
                ctx_->kv_seq_cp(seq_id, staging_seq, nr.start_pos, nr.end_pos);
                const auto b = ctx_->kv_seq_bounds(staging_seq);
                if (!b.empty && b.pos_min == nr.start_pos && b.pos_max == nr.end_pos - 1) {
                    res.pre_serialized_kv[nr.segment.content_hash] =
                        ctx_->state_seq_save_blob(staging_seq, LLAMA_STATE_SEQ_FLAGS_NONE, storage_);
                }
                ctx_->kv_seq_rm(staging_seq, -1, -1);
            }
        }
        pending_new_segs.clear();
        return 0;
    };

    for (size_t i = 0; i < segs.size(); ++i) {
        const auto& seg = segs[i];
        const int32_t s_pos = seg_starts[i];
        const int32_t sl = static_cast<int32_t>(seg.tokens.size());
        const int32_t e_pos = s_pos + sl;
        Entry* hit = seg_hits[i];

        if (hit != nullptr) {
            const int32_t rc = flush_pending(false);
            if (rc == 2) {
                res.aborted = true;
                res.prefill_total_ms = elapsed_ms(t_start);
                return res;
            }
            const int32_t delta = s_pos - hit->base_pos;
            const auto t_res = steady_clock_t::now();
            ctx_->kv_seq_rm(staging_seq, -1, -1);
            ctx_->state_seq_load_blob(staging_seq, *hit->blob, LLAMA_STATE_SEQ_FLAGS_NONE);
            if (delta != 0) {
                ctx_->kv_seq_add(staging_seq, -1, -1, delta);
                needs_rerope_flush = true;
            }
            ctx_->kv_seq_cp(staging_seq, seq_id, -1, -1);
            ctx_->kv_seq_rm(staging_seq, -1, -1);
            const double r_ms = elapsed_ms(t_res);
            res.cache_restore_ms += r_ms;

            hit->usage.touch(access_seq_, now_wall, now_mono);
            res.cached_tokens += sl;
            ++res.cache_hits;
            res.segments.push_back(SegmentCacheEvent{
                static_cast<int32_t>(i),
                seg.name,
                seg.role,
                seg.content_hash,
                s_pos,
                e_pos,
                sl,
                "hit",
                delta,
                hit->base_pos,
                hit->usage.reuse_count,
                hit->blob ? hit->blob->size_bytes() : 0,
                r_ms,
                false,
                hit->usage.first_inserted_at, hit->usage.last_used_at,
            });
        } else {
            if (pending_tokens.empty()) {
                pending_start = s_pos;
            }
            pending_tokens.insert(pending_tokens.end(), seg.tokens.begin(), seg.tokens.end());
            const bool is_c = seg.cacheable && !seg.content_hash.empty();
            if (is_c) {
                ++res.cache_misses;
                if (!seen_new[seg.content_hash]) {
                    seen_new[seg.content_hash] = true;
                    NewSegmentRef nr{seg, s_pos, e_pos};
                    res.new_segments.push_back(nr);
                    pending_new_segs.push_back(std::move(nr));
                }
            }
            res.segments.push_back(SegmentCacheEvent{
                static_cast<int32_t>(i),
                seg.name,
                seg.role,
                seg.content_hash,
                s_pos,
                e_pos,
                sl,
                is_c ? "miss" : "uncacheable",
                0,
                is_c ? std::optional<int32_t>(s_pos) : std::nullopt,
                0,
                0,
                0.0,
                false,
            });
        }
    }

    if (!pending_tokens.empty()) {
        const int32_t rc = flush_pending(true);
        if (rc == 2) {
            res.aborted = true;
            res.prefill_total_ms = elapsed_ms(t_start);
            return res;
        }
        if (rc == 1) {
            throw std::runtime_error(
                "Context KV cache full while prefilling " + std::to_string(n_total) +
                " tokens (n_ctx=" + std::to_string(max_ctx) + "). Increase Context Size in Setup."
            );
        }
    } else {
        // The last segment hit. Re-evaluate one token for output logits.
        if (needs_rerope_flush) {
            const auto t_r = steady_clock_t::now();
            ctx_->kv_update(false);
            res.cache_rerope_ms += elapsed_ms(t_r);
        }
        ctx_->kv_seq_rm(seq_id, n_total - 1, -1);
        const auto t_d = steady_clock_t::now();
        ctx_->decode_tokens({tokens.back()}, n_total - 1, seq_id, true);
        res.prefill_decode_ms += elapsed_ms(t_d);
        res.decoded_tokens += 1;
        if (res.cached_tokens > 0) {
            res.cached_tokens -= 1;
        }
    }

    res.prefill_total_ms = elapsed_ms(t_start);
    ++requests_prepared_;
    total_prompt_tokens_ += static_cast<uint64_t>(n_total);
    total_cached_tokens_ += static_cast<uint64_t>(res.cached_tokens);

    if (on_event) {
        const double hit_pct = n_total > 0 ? (100.0 * res.cached_tokens / n_total) : 0.0;
        const double eff_tps = res.prefill_total_ms > 0.0 ? (n_total / (res.prefill_total_ms / 1000.0)) : 0.0;
        on_event(json{
            {"type", "pp_done"},
            {"task_hash", task_hash},
            {"task_tag", task_tag},
            {"cached_tokens", res.cached_tokens},
            {"decoded_tokens", res.decoded_tokens},
            {"hit_pct", std::round(hit_pct * 100.0) / 100.0},
            {"restore_ms", std::round(res.cache_restore_ms * 100.0) / 100.0},
            {"rope_ms", std::round(res.cache_rerope_ms * 100.0) / 100.0},
            {"decode_ms", std::round(res.prefill_decode_ms * 100.0) / 100.0},
            {"total_ms", std::round(res.prefill_total_ms * 100.0) / 100.0},
            {"effective_tps", std::round(eff_tps * 10.0) / 10.0},
        }.dump());
    }

    return res;
}

void ChunkKvCacheManager::commit_tokens(int32_t, const std::vector<int32_t>&) {}

FinalizeResult ChunkKvCacheManager::finalize_request(
    const PrefillResult& result,
    const EventCallback& on_event
) {
    FinalizeResult fin;
    if (result.aborted || result.task_hash.empty() || !result.cache_enabled) {
        ctx_->kv_clear(false);
        return fin;
    }
    auto task_it = tasks_.find(result.task_hash);
    if (task_it == tasks_.end()) {
        ctx_->kv_clear(false);
        return fin;
    }
    auto& task = task_it->second;
    const auto t0 = steady_clock_t::now();
    const double now_wall = now_wall_s();
    const double now_mono = now_mono_s();
    const int32_t scratch_seq = (result.seq_id == 0) ? 1 : 0;

    std::vector<Entry> pending;
    auto stage = [&](Entry entry) {
        if (!entry.blob || entry.blob->size_bytes() == 0) return;
        const std::string key = result.task_hash + ":" + entry.msg_hash;
        if (auto ghost = ghosts_.find(key); ghost != ghosts_.end()) {
            entry.usage = ghost->second;
        }
        entry.usage.touch(access_seq_, now_wall, now_mono);
        entry.insert_order = ++insert_order_;
        pending.push_back(std::move(entry));
    };
    for (const auto& nr : result.new_segments) {
        const auto& seg = nr.segment;
        if (seg.content_hash.empty()) continue;
        auto existing = task.find(seg.content_hash);
        if (existing != task.end() && existing->second.matches(seg, nr.start_pos)) continue;
        std::shared_ptr<StateBlob> blob;
        if (auto pre_it = result.pre_serialized_kv.find(seg.content_hash);
            pre_it != result.pre_serialized_kv.end() && pre_it->second) {
            if (!hybrid_) ctx_->kv_seq_rm(result.seq_id, nr.start_pos, nr.end_pos);
            blob = pre_it->second;
        } else {
            ctx_->kv_seq_rm(scratch_seq, -1, -1);
            ctx_->kv_seq_cp(result.seq_id, scratch_seq, nr.start_pos, nr.end_pos);
            if (!hybrid_) ctx_->kv_seq_rm(result.seq_id, nr.start_pos, nr.end_pos);
            if (n_swa_ > 0) {
                const auto b = ctx_->kv_seq_bounds(scratch_seq);
                if (b.empty || b.pos_min != nr.start_pos || b.pos_max != nr.end_pos - 1) {
                    ctx_->kv_seq_rm(scratch_seq, -1, -1);
                    continue;
                }
            }
            const auto t_ser = steady_clock_t::now();
            const auto flags = hybrid_ ? LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
            blob = ctx_->state_seq_save_blob(scratch_seq, flags, storage_);
            fin.cache_serialize_ms += elapsed_ms(t_ser);
            ctx_->kv_seq_rm(scratch_seq, -1, -1);
        }

        Entry entry{seg.content_hash, seg.name, seg.role, seg.tokens, std::move(blob), nr.start_pos};
        if (existing != task.end()) {
            // A later position cannot supply the attention sink. Keep the newly decoded copy.
            entry.usage = existing->second.usage;
            task.erase(existing);
        }
        stage(std::move(entry));
    }
    for (const auto& checkpoint : result.checkpoints) {
        if (!task.contains(checkpoint.key)) {
            stage(Entry{checkpoint.key, {}, {}, {}, checkpoint.blob, checkpoint.end_pos,
                        checkpoint.chunk_hashes});
        }
    }
    ctx_->kv_clear(false);

    const auto pr = make_room(std::nullopt, std::nullopt, "", result.task_hash, pending);
    json stored_items = json::array();
    auto& task_ref = tasks_[result.task_hash];
    for (auto& entry : pending) {
        if (!entry.blob) continue;
        const auto key = entry.msg_hash;
        const auto id = result.task_hash + ":" + key;
        ghosts_.erase(id);
        const uint64_t size = entry.blob->size_bytes();
        ++fin.stored_entries;
        fin.stored_bytes += size;
        if (!entry.is_checkpoint()) {
            fin.stored_blocks.emplace(key, FinalizeResult::StoredBlock{
                size, entry.usage.first_inserted_at, entry.usage.last_used_at
            });
            stored_items.push_back(json{
                {"id", id},
                {"task_hash", result.task_hash},
                {"task_tag", result.task_hash.substr(0, 12)},
                {"msg_hash", key},
                {"name", entry.name},
                {"role", entry.role},
                {"n_tokens", entry.tokens.size()},
                {"size_bytes", size},
                {"storage", entry.blob->storage()},
                {"reuse_count", entry.usage.reuse_count},
                {"pinned", false},
                {"insert_order", entry.insert_order},
            });
        }
        task_ref.emplace(key, std::move(entry));
    }

    fin.evicted_entries = pr.evicted_entries;
    fin.evicted_bytes = pr.evicted_bytes;
    fin.cache_prune_ms = pr.prune_ms;

    auto [tot_e, tot_b] = total_usage();
    fin.cache_total_entries = static_cast<int32_t>(tot_e);
    fin.cache_total_bytes = tot_b;
    fin.cache_pressure = pressure_for(tot_e, tot_b, pruning_.max_bytes, pruning_.max_entries);
    fin.task_entry_count = static_cast<int32_t>(task_ref.size());
    for (const auto& [_, e] : task_ref) {
        fin.task_total_bytes += e.blob ? e.blob->size_bytes() : 0;
    }
    if (task_ref.empty()) tasks_.erase(result.task_hash);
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
            {"cache_pressure", fin.cache_pressure},
            {"store_ms", std::round(fin.cache_store_ms * 100.0) / 100.0},
        }.dump());
    }

    return fin;
}

PruneResult ChunkKvCacheManager::prune(
    std::optional<uint64_t> target_bytes,
    std::optional<uint64_t> max_entries,
    const std::string& task_hash,
    bool /*include_pinned*/
) {
    std::vector<Entry> pending;
    return make_room(target_bytes, max_entries, task_hash, "", pending);
}

PruneResult ChunkKvCacheManager::make_room(
    std::optional<uint64_t> bytes, std::optional<uint64_t> entries, const std::string& task_filter,
    const std::string& incoming_task, std::vector<Entry>& pending
) {
    const auto start = steady_clock_t::now();
    auto [count, size] = total_usage();
    PruneResult res;
    res.pressure_before = pressure_for(count, size, pruning_.max_bytes, pruning_.max_entries);
    if (!bytes && !entries) {
        if (pruning_.max_bytes) bytes = pruning_.max_bytes;
        if (pruning_.max_entries) entries = pruning_.max_entries;
    }

    // Rank pending and resident state together before writing anything. A large
    // checkpoint that cannot fit leaves room for smaller, lower-ranked chunks.
    uint64_t incoming_bytes = 0;
    for (const auto& entry : pending) incoming_bytes += entry.blob->size_bytes();
    const bool over_budget = (bytes && size + incoming_bytes > *bytes) ||
                             (entries && count + pending.size() > *entries);
    if (over_budget) {
        struct Candidate {
            double score;
            std::string task;
            Entry* entry;
            bool incoming;
        };
        std::vector<Candidate> candidates;
        const double now = now_mono_s();
        auto rank = [&](const std::string& th, Entry& entry, bool incoming) {
            candidates.push_back({entry.usage.score(pruning_, access_seq_, now), th, &entry, incoming});
        };
        for (auto& [th, task] : tasks_) {
            if (!task_filter.empty() && task_filter != th) continue;
            for (auto& [_, entry] : task) rank(th, entry, false);
        }
        for (auto& entry : pending) rank(incoming_task, entry, true);
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return std::tie(a.score, a.entry->usage.last_used_seq, a.entry->insert_order) >
                   std::tie(b.score, b.entry->usage.last_used_seq, b.entry->insert_order);
        });
        uint64_t kept_bytes = 0;
        uint64_t kept_count = 0;
        for (const auto& candidate : candidates) {
            auto& entry = *candidate.entry;
            const auto entry_size = entry.blob->size_bytes();
            if ((!bytes || kept_bytes + entry_size <= *bytes) && (!entries || kept_count < *entries)) {
                kept_bytes += entry_size;
                ++kept_count;
                continue;
            }
            const auto id = candidate.task + ":" + entry.msg_hash;
            ghosts_[id] = entry.usage;
            entry.blob->release();
            entry.blob.reset();
            if (candidate.incoming) continue;
            --count;
            size -= entry_size;
            ++res.evicted_entries;
            res.evicted_bytes += entry_size;
            res.evicted_hashes.push_back(entry.msg_hash);
            res.evicted_ids.push_back(id);
            auto& task = tasks_.at(candidate.task);
            task.erase(res.evicted_hashes.back());
            if (task.empty()) tasks_.erase(candidate.task);
        }
        trim_ghosts();
    }
    total_evicted_entries_ += res.evicted_entries;
    total_evicted_bytes_ += res.evicted_bytes;
    if (res.evicted_entries) ++prune_count_;
    res.remaining_entries = static_cast<int32_t>(count);
    res.remaining_bytes = size;
    res.pressure_after = pressure_for(count, size, pruning_.max_bytes, pruning_.max_entries);
    if (over_budget) res.prune_ms = elapsed_ms(start);
    return res;
}

void ChunkKvCacheManager::clear(std::optional<int32_t> seq_id, const std::string& task_hash) {
    if (!task_hash.empty()) {
        tasks_.erase(task_hash);
        const auto prefix = task_hash + ":";
        std::erase_if(ghosts_, [&](const auto& ghost) { return ghost.first.starts_with(prefix); });
    } else if (seq_id.has_value()) {
        ctx_->kv_seq_rm(*seq_id, -1, -1);
    } else {
        ctx_->kv_clear(false);
        tasks_.clear();
        ghosts_.clear();
    }
}

bool ChunkKvCacheManager::move_block(const std::string& task_hash, const std::string& msg_hash,
                                      const std::string& storage, int32_t staging_seq_id) {
    auto& blob = tasks_.at(task_hash).at(msg_hash).blob;
    return blob->move_to(storage, *ctx_, staging_seq_id);
}

std::string ChunkKvCacheManager::stats_json() const {
    const double now = now_mono_s();
    auto [tot_e, tot_b] = total_usage();
    uint64_t checkpoint_bytes = 0;
    json checkpoints = json::array();
    uint64_t ram_b = 0;
    uint64_t vram_b = 0;
    std::vector<std::pair<int64_t, json>> blocks_raw;
    for (const auto& [th, t] : tasks_) {
        const std::string tag = th.substr(0, std::min<size_t>(12, th.size()));
        for (const auto& [_, e] : t) {
            const uint64_t sz = e.blob ? e.blob->size_bytes() : 0;
            ram_b += e.blob ? e.blob->ram_bytes() : 0;
            vram_b += e.blob ? e.blob->vram_bytes() : 0;
            if (e.is_checkpoint()) {
                checkpoint_bytes += sz;
                checkpoints.push_back({
                    {"task_hash", th}, {"prefix_hash", e.msg_hash.substr(5)},
                    {"end_pos", e.base_pos}, {"reuse_count", e.usage.reuse_count},
                    {"last_used_seq", e.usage.last_used_seq}, {"size_bytes", sz},
                });
                continue;
            }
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
                    {"reuse_count", e.usage.reuse_count},
                    {"pinned", false},
                    {"base_pos", e.base_pos},
                    {"first_inserted_at", e.usage.first_inserted_at},
                    {"last_used_at", e.usage.last_used_at},
                    {"retention_score", e.usage.score(pruning_, access_seq_, now)},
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

    const double hit_ratio = total_prompt_tokens_ > 0
        ? static_cast<double>(total_cached_tokens_) / static_cast<double>(total_prompt_tokens_)
        : 0.0;
    json stats = {
        {"mode", mode_name()},
        {"storage", storage_},
        {"ram_bytes", ram_b},
        {"vram_bytes", vram_b},
        {"n_ctx", ctx_->n_ctx()},
        {"n_ctx_seq", ctx_->n_ctx_seq()},
        {"n_seq_max", ctx_->n_seq_max()},
        {"kv_unified", ctx_->kv_unified()},
        {"memory_can_shift", ctx_->memory_can_shift()},
        {"max_tokens_per_chunk", max_tokens_per_chunk_},
        {"task_count", tasks_.size()},
        {"total_entries", tot_e},
        {"total_bytes", tot_b},
        {"max_bytes", pruning_.max_bytes},
        {"max_entries", pruning_.max_entries},
        {"target_ratio", pruning_.target_ratio},
        {"cache_pressure", std::round(pressure_for(tot_e, tot_b, pruning_.max_bytes, pruning_.max_entries) * 10000.0) / 10000.0},
        {"total_evicted_entries", total_evicted_entries_},
        {"total_evicted_bytes", total_evicted_bytes_},
        {"ghost_entries", ghosts_.size()},
        {"prune_count", prune_count_},
        {"requests_prepared", requests_prepared_},
        {"total_prompt_tokens", total_prompt_tokens_},
        {"total_cached_tokens", total_cached_tokens_},
        {"cache_hit_ratio", hit_ratio},
        {"blocks", std::move(blocks)},
    };
    if (hybrid_) {
        stats["replay_window"] = replay_window_ ? json(*replay_window_) : json(nullptr);
        stats["probe_curve"] = json::object();
        for (const auto& [k, v] : probe_curve_) stats["probe_curve"][std::to_string(k)] = v;
        stats["split_restores"] = split_restores_;
        stats["exact_prefix_restores"] = exact_prefix_restores_;
        stats["recurrent_checkpoints"] = checkpoints.size();
        stats["recurrent_checkpoint_bytes"] = checkpoint_bytes;
        stats["checkpoints"] = std::move(checkpoints);
    }
    return stats.dump();
}

} // namespace covas
