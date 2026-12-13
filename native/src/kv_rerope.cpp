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

ReRopeKvCacheManager::ReRopeKvCacheManager(
    std::shared_ptr<Context> ctx,
    CachePruningConfig pruning,
    int32_t max_tokens_per_chunk,
    std::string storage
)
    : ctx_(std::move(ctx)),
      pruning_(pruning),
      max_tokens_per_chunk_(max_tokens_per_chunk),
      storage_(std::move(storage)) {
    if (!ctx_) {
        throw std::invalid_argument("ReRopeKvCacheManager requires non-null Context");
    }
    if (storage_ != "ram" && storage_ != "vram") {
        throw std::invalid_argument("storage must be 'ram' or 'vram'");
    }
    if (!ctx_->kv_unified() || ctx_->n_seq_max() < 2) {
        throw std::runtime_error("ReRopeKvCacheManager requires kv_unified=true and n_seq_max>=2");
    }
    const ModelInfo info = ctx_->model()->info();
    if (info.is_recurrent || info.is_hybrid) {
        throw std::runtime_error("ReRopeKvCacheManager does not support recurrent or hybrid models");
    }
    if (!ctx_->memory_can_shift()) {
        throw std::runtime_error("Context memory does not support KV RoPE position shifting");
    }
    n_swa_ = info.n_swa;
}

ReRopeKvCacheManager::~ReRopeKvCacheManager() {
    clear();
}

std::vector<PromptSegment> ReRopeKvCacheManager::effective_segments(const CompiledPrompt& prompt) const {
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

std::pair<uint64_t, uint64_t> ReRopeKvCacheManager::total_usage() const {
    uint64_t entries = 0;
    uint64_t bytes = 0;
    for (const auto& [_, t] : tasks_) {
        entries += t.entries.size();
        for (const auto& [__, e] : t.entries) {
            bytes += e.blob ? e.blob->size_bytes() : 0;
        }
    }
    return {entries, bytes};
}

double ReRopeKvCacheManager::pressure_for(
    uint64_t entries,
    uint64_t bytes,
    uint64_t max_b,
    uint64_t max_e
) const {
    const double pb = max_b > 0 ? static_cast<double>(bytes) / static_cast<double>(max_b) : 0.0;
    const double pe = max_e > 0 ? static_cast<double>(entries) / static_cast<double>(max_e) : 0.0;
    return std::max(pb, pe);
}

double ReRopeKvCacheManager::retention_score(
    const Entry& e,
    const std::string& task_hash,
    double now_mono
) const {
    const double idle_s = std::max(0.0, now_mono - e.last_used_mono);
    const double age_s = std::max(0.0, now_mono - e.first_inserted_mono);
    const int64_t idle_req = std::max<int64_t>(0, access_seq_ - e.last_used_seq);
    const int64_t age_req = std::max<int64_t>(0, access_seq_ - e.first_inserted_seq);

    const double hl_s = pruning_.recency_half_life_seconds;
    const double hl_r = static_cast<double>(pruning_.recency_half_life_requests);
    const double idle_steps = std::max(hl_s > 0.0 ? idle_s / hl_s : 0.0, hl_r > 0.0 ? idle_req / hl_r : 0.0);
    const double life_windows = std::max({1.0, hl_s > 0.0 ? age_s / hl_s : 1.0, hl_r > 0.0 ? age_req / hl_r : 1.0});

    const double recency = std::pow(2.0, -std::min(idle_steps, 500.0));
    int32_t ghost = 0;
    if (auto it = ghosts_.find(task_hash + ":" + e.msg_hash); it != ghosts_.end()) {
        ghost = it->second.reuse_count;
    }
    const double eff_reuse = static_cast<double>(std::max(e.reuse_count, ghost));
    const double reuse_density = eff_reuse / life_windows;
    return recency * (pruning_.recency_weight + pruning_.frequency_weight * std::log2(1.0 + reuse_density));
}

void ReRopeKvCacheManager::record_ghost(const std::string& task_hash, const Entry& e) {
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
    if (g.first_inserted_seq == 0 || (e.first_inserted_seq > 0 && e.first_inserted_seq < g.first_inserted_seq)) {
        g.first_inserted_seq = e.first_inserted_seq;
    }
    g.last_used_at = std::max(g.last_used_at, e.last_used_at);
    g.last_used_mono = std::max(g.last_used_mono, e.last_used_mono);
    g.last_used_seq = std::max(g.last_used_seq, e.last_used_seq);
    ++g.eviction_count;
    trim_ghosts();
}

void ReRopeKvCacheManager::trim_ghosts() {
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

int32_t ReRopeKvCacheManager::decode_chunked(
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
    if (task.task_hash.empty()) {
        task.task_hash = task_hash;
        task.first_inserted_at = now_wall;
    }
    task.last_used_at = now_wall;
    ++task.request_count;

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
            auto it = task.entries.find(segs[i].content_hash);
            if (it != task.entries.end() &&
                static_cast<int32_t>(it->second.tokens.size()) == sl &&
                ((it->second.base_pos == 0) == (cursor == 0))) {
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
                {"reuse_count", is_hit ? seg_hits[i]->reuse_count : 0},
                {"pinned", is_hit ? seg_hits[i]->pinned : segs[i].pinned},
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

            ++hit->reuse_count;
            hit->last_used_at = now_wall;
            hit->last_used_mono = now_mono;
            hit->last_used_seq = access_seq_;
            hit->last_used_task_req = task.request_count;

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
                hit->reuse_count,
                hit->blob ? hit->blob->size_bytes() : 0,
                r_ms,
                false,
            });
        } else {
            if (pending_tokens.empty()) {
                pending_start = s_pos;
            }
            pending_tokens.insert(pending_tokens.end(), seg.tokens.begin(), seg.tokens.end());
            const bool is_c = seg.cacheable && !seg.content_hash.empty();
            if (is_c) {
                ++res.cache_misses;
                if (auto git = ghosts_.find(task_hash + ":" + seg.content_hash); git != ghosts_.end()) {
                    git->second.last_used_at = now_wall;
                    git->second.last_used_mono = now_mono;
                    git->second.last_used_seq = access_seq_;
                }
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
        // All segments hit: re-evaluate last token to populate output logits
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

void ReRopeKvCacheManager::commit_tokens(int32_t, const std::vector<int32_t>&) {}

FinalizeResult ReRopeKvCacheManager::finalize_request(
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
            ctx_->kv_seq_rm(result.seq_id, nr.start_pos, nr.end_pos);
            blob = pre_it->second;
        } else {
            ctx_->kv_seq_rm(scratch_seq, -1, -1);
            ctx_->kv_seq_cp(result.seq_id, scratch_seq, nr.start_pos, nr.end_pos);
            ctx_->kv_seq_rm(result.seq_id, nr.start_pos, nr.end_pos);
            if (n_swa_ > 0) {
                const auto b = ctx_->kv_seq_bounds(scratch_seq);
                if (b.empty || b.pos_min != nr.start_pos || b.pos_max != nr.end_pos - 1) {
                    ctx_->kv_seq_rm(scratch_seq, -1, -1);
                    continue;
                }
            }
            const auto t_ser = steady_clock_t::now();
            blob = ctx_->state_seq_save_blob(scratch_seq, LLAMA_STATE_SEQ_FLAGS_NONE, storage_);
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

        const bool is_pinned = pruning_.pin_task_root &&
            (seg.pinned || seg.content_hash == result.task_hash);
        const std::string blob_storage = blob ? blob->storage() : storage_;
        pending_bytes += sz;
        pending.push_back(PendingAdmit{
            seg.content_hash,
            seg.name,
            seg.role,
            seg.tokens,
            std::move(blob),
            nr.start_pos,
            sz,
            blob_storage,
            is_pinned,
        });
    }

    ctx_->kv_clear(false);

    // Evict BEFORE admitting new entries so space is freed first and newly written chunks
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
        if (!pa.is_pinned) {
            if ((pruning_.max_bytes > 0 && after_b + pa.sz > pruning_.max_bytes) ||
                (pruning_.max_entries > 0 && after_e + 1 > pruning_.max_entries)) {
                if (pa.blob) pa.blob->release();
                continue;
            }
        }
        ++insert_order_;
        int32_t restored_reuse = 0;
        double first_at = now_wall;
        double first_mono = now_mono;
        int64_t first_seq = access_seq_;
        const std::string gkey = result.task_hash + ":" + pa.hash;
        if (auto git = ghosts_.find(gkey); git != ghosts_.end()) {
            restored_reuse = git->second.reuse_count + 1;
            if (git->second.first_inserted_at > 0.0) first_at = git->second.first_inserted_at;
            if (git->second.first_inserted_mono > 0.0) first_mono = git->second.first_inserted_mono;
            if (git->second.first_inserted_seq > 0) first_seq = git->second.first_inserted_seq;
            ghosts_.erase(git);
        }
        task_ref.entries[pa.hash] = Entry{
            pa.hash,
            pa.name,
            pa.role,
            std::move(pa.tokens),
            std::move(pa.blob),
            pa.start_pos,
            restored_reuse,
            first_at,
            now_wall,
            first_mono,
            now_mono,
            first_seq,
            access_seq_,
            task_ref.request_count,
            pa.is_pinned,
            insert_order_,
        };
        ++after_e;
        after_b += pa.sz;
        ++fin.stored_entries;
        fin.stored_bytes += pa.sz;
        stored_items.push_back(json{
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
    fin.cache_pressure = pressure_for(tot_e, tot_b, pruning_.max_bytes, pruning_.max_entries);
    fin.task_entry_count = static_cast<int32_t>(task_ref.entries.size());
    for (const auto& [_, e] : task_ref.entries) {
        fin.task_total_bytes += e.blob ? e.blob->size_bytes() : 0;
    }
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

PruneResult ReRopeKvCacheManager::prune(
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
    res.pressure_before = pressure_for(cur_e, cur_b, lim_b, lim_e);
    res.pressure_after = res.pressure_before;

    const bool over_b = lim_b > 0 && cur_b > lim_b;
    const bool over_e = lim_e > 0 && cur_e > lim_e;
    if (!over_b && !over_e) {
        res.prune_ms = elapsed_ms(t0);
        return res;
    }

    const uint64_t soft_b = lim_b > 0 ? static_cast<uint64_t>(lim_b * pruning_.target_ratio) : 0;
    const uint64_t soft_e = lim_e > 0 ? static_cast<uint64_t>(lim_e * pruning_.target_ratio) : 0;
    const double now_mono = now_mono_s();

    // Per-task byte usage so a single bursty append-only task (e.g. web_search)
    // evicts its own low-reuse chunks before wiping out another active task's cache.
    std::unordered_map<std::string, uint64_t> task_bytes;
    for (const auto& [th, t] : tasks_) {
        uint64_t tb = 0;
        for (const auto& [_, e] : t.entries) {
            tb += e.blob ? e.blob->size_bytes() : 0;
        }
        task_bytes[th] = tb;
    }
    const bool multi_task = tasks_.size() > 1;
    const uint64_t fair_task_b = (multi_task && pruning_.max_bytes > 0)
        ? (pruning_.max_bytes / std::max<size_t>(2, tasks_.size()))
        : 0;

    struct Cand {
        int tier;
        double score;
        int64_t last_seq;
        std::string thash;
        std::string mhash;
    };
    std::vector<Cand> cands;
    for (const auto& [th, t] : tasks_) {
        if (!task_hash.empty() && th != task_hash) {
            continue;
        }
        const bool task_over_share = fair_task_b > 0 && task_bytes[th] > fair_task_b;
        for (const auto& [mh, e] : t.entries) {
            if (e.pinned && !include_pinned) {
                continue;
            }
            const int64_t t_idle = std::max<int64_t>(0, t.request_count - e.last_used_task_req);
            // Don't treat a proven reused chunk (e.g. tool definitions alternating on/off)
            // as "dead" after a single turn of absence; wait until 4+ turns absent.
            const bool is_dead = (t_idle >= 4) || (t_idle >= 1 && e.reuse_count == 0);
            int tier = 0;
            if (e.pinned) {
                tier = 5;
            } else if (is_dead) {
                tier = 0; // dead chunk
            } else if (e.reuse_count == 0) {
                tier = task_over_share ? 1 : 2; // never-reused live chunk (overflowing task first)
            } else {
                tier = task_over_share ? 3 : 4; // proven reused chunk (overflowing task first)
            }
            cands.push_back({tier, retention_score(e, th, now_mono), e.last_used_seq, th, mh});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return std::tie(a.tier, a.score, a.last_seq) < std::tie(b.tier, b.score, b.last_seq);
    });

    for (const auto& c : cands) {
        const bool need_soft = (soft_b > 0 && cur_b > soft_b) || (soft_e > 0 && cur_e > soft_e);
        const bool need_hard = (lim_b > 0 && cur_b > lim_b) || (lim_e > 0 && cur_e > lim_e);
        if (c.tier == 0 ? !need_soft : !need_hard) {
            continue;
        }
        auto tit = tasks_.find(c.thash);
        if (tit == tasks_.end()) {
            continue;
        }
        auto eit = tit->second.entries.find(c.mhash);
        if (eit == tit->second.entries.end()) {
            continue;
        }
        const uint64_t sz = eit->second.blob ? eit->second.blob->size_bytes() : 0;
        record_ghost(c.thash, eit->second);
        if (eit->second.blob) {
            eit->second.blob->release();
        }
        tit->second.entries.erase(eit);
        ++tit->second.evicted_entries;
        tit->second.evicted_bytes += sz;
        ++total_evicted_entries_;
        total_evicted_bytes_ += sz;
        --cur_e;
        cur_b = cur_b >= sz ? (cur_b - sz) : 0;
        ++res.evicted_entries;
        res.evicted_bytes += sz;
        res.evicted_hashes.push_back(c.mhash);
        res.evicted_ids.push_back(c.thash + ":" + c.mhash);
        if (tit->second.entries.empty()) {
            tasks_.erase(tit);
        }
    }
    if (res.evicted_entries > 0) {
        ++prune_count_;
    }

    res.remaining_entries = static_cast<int32_t>(cur_e);
    res.remaining_bytes = cur_b;
    res.pressure_after = pressure_for(cur_e, cur_b, lim_b, lim_e);
    res.prune_ms = elapsed_ms(t0);
    return res;
}

void ReRopeKvCacheManager::clear(
    std::optional<int32_t> seq_id,
    const std::string& task_hash
) {
    if (!task_hash.empty()) {
        if (auto it = tasks_.find(task_hash); it != tasks_.end()) {
            for (auto& [_, e] : it->second.entries) {
                if (e.blob) {
                    e.blob->release();
                }
            }
            tasks_.erase(it);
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
            if (e.blob) {
                e.blob->release();
            }
        }
    }
    tasks_.clear();
    ghosts_.clear();
}

std::string ReRopeKvCacheManager::stats_json() const {
    auto [tot_e, tot_b] = total_usage();
    uint64_t ram_b = 0;
    uint64_t vram_b = 0;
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

    const double hit_ratio = total_prompt_tokens_ > 0
        ? static_cast<double>(total_cached_tokens_) / static_cast<double>(total_prompt_tokens_)
        : 0.0;
    return json{
        {"mode", "rerope"},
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
        {"blocks", blocks},
    }.dump();
}

} // namespace covas
