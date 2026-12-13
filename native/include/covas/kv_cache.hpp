#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "covas/context.hpp"
#include "covas/prompt.hpp"
#include "covas/types.hpp"

namespace covas {

using EventCallback = std::function<void(const std::string& event_json)>;

struct CachePruningConfig {
    uint64_t max_bytes = 0;
    uint64_t max_entries = 0;
    double target_ratio = 0.95;
    double recency_weight = 1.0;
    double frequency_weight = 0.5;
    double recency_half_life_seconds = 300.0;
    int32_t recency_half_life_requests = 32;
    double min_age_seconds = 0.0;
    bool pin_task_root = true;
};

struct SegmentCacheEvent {
    int32_t index = 0;
    std::string name;
    std::string role;
    std::string msg_hash;
    int32_t start_pos = 0;
    int32_t end_pos = 0;
    int32_t n_tokens = 0;
    std::string status; // "hit" | "miss" | "uncacheable"
    int32_t rerope_shift = 0;
    std::optional<int32_t> cached_base_pos;
    int32_t reuse_count = 0;
    uint64_t kv_bytes = 0;
    double restore_ms = 0.0;
    bool stored = false;
};

struct NewSegmentRef {
    PromptSegment segment;
    int32_t start_pos = 0;
    int32_t end_pos = 0;
};

struct PrefillResult {
    int32_t seq_id = 0;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t decoded_tokens = 0;
    std::string task_hash;
    std::string mode;
    bool cache_enabled = true;
    int32_t cache_hits = 0;
    int32_t cache_misses = 0;
    bool aborted = false;
    std::vector<NewSegmentRef> new_segments;
    std::unordered_map<std::string, std::shared_ptr<StateBlob>> pre_serialized_kv;
    std::vector<SegmentCacheEvent> segments;
    double cache_restore_ms = 0.0;
    double cache_rerope_ms = 0.0;
    double prefill_decode_ms = 0.0;
    double prefill_total_ms = 0.0;
};

struct FinalizeResult {
    int32_t stored_entries = 0;
    uint64_t stored_bytes = 0;
    int32_t task_entry_count = 0;
    uint64_t task_total_bytes = 0;
    int32_t evicted_entries = 0;
    uint64_t evicted_bytes = 0;
    int32_t cache_total_entries = 0;
    uint64_t cache_total_bytes = 0;
    double cache_pressure = 0.0;
    double cache_prune_ms = 0.0;
    double cache_serialize_ms = 0.0;
    double cache_store_ms = 0.0;
};

struct PruneResult {
    int32_t evicted_entries = 0;
    uint64_t evicted_bytes = 0;
    std::vector<std::string> evicted_hashes;
    std::vector<std::string> evicted_ids;
    int32_t remaining_entries = 0;
    uint64_t remaining_bytes = 0;
    double pressure_before = 0.0;
    double pressure_after = 0.0;
    double prune_ms = 0.0;
};

/// Abstract interface shared by ReRope, HybridReRope, and Prefix KV cache managers.
class COVAS_API IKvCacheManager {
public:
    virtual ~IKvCacheManager() = default;

    virtual std::string mode_name() const = 0;

    virtual PrefillResult prefill(
        const CompiledPrompt& prompt,
        int32_t seq_id = 0,
        bool use_cache = true,
        const std::atomic<bool>* cancel_flag = nullptr,
        const EventCallback& on_event = nullptr
    ) = 0;

    virtual void commit_tokens(int32_t seq_id, const std::vector<int32_t>& new_tokens) = 0;

    virtual FinalizeResult finalize_request(
        const PrefillResult& result,
        const EventCallback& on_event = nullptr
    ) = 0;

    virtual PruneResult prune(
        std::optional<uint64_t> target_bytes = std::nullopt,
        std::optional<uint64_t> max_entries = std::nullopt,
        const std::string& task_hash = "",
        bool include_pinned = false
    ) = 0;

    virtual void clear(
        std::optional<int32_t> seq_id = std::nullopt,
        const std::string& task_hash = ""
    ) = 0;

    virtual std::string stats_json() const = 0;
};

/// Per-task message/chunk Re-RoPE KV cache with pos=0 sink guard, SWA pre-capture,
/// RAM/VRAM StateBlob storage, and retention-score + ghost-frequency pruning.
class COVAS_API ReRopeKvCacheManager : public IKvCacheManager {
public:
    ReRopeKvCacheManager(
        std::shared_ptr<Context> ctx,
        CachePruningConfig pruning = {},
        int32_t max_tokens_per_chunk = 256,
        std::string storage = "ram"
    );
    ~ReRopeKvCacheManager() override;

    std::string mode_name() const override { return "rerope"; }

    PrefillResult prefill(
        const CompiledPrompt& prompt,
        int32_t seq_id = 0,
        bool use_cache = true,
        const std::atomic<bool>* cancel_flag = nullptr,
        const EventCallback& on_event = nullptr
    ) override;

    void commit_tokens(int32_t seq_id, const std::vector<int32_t>& new_tokens) override;

    FinalizeResult finalize_request(
        const PrefillResult& result,
        const EventCallback& on_event = nullptr
    ) override;

    PruneResult prune(
        std::optional<uint64_t> target_bytes = std::nullopt,
        std::optional<uint64_t> max_entries = std::nullopt,
        const std::string& task_hash = "",
        bool include_pinned = false
    ) override;

    void clear(
        std::optional<int32_t> seq_id = std::nullopt,
        const std::string& task_hash = ""
    ) override;

    std::string stats_json() const override;

private:
    struct Entry {
        std::string msg_hash;
        std::string name;
        std::string role;
        std::vector<int32_t> tokens;
        std::shared_ptr<StateBlob> blob;
        int32_t base_pos = 0;
        int32_t reuse_count = 0;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
        double first_inserted_mono = 0.0;
        double last_used_mono = 0.0;
        int64_t first_inserted_seq = 0;
        int64_t last_used_seq = 0;
        int64_t last_used_task_req = 0;
        bool pinned = false;
        int64_t insert_order = 0;
    };

    struct TaskCache {
        std::string task_hash;
        std::unordered_map<std::string, Entry> entries;
        int64_t request_count = 0;
        uint64_t total_prompt_tokens = 0;
        uint64_t total_cached_tokens = 0;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
        uint64_t evicted_entries = 0;
        uint64_t evicted_bytes = 0;
    };

    std::vector<PromptSegment> effective_segments(const CompiledPrompt& prompt) const;
    double retention_score(const Entry& e, const std::string& task_hash, double now_mono) const;
    std::pair<uint64_t, uint64_t> total_usage() const;
    double pressure_for(uint64_t entries, uint64_t bytes, uint64_t max_b, uint64_t max_e) const;
    int32_t decode_chunked(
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
    );

    std::shared_ptr<Context> ctx_;
    CachePruningConfig pruning_;
    int32_t max_tokens_per_chunk_ = 256;
    std::string storage_ = "ram";
    int32_t n_swa_ = 0;

    struct GhostEntry {
        int32_t reuse_count = 0;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
        double first_inserted_mono = 0.0;
        double last_used_mono = 0.0;
        int64_t first_inserted_seq = 0;
        int64_t last_used_seq = 0;
        int32_t eviction_count = 0;
    };
    static constexpr size_t kMaxGhostEntries = 4096;

    void record_ghost(const std::string& task_hash, const Entry& e);
    void trim_ghosts();

    std::unordered_map<std::string, TaskCache> tasks_;
    std::unordered_map<std::string, GhostEntry> ghosts_;
    uint64_t requests_prepared_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_cached_tokens_ = 0;
    int64_t access_seq_ = 0;
    int64_t insert_order_ = 0;
    uint64_t total_evicted_entries_ = 0;
    uint64_t total_evicted_bytes_ = 0;
    uint64_t prune_count_ = 0;
};

/// Hybrid Attention Re-RoPE (`ATTN_ONLY`) + Recurrent Split-Restore (`PARTIAL_ONLY`) KV cache.
class COVAS_API HybridReRopeKvCacheManager : public IKvCacheManager {
public:
    HybridReRopeKvCacheManager(
        std::shared_ptr<Context> ctx,
        CachePruningConfig pruning = {},
        int32_t max_tokens_per_chunk = 256,
        std::string storage = "ram",
        std::optional<int32_t> replay_window = std::nullopt,
        std::map<int32_t, double> probe_curve = {},
        double decay_threshold = 0.20,
        int32_t max_recr_checkpoints_per_task = 8
    );
    ~HybridReRopeKvCacheManager() override;

    std::string mode_name() const override { return "hybrid_rerope"; }
    int32_t replay_window();

    PrefillResult prefill(
        const CompiledPrompt& prompt,
        int32_t seq_id = 0,
        bool use_cache = true,
        const std::atomic<bool>* cancel_flag = nullptr,
        const EventCallback& on_event = nullptr
    ) override;

    void commit_tokens(int32_t seq_id, const std::vector<int32_t>& new_tokens) override;

    FinalizeResult finalize_request(
        const PrefillResult& result,
        const EventCallback& on_event = nullptr
    ) override;

    PruneResult prune(
        std::optional<uint64_t> target_bytes = std::nullopt,
        std::optional<uint64_t> max_entries = std::nullopt,
        const std::string& task_hash = "",
        bool include_pinned = false
    ) override;

    void clear(
        std::optional<int32_t> seq_id = std::nullopt,
        const std::string& task_hash = ""
    ) override;

    std::string stats_json() const override;

private:
    struct Entry {
        std::string msg_hash;
        std::string name;
        std::string role;
        std::vector<int32_t> tokens;
        std::shared_ptr<StateBlob> blob;
        int32_t base_pos = 0;
        int32_t reuse_count = 0;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
        double first_inserted_mono = 0.0;
        int64_t last_used_seq = 0;
        int64_t last_used_task_req = 0;
        bool pinned = false;
        int64_t insert_order = 0;
    };

    struct RecrCheckpoint {
        std::string anchor_hash;
        std::string prefix_hash;
        std::vector<std::string> chunk_hashes;
        int32_t base_pos_end = 0;
        std::shared_ptr<StateBlob> blob;
        bool pinned = false;
        int64_t last_used_seq = 0;
    };

    struct TaskCache {
        std::string task_hash;
        std::unordered_map<std::string, Entry> entries;
        int64_t request_count = 0;
        uint64_t total_prompt_tokens = 0;
        uint64_t total_cached_tokens = 0;
        uint64_t evicted_entries = 0;
        uint64_t evicted_bytes = 0;
    };

    std::vector<PromptSegment> effective_segments(const CompiledPrompt& prompt) const;
    std::pair<uint64_t, uint64_t> total_usage() const;
    void store_recr_checkpoint(
        const std::string& task_hash,
        const std::string& anchor_hash,
        const std::string& prefix_hash,
        std::vector<std::string> chunk_hashes,
        int32_t base_pos_end,
        std::shared_ptr<StateBlob> blob,
        bool pinned
    );
    void restore_shifted_recr(
        int32_t seq_id,
        int32_t staging_seq,
        const RecrCheckpoint& ckpt,
        int32_t target_pos_end
    );
    int32_t decode_chunked(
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
    );

    std::shared_ptr<Context> ctx_;
    CachePruningConfig pruning_;
    int32_t max_tokens_per_chunk_ = 256;
    std::string storage_ = "ram";
    std::optional<int32_t> replay_window_;
    std::map<int32_t, double> probe_curve_;
    double decay_threshold_ = 0.20;
    int32_t max_recr_checkpoints_per_task_ = 8;

    struct GhostEntry {
        int32_t reuse_count = 0;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
        double first_inserted_mono = 0.0;
        double last_used_mono = 0.0;
        int64_t first_inserted_seq = 0;
        int64_t last_used_seq = 0;
        int32_t eviction_count = 0;
    };
    static constexpr size_t kMaxGhostEntries = 4096;

    void record_ghost(const std::string& task_hash, const Entry& e);
    void trim_ghosts();

    std::unordered_map<std::string, TaskCache> tasks_;
    std::unordered_map<std::string, std::unordered_map<std::string, RecrCheckpoint>> recr_ckpts_;
    std::unordered_map<std::string, GhostEntry> ghosts_;
    uint64_t requests_prepared_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_cached_tokens_ = 0;
    int64_t access_seq_ = 0;
    int64_t insert_order_ = 0;
    uint64_t total_evicted_entries_ = 0;
    uint64_t total_evicted_bytes_ = 0;
    uint64_t prune_count_ = 0;
    uint64_t split_restores_ = 0;
    uint64_t exact_prefix_restores_ = 0;
};

/// Longest-common-prefix KV cache with SWA/recurrent partial checkpoints and prefix snapshots.
class COVAS_API PrefixKvCacheManager : public IKvCacheManager {
public:
    PrefixKvCacheManager(
        std::shared_ptr<Context> ctx,
        CachePruningConfig pruning = {},
        std::string storage = "ram",
        bool enable_checkpoints = true,
        int32_t max_slot_checkpoints = 8,
        bool enable_prefix_snapshots = true
    );
    ~PrefixKvCacheManager() override;

    std::string mode_name() const override { return "prefix"; }

    PrefillResult prefill(
        const CompiledPrompt& prompt,
        int32_t seq_id = 0,
        bool use_cache = true,
        const std::atomic<bool>* cancel_flag = nullptr,
        const EventCallback& on_event = nullptr
    ) override;

    void commit_tokens(int32_t seq_id, const std::vector<int32_t>& new_tokens) override;

    FinalizeResult finalize_request(
        const PrefillResult& result,
        const EventCallback& on_event = nullptr
    ) override;

    PruneResult prune(
        std::optional<uint64_t> target_bytes = std::nullopt,
        std::optional<uint64_t> max_entries = std::nullopt,
        const std::string& task_hash = "",
        bool include_pinned = false
    ) override;

    void clear(
        std::optional<int32_t> seq_id = std::nullopt,
        const std::string& task_hash = ""
    ) override;

    std::string stats_json() const override;

private:
    struct SlotCheckpoint {
        int32_t n_tokens = 0;
        int32_t pos_min = 0;
        int32_t pos_max = -1;
        std::string prefix_hash;
        std::shared_ptr<StateBlob> blob;
        uint32_t flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
        bool pinned = false;
    };

    struct SlotState {
        int32_t seq_id = 0;
        std::vector<int32_t> tokens;
        std::vector<SlotCheckpoint> checkpoints;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
    };

    struct SnapshotEntry {
        std::string prefix_hash;
        std::string task_hash;
        std::string label;
        std::vector<int32_t> tokens;
        std::shared_ptr<StateBlob> blob;
        int32_t reuse_count = 0;
        double first_inserted_at = 0.0;
        double last_used_at = 0.0;
        int64_t last_used_seq = 0;
        int64_t insert_order = 0;
        bool pinned = false;
    };

    void capture_checkpoint(int32_t seq_id, bool pinned);
    void capture_snapshot(int32_t seq_id, const std::string& task_hash, const std::string& label, bool pinned);

    std::shared_ptr<Context> ctx_;
    CachePruningConfig pruning_;
    std::string storage_ = "ram";
    bool enable_checkpoints_ = true;
    int32_t max_slot_checkpoints_ = 8;
    bool enable_prefix_snapshots_ = true;
    bool is_recurrent_ = false;
    bool is_hybrid_ = false;
    int32_t n_swa_ = 0;
    bool needs_partial_checkpoints_ = false;

    std::unordered_map<int32_t, SlotState> slots_;
    std::unordered_map<std::string, SnapshotEntry> snapshots_;
    uint64_t requests_prepared_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_cached_tokens_ = 0;
    int64_t access_seq_ = 0;
    int64_t insert_order_ = 0;
    uint64_t checkpoints_captured_ = 0;
    uint64_t checkpoints_restored_ = 0;
    uint64_t snapshots_stored_ = 0;
    uint64_t snapshots_restored_ = 0;
    uint64_t total_evicted_entries_ = 0;
    uint64_t total_evicted_bytes_ = 0;
    uint64_t prune_count_ = 0;
};

} // namespace covas
