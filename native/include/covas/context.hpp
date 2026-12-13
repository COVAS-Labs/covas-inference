#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "covas/model.hpp"
#include "covas/types.hpp"

struct llama_state_device;

namespace covas {

class Context;

/// Self-contained sequence state snapshot (full, ATTN_ONLY, or PARTIAL_ONLY)
/// backed by either device VRAM (`llama_state_device`) or host RAM, with
/// in-place migration (`to_ram()` / `to_vram()`) and deterministic `release()`.
class COVAS_API StateBlob {
public:
    StateBlob() = default;
    StateBlob(llama_state_device* dev, uint32_t flags) noexcept;
    StateBlob(std::vector<uint8_t> host_bytes, uint32_t flags) noexcept;
    ~StateBlob();

    StateBlob(const StateBlob&) = delete;
    StateBlob& operator=(const StateBlob&) = delete;
    StateBlob(StateBlob&& other) noexcept;
    StateBlob& operator=(StateBlob&& other) noexcept;

    std::string storage() const;
    bool is_on_device() const noexcept;
    size_t size_bytes() const noexcept;
    size_t vram_bytes() const noexcept;
    size_t ram_bytes() const noexcept;
    uint32_t flags() const noexcept { return flags_; }
    bool empty() const noexcept;

    bool move_to(const std::string& storage, Context& ctx, int32_t staging_seq_id = -1);
    bool to_ram();
    bool to_vram(Context* ctx = nullptr, int32_t staging_seq_id = -1);
    void release() noexcept;

    const llama_state_device* raw_device() const noexcept { return dev_; }
    const std::vector<uint8_t>& raw_host_bytes() const noexcept { return host_bytes_; }

private:
    llama_state_device* dev_ = nullptr;
    std::vector<uint8_t> host_bytes_;
    uint32_t flags_ = LLAMA_STATE_SEQ_FLAGS_NONE;
};

/// Non-copyable RAII wrapper around llama_context, reusable llama_batch_ext,
/// KV/memory management primitives, and sequence state serialization.
class COVAS_API Context {
public:
    Context(std::shared_ptr<Model> model, const ContextConfig& config);
    ~Context();

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) = delete;
    Context& operator=(Context&&) = delete;

    /// Decode a contiguous slice of tokens for `seq_id` starting at `start_pos`.
    /// Automatically chunks inputs larger than `n_batch()`.
    /// Returns llama_process status: 0 = ok, 1 = KV slot unavailable, 2 = aborted.
    int32_t decode_tokens(
        const std::vector<int32_t>& tokens,
        int32_t start_pos,
        int32_t seq_id = 0,
        bool output_last_logits = true
    );

    /// Decode an explicit batch of entries (up to `n_batch()` entries).
    int32_t decode_batch(const std::vector<BatchEntry>& entries);

    /// Run encoder pass for an explicit batch (encoder-decoder models).
    int32_t encode_batch(const std::vector<BatchEntry>& entries);

    /// Copy logits vector for the `output_index`-th output token (supports -1 for last).
    std::vector<float> get_logits(int32_t output_index = -1);

    /// Compute top-k log-probabilities (via log-softmax) for the `output_index`-th output.
    std::vector<TokenLogprob> get_top_logprobs(int32_t output_index = -1, int32_t top_k = 5);

    // --- KV Cache / Memory operations ---

    void kv_clear(bool clear_data = false);
    bool kv_seq_rm(int32_t seq_id, int32_t p0 = -1, int32_t p1 = -1);
    void kv_seq_cp(int32_t src_seq_id, int32_t dst_seq_id, int32_t p0 = -1, int32_t p1 = -1);
    void kv_seq_keep(int32_t seq_id);
    void kv_seq_add(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta);
    void kv_seq_div(int32_t seq_id, int32_t p0, int32_t p1, int32_t divisor);
    int32_t kv_seq_pos_min(int32_t seq_id) const;
    int32_t kv_seq_pos_max(int32_t seq_id) const;
    KvSeqBounds kv_seq_bounds(int32_t seq_id) const;
    bool memory_can_shift() const;
    bool kv_update(bool optimize = false);
    bool kv_unified() const noexcept { return kv_unified_; }
    bool swa_full() const noexcept { return swa_full_; }

    // --- Sequence state snapshots (RAM and disk) ---

    size_t state_seq_get_size(int32_t seq_id, uint32_t flags = LLAMA_STATE_SEQ_FLAGS_NONE);
    std::vector<uint8_t> state_seq_get_bytes(int32_t seq_id, uint32_t flags = LLAMA_STATE_SEQ_FLAGS_NONE);
    size_t state_seq_set_bytes(
        int32_t dest_seq_id,
        const uint8_t* data,
        size_t size,
        uint32_t flags = LLAMA_STATE_SEQ_FLAGS_NONE
    );
    std::shared_ptr<StateBlob> state_seq_save_blob(
        int32_t seq_id,
        uint32_t flags = LLAMA_STATE_SEQ_FLAGS_NONE,
        const std::string& storage = "ram"
    );
    size_t state_seq_load_blob(
        int32_t dest_seq_id,
        const StateBlob& blob,
        uint32_t flags = LLAMA_STATE_SEQ_FLAGS_NONE
    );
    size_t state_seq_save_file(
        const std::string& filepath,
        int32_t seq_id,
        const std::vector<int32_t>& tokens
    );
    std::vector<int32_t> state_seq_load_file(
        const std::string& filepath,
        int32_t dest_seq_id
    );

    // --- Execution control & introspection ---

    void request_abort() noexcept;
    void clear_abort() noexcept;
    bool is_aborted() const noexcept;

    uint32_t n_ctx() const noexcept;
    uint32_t n_ctx_seq() const noexcept;
    uint32_t n_batch() const noexcept;
    uint32_t n_ubatch() const noexcept;
    uint32_t n_seq_max() const noexcept;

    PerfStats perf() const;
    void reset_perf();

    std::shared_ptr<Model> model() const noexcept { return model_; }
    llama_context* raw() const noexcept { return ctx_; }

private:
    llama_memory_t require_memory() const;
    int32_t process_entries(enum llama_process_type type, const std::vector<BatchEntry>& entries);

    std::shared_ptr<Model> model_;
    llama_context* ctx_ = nullptr;
    llama_batch_ext* batch_ = nullptr;
    std::unique_ptr<std::atomic<bool>> abort_flag_;
    bool kv_unified_ = false;
    bool swa_full_ = true;
    uint32_t gpu_yield_ms_ = 0;
};

} // namespace covas
