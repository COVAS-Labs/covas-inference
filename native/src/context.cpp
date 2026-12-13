#include "covas/context.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "covas/backend.hpp"
#include "llama.h"

namespace covas {
namespace {

enum llama_flash_attn_type parse_flash_attn_type(int32_t mode) {
    switch (mode) {
        case -1: return LLAMA_FLASH_ATTN_TYPE_AUTO;
        case 0:  return LLAMA_FLASH_ATTN_TYPE_DISABLED;
        case 1:  return LLAMA_FLASH_ATTN_TYPE_ENABLED;
        default:
            throw std::invalid_argument("Invalid flash_attn mode: must be -1, 0, or 1");
    }
}

bool covas_abort_callback(void* user_data) {
    auto* flag = static_cast<std::atomic<bool>*>(user_data);
    return flag != nullptr && flag->load(std::memory_order_relaxed);
}

} // namespace

Context::Context(std::shared_ptr<Model> model, const ContextConfig& config)
    : model_(std::move(model)),
      abort_flag_(std::make_unique<std::atomic<bool>>(false)),
      kv_unified_(config.kv_unified),
      swa_full_(config.swa_full),
      gpu_yield_ms_(config.gpu_yield_ms) {
    if (!model_) {
        throw std::invalid_argument("Context requires a non-null Model");
    }
    if (config.n_batch == 0) {
        throw std::invalid_argument("n_batch must be > 0");
    }
    if (config.n_ubatch == 0) {
        throw std::invalid_argument("n_ubatch must be > 0");
    }
    if (config.n_seq_max == 0) {
        throw std::invalid_argument("n_seq_max must be > 0");
    }

    llama_context_params params = llama_context_default_params();
    params.n_ctx = config.n_ctx;
    params.n_batch = config.n_batch;
    params.n_ubatch = config.n_ubatch;
    params.n_seq_max = config.n_seq_max;
    if (config.n_threads > 0) {
        params.n_threads = config.n_threads;
    }
    if (config.n_threads_batch > 0) {
        params.n_threads_batch = config.n_threads_batch;
    }
    params.flash_attn_type = parse_flash_attn_type(config.flash_attn);
    params.offload_kqv = config.offload_kqv;
    params.kv_unified = config.kv_unified;
    params.swa_full = config.swa_full;
    params.type_k = parse_kv_cache_type(config.type_k);
    params.type_v = parse_kv_cache_type(config.type_v);
    params.embeddings = config.embeddings;
    params.no_perf = config.no_perf;
    params.abort_callback = covas_abort_callback;
    params.abort_callback_data = abort_flag_.get();

    ctx_ = llama_init_from_model(model_->raw(), params);
    if (!ctx_) {
        throw std::runtime_error("Failed to create llama_context");
    }

    batch_ = llama_batch_ext_init(ctx_);
    if (!batch_) {
        llama_free(ctx_);
        ctx_ = nullptr;
        throw std::runtime_error("Failed to allocate llama_batch_ext");
    }
}

Context::~Context() {
    if (batch_) {
        llama_batch_ext_free(batch_);
        batch_ = nullptr;
    }
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
}

llama_memory_t Context::require_memory() const {
    llama_memory_t mem = llama_get_memory(ctx_);
    if (!mem) {
        throw std::runtime_error("Context has no KV/recurrent memory");
    }
    return mem;
}

int32_t Context::process_entries(enum llama_process_type type, const std::vector<BatchEntry>& entries) {
    if (entries.empty()) {
        return 0;
    }
    const uint32_t max_batch = llama_n_batch(ctx_);
    if (entries.size() > max_batch) {
        throw std::invalid_argument(
            "Batch size " + std::to_string(entries.size()) +
            " exceeds context n_batch " + std::to_string(max_batch)
        );
    }

    const int32_t seq_max = static_cast<int32_t>(llama_n_seq_max(ctx_));
    llama_batch_ext_clear(batch_);

    for (const auto& entry : entries) {
        if (entry.seq_ids.empty()) {
            throw std::invalid_argument("BatchEntry.seq_ids must not be empty");
        }
        const int32_t first_seq = entry.seq_ids[0];
        if (first_seq < 0 || first_seq >= seq_max) {
            throw std::invalid_argument("Invalid seq_id in BatchEntry");
        }

        const int32_t idx = llama_batch_ext_add_token(batch_, first_seq, entry.token);
        if (idx < 0) {
            throw std::invalid_argument(
                "Failed to add token " + std::to_string(entry.token) + " to batch (code " + std::to_string(idx) + ")"
            );
        }

        for (size_t s = 1; s < entry.seq_ids.size(); ++s) {
            const int32_t sid = entry.seq_ids[s];
            if (sid < 0 || sid >= seq_max || !llama_batch_ext_add_seq(batch_, idx, sid)) {
                throw std::invalid_argument("Failed to attach secondary seq_id to batch entry");
            }
        }

        const llama_pos pos = entry.pos;
        if (!llama_batch_ext_set_pos(batch_, idx, &pos)) {
            throw std::runtime_error("Failed to set token position in batch");
        }
        if (!llama_batch_ext_set_output_logits(batch_, idx, entry.output_logits)) {
            throw std::runtime_error("Failed to set output_logits flag in batch");
        }
    }

    const int32_t rc = llama_process(ctx_, type, batch_);
    if (rc < 0) {
        throw std::runtime_error("llama_process failed with error code " + std::to_string(rc));
    }
    if (gpu_yield_ms_ > 0 && rc == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(gpu_yield_ms_));
    }
    return rc;
}

int32_t Context::decode_tokens(
    const std::vector<int32_t>& tokens,
    int32_t start_pos,
    int32_t seq_id,
    bool output_last_logits
) {
    if (tokens.empty()) {
        return 0;
    }
    if (start_pos < 0) {
        throw std::invalid_argument("start_pos must be >= 0");
    }
    const int32_t seq_max = static_cast<int32_t>(llama_n_seq_max(ctx_));
    if (seq_id < 0 || seq_id >= seq_max) {
        throw std::invalid_argument("seq_id out of range: " + std::to_string(seq_id));
    }

    const size_t max_batch = std::max<size_t>(
        1,
        gpu_yield_ms_ > 0 ? llama_n_ubatch(ctx_) : llama_n_batch(ctx_)
    );
    const size_t total = tokens.size();

    for (size_t offset = 0; offset < total; offset += max_batch) {
        if (is_aborted()) {
            return 2;
        }
        const size_t chunk_len = std::min(max_batch, total - offset);
        llama_batch_ext_clear(batch_);

        for (size_t i = 0; i < chunk_len; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch_, seq_id, tokens[offset + i]);
            if (idx < 0) {
                throw std::invalid_argument("Invalid token ID in decode_tokens");
            }
            const llama_pos pos = start_pos + static_cast<int32_t>(offset + i);
            if (!llama_batch_ext_set_pos(batch_, idx, &pos)) {
                throw std::runtime_error("Failed to set token position");
            }
            const bool is_last = (offset + i + 1 == total);
            const bool emit_logits = output_last_logits && is_last;
            if (!llama_batch_ext_set_output_logits(batch_, idx, emit_logits)) {
                throw std::runtime_error("Failed to set output_logits");
            }
        }

        const int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (rc < 0) {
            throw std::runtime_error("llama_process(DECODE) failed with code " + std::to_string(rc));
        }
        if (rc != 0) {
            return rc; // 1 = KV slot full, 2 = aborted
        }
        if (gpu_yield_ms_ > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(gpu_yield_ms_));
        }
    }

    return 0;
}

int32_t Context::decode_batch(const std::vector<BatchEntry>& entries) {
    return process_entries(LLAMA_PROCESS_TYPE_DECODE, entries);
}

int32_t Context::encode_batch(const std::vector<BatchEntry>& entries) {
    return process_entries(LLAMA_PROCESS_TYPE_ENCODE, entries);
}

std::vector<float> Context::get_logits(int32_t output_index) {
    const float* logits = llama_get_logits_ith(ctx_, output_index);
    if (!logits) {
        throw std::runtime_error("No logits available for output_index " + std::to_string(output_index));
    }
    const int32_t n_vocab = llama_vocab_n_tokens(model_->vocab());
    return std::vector<float>(logits, logits + n_vocab);
}

std::vector<TokenLogprob> Context::get_top_logprobs(int32_t output_index, int32_t top_k) {
    if (top_k <= 0) {
        return {};
    }
    const float* logits = llama_get_logits_ith(ctx_, output_index);
    if (!logits) {
        throw std::runtime_error("No logits available for output_index " + std::to_string(output_index));
    }

    const int32_t n_vocab = llama_vocab_n_tokens(model_->vocab());
    if (n_vocab <= 0) {
        return {};
    }

    float max_logit = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }

    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_logit));
    }
    const double log_z = static_cast<double>(max_logit) + std::log(sum_exp);

    const int32_t k = std::min(top_k, n_vocab);
    std::vector<int32_t> indices(static_cast<size_t>(n_vocab));
    std::iota(indices.begin(), indices.end(), 0);

    std::partial_sort(
        indices.begin(),
        indices.begin() + k,
        indices.end(),
        [logits](int32_t a, int32_t b) { return logits[a] > logits[b]; }
    );

    std::vector<TokenLogprob> result;
    result.reserve(static_cast<size_t>(k));
    for (int32_t i = 0; i < k; ++i) {
        const int32_t tok = indices[static_cast<size_t>(i)];
        TokenLogprob entry;
        entry.token = tok;
        entry.piece_bytes = model_->token_to_piece(tok, 0, true);
        entry.logprob = static_cast<float>(static_cast<double>(logits[tok]) - log_z);
        result.push_back(std::move(entry));
    }
    return result;
}

void Context::kv_clear(bool clear_data) {
    llama_memory_clear(require_memory(), clear_data);
}

bool Context::kv_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) {
    return llama_memory_seq_rm(require_memory(), seq_id, p0, p1);
}

void Context::kv_seq_cp(int32_t src_seq_id, int32_t dst_seq_id, int32_t p0, int32_t p1) {
    llama_memory_t mem = require_memory();
    if (!kv_unified_ && (p0 > 0 || p1 >= 0)) {
        // Non-unified KV streams in llama.cpp only support full-buffer seq_cp;
        // emulate partial range copies by copying the full stream and trimming ends.
        llama_memory_seq_cp(mem, src_seq_id, dst_seq_id, -1, -1);
        if (p0 > 0) {
            llama_memory_seq_rm(mem, dst_seq_id, 0, p0);
        }
        if (p1 >= 0) {
            llama_memory_seq_rm(mem, dst_seq_id, p1, -1);
        }
        return;
    }
    llama_memory_seq_cp(mem, src_seq_id, dst_seq_id, p0, p1);
}

void Context::kv_seq_keep(int32_t seq_id) {
    llama_memory_seq_keep(require_memory(), seq_id);
}

void Context::kv_seq_add(int32_t seq_id, int32_t p0, int32_t p1, int32_t delta) {
    llama_memory_seq_add(require_memory(), seq_id, p0, p1, delta);
}

void Context::kv_seq_div(int32_t seq_id, int32_t p0, int32_t p1, int32_t divisor) {
    if (divisor <= 1) {
        throw std::invalid_argument("kv_seq_div divisor must be > 1");
    }
    llama_memory_seq_div(require_memory(), seq_id, p0, p1, divisor);
}

int32_t Context::kv_seq_pos_min(int32_t seq_id) const {
    return llama_memory_seq_pos_min(require_memory(), seq_id);
}

int32_t Context::kv_seq_pos_max(int32_t seq_id) const {
    return llama_memory_seq_pos_max(require_memory(), seq_id);
}

KvSeqBounds Context::kv_seq_bounds(int32_t seq_id) const {
    llama_memory_t mem = require_memory();
    const int32_t pmin = llama_memory_seq_pos_min(mem, seq_id);
    const int32_t pmax = llama_memory_seq_pos_max(mem, seq_id);
    KvSeqBounds b;
    b.seq_id = seq_id;
    b.pos_min = pmin;
    b.pos_max = pmax;
    b.empty = (pmin < 0 || pmax < 0);
    return b;
}

bool Context::memory_can_shift() const {
    return llama_memory_can_shift(require_memory());
}

bool Context::kv_update(bool optimize) {
    require_memory();
    return llama_memory_update_ext(ctx_, optimize);
}

size_t Context::state_seq_get_size(int32_t seq_id, uint32_t flags) {
    return llama_state_seq_get_size_ext(ctx_, seq_id, flags);
}

std::vector<uint8_t> Context::state_seq_get_bytes(int32_t seq_id, uint32_t flags) {
    if (llama_get_memory(ctx_) != nullptr) {
        kv_update(false);
    }
    const size_t size = llama_state_seq_get_size_ext(ctx_, seq_id, flags);
    if (size == 0) {
        return {};
    }
    std::vector<uint8_t> buf(size);
    const size_t written = llama_state_seq_get_data_ext(ctx_, buf.data(), buf.size(), seq_id, flags);
    if (written == 0) {
        throw std::runtime_error("Failed to extract sequence state bytes");
    }
    buf.resize(written);
    return buf;
}

size_t Context::state_seq_set_bytes(
    int32_t dest_seq_id,
    const uint8_t* data,
    size_t size,
    uint32_t flags
) {
    if (!data || size == 0) {
        throw std::invalid_argument("State bytes must not be empty");
    }
    const size_t nread = llama_state_seq_set_data_ext(ctx_, data, size, dest_seq_id, flags);
    if (nread == 0) {
        throw std::runtime_error("Failed to restore sequence state bytes");
    }
    return nread;
}

StateBlob::StateBlob(llama_state_device* dev, uint32_t flags) noexcept
    : dev_(dev), flags_(flags) {}

StateBlob::StateBlob(std::vector<uint8_t> host_bytes, uint32_t flags) noexcept
    : host_bytes_(std::move(host_bytes)), flags_(flags) {}

StateBlob::~StateBlob() {
    release();
}

StateBlob::StateBlob(StateBlob&& other) noexcept
    : dev_(other.dev_),
      host_bytes_(std::move(other.host_bytes_)),
      flags_(other.flags_) {
    other.dev_ = nullptr;
}

StateBlob& StateBlob::operator=(StateBlob&& other) noexcept {
    if (this != &other) {
        release();
        dev_ = other.dev_;
        host_bytes_ = std::move(other.host_bytes_);
        flags_ = other.flags_;
        other.dev_ = nullptr;
    }
    return *this;
}

std::string StateBlob::storage() const {
    return is_on_device() ? "vram" : "ram";
}

bool StateBlob::is_on_device() const noexcept {
    return dev_ != nullptr && llama_state_device_is_on_device(dev_);
}

size_t StateBlob::size_bytes() const noexcept {
    if (dev_ != nullptr) {
        return llama_state_device_n_bytes(dev_) + llama_state_device_meta_bytes(dev_);
    }
    return host_bytes_.size();
}

size_t StateBlob::vram_bytes() const noexcept {
    if (dev_ != nullptr && llama_state_device_is_on_device(dev_)) {
        return llama_state_device_n_bytes(dev_);
    }
    return 0;
}

size_t StateBlob::ram_bytes() const noexcept {
    if (dev_ != nullptr) {
        const size_t meta = llama_state_device_meta_bytes(dev_);
        return llama_state_device_is_on_device(dev_)
            ? meta
            : (llama_state_device_n_bytes(dev_) + meta);
    }
    return host_bytes_.size();
}

bool StateBlob::empty() const noexcept {
    return dev_ == nullptr && host_bytes_.empty();
}

bool StateBlob::move_to(const std::string& storage, Context& ctx, int32_t staging_seq_id) {
    if (storage == "ram") return to_ram();
    if (storage != "vram") throw std::invalid_argument("Invalid storage");
    if (staging_seq_id >= 0 && (staging_seq_id >= static_cast<int32_t>(ctx.n_seq_max()) ||
        !ctx.kv_seq_bounds(staging_seq_id).empty)) {
        throw std::invalid_argument("staging_seq_id must reference an empty sequence");
    }
    return to_vram(&ctx, staging_seq_id);
}

bool StateBlob::to_ram() {
    if (dev_ != nullptr) {
        return llama_state_device_to_host(dev_);
    }
    return true;
}

bool StateBlob::to_vram(Context* ctx, int32_t staging_seq_id) {
    if (dev_ != nullptr) {
        return llama_state_device_to_device(dev_);
    }
    if (host_bytes_.empty() || ctx == nullptr || staging_seq_id < 0) {
        return false;
    }
    ctx->kv_seq_rm(staging_seq_id, -1, -1);
    ctx->state_seq_set_bytes(staging_seq_id, host_bytes_.data(), host_bytes_.size(), flags_);
    llama_state_device* new_dev = llama_state_seq_save_device(ctx->raw(), staging_seq_id, flags_);
    ctx->kv_seq_rm(staging_seq_id, -1, -1);
    if (new_dev == nullptr) {
        return false;
    }
    dev_ = new_dev;
    host_bytes_.clear();
    host_bytes_.shrink_to_fit();
    return true;
}

void StateBlob::release() noexcept {
    if (dev_ != nullptr) {
        llama_state_device_free(dev_);
        dev_ = nullptr;
    }
    host_bytes_.clear();
    host_bytes_.shrink_to_fit();
}

std::shared_ptr<StateBlob> Context::state_seq_save_blob(
    int32_t seq_id,
    uint32_t flags,
    const std::string& storage
) {
    if (storage == "vram") {
        if (llama_get_memory(ctx_) != nullptr) {
            kv_update(false);
        }
        // Device snapshots bypass llama_state_seq_get_data_ext's synchronization.
        // Wait for pending decode and RoPE writes before copying the KV tensors.
        llama_synchronize(ctx_);
        llama_state_device* dev = llama_state_seq_save_device(ctx_, seq_id, flags);
        if (dev == nullptr) {
            throw std::runtime_error("Failed to save on-device sequence state blob");
        }
        return std::make_shared<StateBlob>(dev, flags);
    }
    if (storage == "ram") {
        auto bytes = state_seq_get_bytes(seq_id, flags);
        return std::make_shared<StateBlob>(std::move(bytes), flags);
    }
    throw std::invalid_argument("Invalid state blob storage '" + storage + "': expected 'ram' or 'vram'");
}

size_t Context::state_seq_load_blob(
    int32_t dest_seq_id,
    const StateBlob& blob,
    uint32_t flags
) {
    if (blob.empty()) {
        throw std::invalid_argument("StateBlob is empty or already released");
    }
    if (blob.raw_device() != nullptr) {
        llama_synchronize(ctx_);
        const bool ok = llama_state_seq_load_device(ctx_, dest_seq_id, blob.raw_device(), flags);
        if (!ok) {
            throw std::runtime_error("Failed to restore on-device sequence state blob");
        }
        return blob.size_bytes();
    }
    const auto& bytes = blob.raw_host_bytes();
    return state_seq_set_bytes(dest_seq_id, bytes.data(), bytes.size(), flags);
}

size_t Context::state_seq_save_file(
    const std::string& filepath,
    int32_t seq_id,
    const std::vector<int32_t>& tokens
) {
    if (filepath.empty()) {
        throw std::invalid_argument("filepath must not be empty");
    }
    if (llama_get_memory(ctx_) != nullptr) {
        kv_update(false);
    }
    llama_token dummy = 0;
    const llama_token* ptr = tokens.empty() ? &dummy : tokens.data();
    const size_t written = llama_state_seq_save_file(ctx_, filepath.c_str(), seq_id, ptr, tokens.size());
    if (written == 0) {
        throw std::runtime_error("Failed to save sequence state file: " + filepath);
    }
    return written;
}

std::vector<int32_t> Context::state_seq_load_file(const std::string& filepath, int32_t dest_seq_id) {
    if (filepath.empty()) {
        throw std::invalid_argument("filepath must not be empty");
    }

    size_t n_tokens = 0;
    const size_t probe = llama_state_seq_load_file(ctx_, filepath.c_str(), dest_seq_id, nullptr, 0, &n_tokens);
    if (probe == 0) {
        throw std::runtime_error("Failed to inspect sequence state file: " + filepath);
    }

    std::vector<int32_t> tokens(n_tokens);
    llama_token dummy = 0;
    llama_token* out_ptr = tokens.empty() ? &dummy : tokens.data();
    const size_t cap = tokens.empty() ? 1 : tokens.size();

    size_t loaded_count = 0;
    const size_t loaded = llama_state_seq_load_file(
        ctx_,
        filepath.c_str(),
        dest_seq_id,
        out_ptr,
        cap,
        &loaded_count
    );
    if (loaded == 0) {
        throw std::runtime_error("Failed to load sequence state file: " + filepath);
    }
    tokens.resize(loaded_count);
    return tokens;
}

void Context::request_abort() noexcept {
    abort_flag_->store(true, std::memory_order_relaxed);
}

void Context::clear_abort() noexcept {
    abort_flag_->store(false, std::memory_order_relaxed);
}

bool Context::is_aborted() const noexcept {
    return abort_flag_->load(std::memory_order_relaxed);
}

uint32_t Context::n_ctx() const noexcept {
    return llama_n_ctx(ctx_);
}

uint32_t Context::n_ctx_seq() const noexcept {
    return llama_n_ctx_seq(ctx_);
}

uint32_t Context::n_batch() const noexcept {
    return llama_n_batch(ctx_);
}

uint32_t Context::n_ubatch() const noexcept {
    return llama_n_ubatch(ctx_);
}

uint32_t Context::n_seq_max() const noexcept {
    return llama_n_seq_max(ctx_);
}

PerfStats Context::perf() const {
    const llama_perf_context_data raw = llama_perf_context(ctx_);
    PerfStats out;
    out.t_start_ms = raw.t_start_ms;
    out.t_load_ms = raw.t_load_ms;
    out.t_p_eval_ms = raw.t_p_eval_ms;
    out.t_eval_ms = raw.t_eval_ms;
    out.n_p_eval = raw.n_p_eval;
    out.n_eval = raw.n_eval;
    out.n_reused = raw.n_reused;
    return out;
}

void Context::reset_perf() {
    llama_perf_context_reset(ctx_);
}

} // namespace covas
