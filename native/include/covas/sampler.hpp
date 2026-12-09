#pragma once

#include <cstdint>
#include <memory>

#include "covas/context.hpp"
#include "covas/model.hpp"
#include "covas/types.hpp"

namespace covas {

class ChatSession;

/// RAII wrapper around llama.cpp common_sampler (grammar, reasoning budget, penalties, sampling).
class COVAS_API Sampler {
public:
    Sampler(
        std::shared_ptr<Model> model,
        const SamplerConfig& config = {},
        const std::shared_ptr<ChatSession>& chat_session = nullptr
    );
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;
    Sampler(Sampler&&) = delete;
    Sampler& operator=(Sampler&&) = delete;

    /// Sample and accept the next token from `ctx` at `output_index`.
    int32_t sample(Context& ctx, int32_t output_index = -1);

    /// Update stateful samplers (penalties, grammar, reasoning budget) with an externally chosen token.
    void accept(int32_t token);

    /// Reset internal sampler state (grammar cursor, reasoning budget, penalty ring buffer, RNG).
    void reset();

    /// Create an independent copy preserving the sampler configuration and current state.
    std::unique_ptr<Sampler> clone() const;

private:
    struct Impl;
    explicit Sampler(std::unique_ptr<Impl> impl) noexcept;

    std::unique_ptr<Impl> impl_;
};

} // namespace covas
