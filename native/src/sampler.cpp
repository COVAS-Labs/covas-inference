#include "covas/sampler.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "covas/chat.hpp"
#include "llama.h"
#include "sampling.h"

namespace covas {

struct Sampler::Impl {
    std::shared_ptr<Model> model;
    common_sampler* smpl = nullptr;

    Impl(std::shared_ptr<Model> m, common_sampler* s) noexcept
        : model(std::move(m)), smpl(s) {}

    ~Impl() {
        if (smpl) {
            common_sampler_free(smpl);
            smpl = nullptr;
        }
    }
};

Sampler::Sampler(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

Sampler::Sampler(
    std::shared_ptr<Model> model,
    const SamplerConfig& config,
    const std::shared_ptr<ChatSession>& chat_session
) {
    if (!model) {
        throw std::invalid_argument("Sampler requires a non-null Model");
    }
    if (config.temperature < 0.0f) {
        throw std::invalid_argument("temperature must be >= 0");
    }
    if (config.repeat_penalty <= 0.0f) {
        throw std::invalid_argument("repeat_penalty must be > 0");
    }

    const llama_vocab* vocab = model->vocab();
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    common_params_sampling sparams;
    sparams.no_perf = true;
    sparams.seed = config.seed;
    sparams.n_probs = 0;
    sparams.dynatemp_range = 0.0f;
    sparams.penalty_last_n = config.penalty_last_n;
    sparams.penalty_repeat = config.repeat_penalty;
    sparams.penalty_freq = config.frequency_penalty;
    sparams.penalty_present = config.presence_penalty;

    if (!config.logit_bias.empty()) {
        sparams.logit_bias.reserve(config.logit_bias.size());
        for (const auto& [tok, bias] : config.logit_bias) {
            if (tok < 0 || tok >= n_vocab) {
                throw std::out_of_range("logit_bias token out of vocab range");
            }
            sparams.logit_bias.push_back(llama_logit_bias{tok, bias});
        }
    }

    if (config.temperature <= 0.0f) {
        sparams.temp = 0.0f;
        sparams.samplers = {
            COMMON_SAMPLER_TYPE_PENALTIES,
            COMMON_SAMPLER_TYPE_TEMPERATURE,
        };
    } else {
        sparams.temp = config.temperature;
        sparams.min_keep = 1;
        sparams.top_k = config.top_k;
        sparams.typ_p = config.typical_p;
        sparams.top_p = config.top_p;
        sparams.min_p = config.min_p;

        std::vector<enum common_sampler_type> chain;
        chain.push_back(COMMON_SAMPLER_TYPE_PENALTIES);
        if (config.top_k > 0) {
            chain.push_back(COMMON_SAMPLER_TYPE_TOP_K);
        }
        if (config.typical_p > 0.0f && config.typical_p < 1.0f) {
            chain.push_back(COMMON_SAMPLER_TYPE_TYPICAL_P);
        }
        if (config.top_p > 0.0f && config.top_p < 1.0f) {
            chain.push_back(COMMON_SAMPLER_TYPE_TOP_P);
        }
        if (config.min_p > 0.0f) {
            chain.push_back(COMMON_SAMPLER_TYPE_MIN_P);
        }
        chain.push_back(COMMON_SAMPLER_TYPE_TEMPERATURE);
        sparams.samplers = std::move(chain);
    }

    if (chat_session) {
        chat_session->apply_to_sampling_params(&sparams);
    }

    if (!config.grammar.empty()) {
        if (!config.grammar_root.empty() && config.grammar_root != "root") {
            throw std::invalid_argument(
                "Custom grammar_root other than 'root' is not supported by common_sampler"
            );
        }
        sparams.grammar = {COMMON_GRAMMAR_TYPE_USER, config.grammar};
        sparams.grammar_lazy = false;
        sparams.grammar_triggers.clear();
    }

    // Populate reasoning budget tags whenever an explicit budget is active OR when
    // a lazy tool-call grammar needs rbudget to suppress grammar triggers inside <think>...</think>.
    const std::string start_tag = !config.reasoning_budget_start_tag.empty()
        ? config.reasoning_budget_start_tag
        : (chat_session ? chat_session->thinking_start_tag() : std::string{});
    const std::vector<std::string> end_tags = !config.reasoning_budget_end_tags.empty()
        ? config.reasoning_budget_end_tags
        : (chat_session ? chat_session->thinking_end_tags() : std::vector<std::string>{});

    const bool need_rbudget =
        !start_tag.empty() && !end_tags.empty() &&
        (config.reasoning_budget_tokens >= 0 || sparams.grammar_lazy);
    if (need_rbudget) {
        sparams.reasoning_budget_tokens = config.reasoning_budget_tokens;
        sparams.reasoning_budget_start = common_tokenize(vocab, start_tag, false, true);
        for (const auto& tag : end_tags) {
            if (!tag.empty()) {
                sparams.reasoning_budget_end.push_back(common_tokenize(vocab, tag, false, true));
            }
        }
        if (!sparams.reasoning_budget_end.empty()) {
            llama_tokens forced;
            if (config.reasoning_budget_tokens > 0 && !config.reasoning_budget_message.empty()) {
                forced = common_tokenize(vocab, config.reasoning_budget_message, false, true);
            }
            const auto& first_end = sparams.reasoning_budget_end.front();
            forced.insert(forced.end(), first_end.begin(), first_end.end());
            sparams.reasoning_budget_forced = std::move(forced);
        }
    }

    common_sampler* smpl = common_sampler_init(model->raw(), sparams);
    if (!smpl) {
        throw std::runtime_error("Failed to initialize common_sampler");
    }

    impl_ = std::make_unique<Impl>(std::move(model), smpl);
}

Sampler::~Sampler() = default;

int32_t Sampler::sample(Context& ctx, int32_t output_index) {
    if (!llama_get_logits_ith(ctx.raw(), output_index)) {
        throw std::runtime_error(
            "Cannot sample: no logits computed for output_index " + std::to_string(output_index)
        );
    }
    const llama_token tok = common_sampler_sample(impl_->smpl, ctx.raw(), output_index);
    common_sampler_accept(impl_->smpl, tok, /*is_generated=*/true);
    return tok;
}

void Sampler::accept(int32_t token) {
    common_sampler_accept(impl_->smpl, token, /*is_generated=*/true);
}

void Sampler::reset() {
    common_sampler_reset(impl_->smpl);
}

std::unique_ptr<Sampler> Sampler::clone() const {
    common_sampler* cloned = common_sampler_clone(impl_->smpl);
    if (!cloned) {
        throw std::runtime_error("Failed to clone common_sampler");
    }
    return std::unique_ptr<Sampler>(new Sampler(std::make_unique<Impl>(impl_->model, cloned)));
}

} // namespace covas
