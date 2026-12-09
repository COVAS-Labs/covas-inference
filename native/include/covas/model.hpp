#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "covas/types.hpp"

namespace covas {

/// RAII wrapper around a loaded llama_model and its vocabulary.
class COVAS_API Model {
public:
    /// Load a GGUF model from disk according to `config`.
    static std::shared_ptr<Model> load(const ModelConfig& config);

    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = delete;
    Model& operator=(Model&&) = delete;

    /// Return static metadata and architectural parameters for the loaded model.
    ModelInfo info() const;

    /// Tokenize UTF-8 text into model token IDs.
    std::vector<int32_t> tokenize(
        const std::string& text,
        bool add_special = false,
        bool parse_special = true
    ) const;

    /// Convert a sequence of token IDs back into text.
    std::string detokenize(
        const std::vector<int32_t>& tokens,
        bool remove_special = false,
        bool unparse_special = false
    ) const;

    /// Convert a single token ID into its raw byte piece (may contain partial UTF-8 bytes).
    std::string token_to_piece(
        int32_t token,
        int32_t lstrip = 0,
        bool special = false
    ) const;

    /// Check whether `token` is an end-of-generation token (EOS, EOT, etc.).
    bool is_eog(int32_t token) const;

    /// Check whether `token` is a control/special token.
    bool is_control(int32_t token) const;

    /// Format a list of chat messages using `custom_template` or the model's template.
    std::string apply_chat_template(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true,
        const std::string& custom_template = ""
    ) const;

    /// Inspect Jinja template capabilities (tools, thinking, reasoning_effort levels).
    ChatTemplateCaps chat_template_caps(const std::string& custom_template = "") const;

    /// Look up a scalar GGUF metadata value by key; returns empty string if absent.
    std::string meta_value(const std::string& key) const;

    llama_model* raw() const noexcept { return model_; }
    const llama_vocab* vocab() const noexcept { return vocab_; }

    /// Return cached default common_chat_templates* (type-erased via shared_ptr<void>).
    std::shared_ptr<void> default_chat_templates() const;

private:
    Model(llama_model* model, const llama_vocab* vocab) noexcept;

    llama_model* model_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    mutable std::mutex chat_templates_mu_;
    mutable std::shared_ptr<void> default_chat_templates_;
    mutable bool has_default_caps_ = false;
    mutable ChatTemplateCaps default_caps_;
};

} // namespace covas
