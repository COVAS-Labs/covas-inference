#include "covas/model.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "covas/backend.hpp"
#include "llama.h"

namespace covas {
namespace {

enum llama_split_mode parse_split_mode(int32_t mode) {
    switch (mode) {
        case 0: return LLAMA_SPLIT_MODE_NONE;
        case 1: return LLAMA_SPLIT_MODE_LAYER;
        case 2: return LLAMA_SPLIT_MODE_ROW;
        case 3: return LLAMA_SPLIT_MODE_TENSOR;
        default:
            throw std::invalid_argument("Invalid split_mode: must be 0..3");
    }
}

} // namespace

Model::Model(llama_model* model, const llama_vocab* vocab) noexcept
    : model_(model), vocab_(vocab) {}

Model::~Model() {
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
        vocab_ = nullptr;
    }
}

std::shared_ptr<Model> Model::load(const ModelConfig& config) {
    if (config.model_path.empty()) {
        throw std::invalid_argument("model_path must not be empty");
    }

    init_backend();

    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = config.n_gpu_layers;
    params.main_gpu = config.main_gpu;
    params.split_mode = parse_split_mode(config.split_mode);
    params.vocab_only = config.vocab_only;
    params.check_tensors = config.check_tensors;

    ggml_backend_dev_t dev_list[2] = {nullptr, nullptr};
    if (config.device == "cpu" || config.device == "CPU") {
        params.n_gpu_layers = 0;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
    } else if (!config.device.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(config.device.c_str());
        if (!dev) {
            throw std::invalid_argument("Unknown compute device: " + config.device);
        }
        dev_list[0] = dev;
        params.devices = dev_list;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
    }

    llama_model* raw_model = llama_model_load_from_file(config.model_path.c_str(), params);
    if (!raw_model) {
        throw std::runtime_error("Failed to load GGUF model from: " + config.model_path);
    }

    const llama_vocab* vocab = llama_model_get_vocab(raw_model);
    if (!vocab) {
        llama_model_free(raw_model);
        throw std::runtime_error("Loaded model has no vocabulary: " + config.model_path);
    }

    return std::shared_ptr<Model>(new Model(raw_model, vocab));
}

ModelInfo Model::info() const {
    ModelInfo out;

    char desc_buf[512] = {};
    const int32_t desc_len = llama_model_desc(model_, desc_buf, sizeof(desc_buf));
    if (desc_len > 0) {
        out.description.assign(desc_buf, std::min<size_t>(static_cast<size_t>(desc_len), sizeof(desc_buf) - 1));
    }

    const char* tmpl = llama_model_chat_template(model_, nullptr);
    out.chat_template = tmpl ? tmpl : "";

    out.n_vocab = llama_vocab_n_tokens(vocab_);
    out.n_ctx_train = llama_model_n_ctx_train(model_);
    out.n_embd = llama_model_n_embd(model_);
    out.n_layer = llama_model_n_layer(model_);
    if (out.n_layer > 0) {
        out.n_head = llama_model_n_head(model_);
        out.n_head_kv = llama_model_n_head_kv(model_);
    } else {
        out.n_head = 0;
        out.n_head_kv = 0;
    }
    out.n_params = llama_model_n_params(model_);
    out.size_bytes = llama_model_size(model_);

    out.bos_token = llama_vocab_bos(vocab_);
    out.eos_token = llama_vocab_eos(vocab_);
    out.eot_token = llama_vocab_eot(vocab_);
    out.add_bos = llama_vocab_get_add_bos(vocab_);
    out.add_eos = llama_vocab_get_add_eos(vocab_);

    out.has_encoder = llama_model_has_encoder(model_);
    out.has_decoder = llama_model_has_decoder(model_);
    out.is_recurrent = llama_model_is_recurrent(model_);
    out.is_hybrid = llama_model_is_hybrid(model_);
    out.n_swa = llama_model_n_swa(model_);

    return out;
}

std::vector<int32_t> Model::tokenize(
    const std::string& text,
    bool add_special,
    bool parse_special
) const {
    if (text.empty() && !add_special) {
        return {};
    }

    const int32_t text_len = static_cast<int32_t>(text.size());
    int32_t cap = std::max<int32_t>(text_len + 8, 16);
    std::vector<llama_token> tokens(static_cast<size_t>(cap));

    int32_t n = llama_tokenize(
        vocab_,
        text.data(),
        text_len,
        tokens.data(),
        cap,
        add_special,
        parse_special
    );

    if (n < 0) {
        if (n == INT32_MIN) {
            throw std::runtime_error("Tokenization overflow");
        }
        cap = -n;
        tokens.resize(static_cast<size_t>(cap));
        n = llama_tokenize(
            vocab_,
            text.data(),
            text_len,
            tokens.data(),
            cap,
            add_special,
            parse_special
        );
    }

    if (n < 0) {
        throw std::runtime_error("Failed to tokenize text");
    }

    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

std::string Model::detokenize(
    const std::vector<int32_t>& tokens,
    bool remove_special,
    bool unparse_special
) const {
    if (tokens.empty()) {
        return {};
    }

    int32_t cap = std::max<int32_t>(static_cast<int32_t>(tokens.size()) * 8, 64);
    std::string out(static_cast<size_t>(cap), '\0');

    int32_t n = llama_detokenize(
        vocab_,
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        out.data(),
        cap,
        remove_special,
        unparse_special
    );

    if (n < 0) {
        cap = -n;
        out.resize(static_cast<size_t>(cap));
        n = llama_detokenize(
            vocab_,
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            out.data(),
            cap,
            remove_special,
            unparse_special
        );
    }

    if (n < 0) {
        throw std::runtime_error("Failed to detokenize tokens");
    }

    out.resize(static_cast<size_t>(n));
    return out;
}

std::string Model::token_to_piece(int32_t token, int32_t lstrip, bool special) const {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    if (token < 0 || token >= n_vocab) {
        throw std::out_of_range("Token ID out of range: " + std::to_string(token));
    }

    char stack_buf[256];
    int32_t n = llama_token_to_piece(vocab_, token, stack_buf, sizeof(stack_buf), lstrip, special);
    if (n >= 0) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }

    const int32_t needed = -n;
    std::string out(static_cast<size_t>(needed), '\0');
    n = llama_token_to_piece(vocab_, token, out.data(), needed, lstrip, special);
    if (n < 0) {
        throw std::runtime_error("Failed to convert token to piece: " + std::to_string(token));
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

bool Model::is_eog(int32_t token) const {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    if (token < 0 || token >= n_vocab) {
        return false;
    }
    return llama_vocab_is_eog(vocab_, token);
}

bool Model::is_control(int32_t token) const {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);
    if (token < 0 || token >= n_vocab) {
        return false;
    }
    return llama_vocab_is_control(vocab_, token);
}

std::string Model::apply_chat_template(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt,
    const std::string& custom_template
) const {
    const char* tmpl = nullptr;
    if (!custom_template.empty()) {
        tmpl = custom_template.c_str();
    } else {
        tmpl = llama_model_chat_template(model_, nullptr);
    }

    std::vector<llama_chat_message> c_msgs;
    c_msgs.reserve(messages.size());
    size_t total_chars = 0;
    for (const auto& msg : messages) {
        c_msgs.push_back(llama_chat_message{msg.role.c_str(), msg.content.c_str()});
        total_chars += msg.role.size() + msg.content.size() + 32;
    }

    int32_t cap = static_cast<int32_t>(std::max<size_t>(total_chars * 2, 512));
    std::string out(static_cast<size_t>(cap), '\0');

    int32_t len = llama_chat_apply_template(
        tmpl,
        c_msgs.empty() ? nullptr : c_msgs.data(),
        c_msgs.size(),
        add_generation_prompt,
        out.data(),
        cap
    );

    if (len < 0) {
        throw std::runtime_error("Unsupported or invalid chat template");
    }

    if (len > cap) {
        out.resize(static_cast<size_t>(len));
        len = llama_chat_apply_template(
            tmpl,
            c_msgs.empty() ? nullptr : c_msgs.data(),
            c_msgs.size(),
            add_generation_prompt,
            out.data(),
            len
        );
        if (len < 0) {
            throw std::runtime_error("Failed to apply chat template after buffer resize");
        }
    }

    out.resize(static_cast<size_t>(len));
    return out;
}

std::string Model::meta_value(const std::string& key) const {
    if (key.empty()) {
        return {};
    }
    char buf[512] = {};
    const int32_t n = llama_model_meta_val_str(model_, key.c_str(), buf, sizeof(buf));
    if (n < 0) {
        return {};
    }
    if (static_cast<size_t>(n) >= sizeof(buf)) {
        std::string large(static_cast<size_t>(n) + 1, '\0');
        const int32_t n2 = llama_model_meta_val_str(model_, key.c_str(), large.data(), large.size());
        if (n2 < 0) {
            return {};
        }
        large.resize(static_cast<size_t>(n2));
        return large;
    }
    return std::string(buf, static_cast<size_t>(n));
}

} // namespace covas
