#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "covas/backend.hpp"
#include "covas/chat.hpp"
#include "covas/model.hpp"
#include "covas/sampler.hpp"
#include "covas/types.hpp"

#define COVAS_CHECK(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "COVAS_CHECK failed: " << #cond << " at "            \
                      << __FILE__ << ":" << __LINE__ << "\n";                 \
            std::exit(1);                                                     \
        }                                                                     \
    } while (false)

int main(int argc, char** argv) {
    covas::init_backend();
    covas::set_log_level(covas::LogLevel::Warn);

    const covas::BackendInfo info = covas::get_backend_info();
    COVAS_CHECK(!info.llama_version.empty());
    COVAS_CHECK(!info.devices.empty());

    std::cout << "llama_version: " << info.llama_version << "\n";
    std::cout << "devices (" << info.devices.size() << "):\n";
    for (const auto& d : info.devices) {
        std::cout << "  - " << d.name << " [" << d.type << "] " << d.description << "\n";
    }

    // Verify parse_kv_cache_type throws on unknown names
    bool caught_kv = false;
    try {
        (void)covas::parse_kv_cache_type("invalid_type");
    } catch (const std::invalid_argument&) {
        caught_kv = true;
    }
    COVAS_CHECK(caught_kv);

    // Verify missing model raises runtime_error cleanly
    bool caught_missing = false;
    try {
        covas::ModelConfig cfg;
        cfg.model_path = "/nonexistent/path/to/model.gguf";
        (void)covas::Model::load(cfg);
    } catch (const std::runtime_error&) {
        caught_missing = true;
    }
    COVAS_CHECK(caught_missing);

    if (argc > 1) {
        const std::string vocab_model_path = argv[1];
        covas::ModelConfig cfg;
        cfg.model_path = vocab_model_path;
        cfg.vocab_only = true;
        cfg.n_gpu_layers = 0;

        auto model = covas::Model::load(cfg);
        const auto minfo = model->info();
        COVAS_CHECK(minfo.n_vocab > 0);

        const std::string text = "Hello world from covas_native";
        const auto tokens = model->tokenize(text, false, true);
        COVAS_CHECK(!tokens.empty());

        const std::string roundtrip = model->detokenize(tokens, false, false);
        COVAS_CHECK(roundtrip == text);

        const auto caps = model->chat_template_caps();
        COVAS_CHECK(caps.supports_string_content);

        covas::ChatSessionConfig sess_cfg;
        sess_cfg.messages = {
            covas::ChatMessage{"user", "Hello"},
        };
        auto session = std::make_shared<covas::ChatSession>(model, sess_cfg);
        COVAS_CHECK(!session->prompt_text().empty());

        covas::SamplerConfig smpl_cfg;
        smpl_cfg.temperature = 0.0f;
        covas::Sampler sampler(model, smpl_cfg, session);

        std::cout << "vocab_only roundtrip + ChatSession/Sampler OK (n_vocab=" << minfo.n_vocab
                  << ", tokens=" << tokens.size() << ")\n";
    }

    std::cout << "All covas_native_tests passed.\n";
    return 0;
}
