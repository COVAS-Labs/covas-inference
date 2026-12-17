#include "covas/covas_c.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

#include "covas/backend.hpp"
#include "covas/context.hpp"
#include "covas/engine.hpp"
#include "covas/kv_sizing.hpp"
#include "covas/model.hpp"
#include "model_catalog.hpp"
#include "nlohmann/json.hpp"

struct covas_engine {
    std::shared_ptr<covas::NativeEngine> impl;
};

struct covas_cancel_token {
    std::atomic<bool> flag{false};
};

namespace {

char* dup_string(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

void set_err(char** err_out, const std::string& msg) {
    if (err_out) {
        *err_out = dup_string(msg);
    }
}

} // namespace

extern "C" {

void covas_string_free(char* str) {
    std::free(str);
}

const char* covas_model_catalog_json(void) {
    return covas::kEmbeddedModelProfilesJson;
}

void covas_init_backend(void) {
    covas::init_backend();
}

void covas_set_log_level(int32_t level) {
    covas::set_log_level(static_cast<covas::LogLevel>(level));
}

char* covas_backend_info_json(void) {
    try {
        covas::init_backend();
        const auto info = covas::get_backend_info();
        nlohmann::json devs = nlohmann::json::array();
        for (const auto& d : info.devices) {
            devs.push_back({
                {"name", d.name},
                {"description", d.description},
                {"type", d.type},
                {"memory_free", d.memory_free},
                {"memory_total", d.memory_total},
            });
        }
        nlohmann::json j = {
            {"llama_version", info.llama_version},
            {"system_info", info.system_info},
            {"supports_gpu_offload", info.supports_gpu_offload},
            {"supports_mmap", info.supports_mmap},
            {"supports_mlock", info.supports_mlock},
            {"max_devices", info.max_devices},
            {"max_parallel_sequences", info.max_parallel_sequences},
            {"devices", devs},
        };
        return dup_string(j.dump());
    } catch (...) {
        return nullptr;
    }
}

char* covas_probe_model_json(const char* config_json, char** err_out) {
    try {
        covas::init_backend();
        const auto j = nlohmann::json::parse(config_json ? config_json : "{}");
        covas::ModelConfig mcfg;
        mcfg.model_path = j.at("model_path").get<std::string>();
        mcfg.n_gpu_layers = j.value("n_gpu_layers", -1);
        auto model = covas::Model::load(mcfg);
        const auto info = model->info();

        covas::ContextConfig ccfg;
        ccfg.n_ctx = j.value("n_ctx", 2048u);
        ccfg.n_batch = std::min(ccfg.n_ctx, 2048u);
        ccfg.n_ubatch = 512;
        ccfg.n_seq_max = 2;
        ccfg.kv_unified = true;
        ccfg.swa_full = j.value("swa_full", true);
        ccfg.type_k = j.value("type_k", std::string("q8_0"));
        ccfg.type_v = j.value("type_v", std::string("q8_0"));
        covas::Context ctx(model, ccfg);

        const auto prof = covas::probe_kv_memory_profile(
            ctx, ccfg.type_k, ccfg.type_v, info.is_hybrid && !info.is_recurrent
        );
        const std::string fname = std::filesystem::path(mcfg.model_path).filename().string();
        return dup_string(covas::kv_memory_profile_to_json(prof, fname));
    } catch (const std::exception& e) {
        set_err(err_out, e.what());
        return nullptr;
    }
}

covas_engine_t* covas_engine_create(const char* config_json, char** err_out) {
    try {
        auto impl = covas::NativeEngine::from_json(config_json ? config_json : "{}");
        return new covas_engine{std::move(impl)};
    } catch (const std::exception& e) {
        set_err(err_out, e.what());
        return nullptr;
    }
}

void covas_engine_destroy(covas_engine_t* engine) {
    delete engine;
}

covas_cancel_token_t* covas_cancel_create(void) {
    return new covas_cancel_token{};
}

void covas_cancel_trigger(covas_cancel_token_t* token) {
    if (token) {
        token->flag.store(true, std::memory_order_relaxed);
    }
}

void covas_cancel_reset(covas_cancel_token_t* token) {
    if (token) {
        token->flag.store(false, std::memory_order_relaxed);
    }
}

void covas_cancel_destroy(covas_cancel_token_t* token) {
    delete token;
}

char* covas_engine_chat(
    covas_engine_t* engine,
    const char* request_json,
    covas_delta_cb on_delta,
    covas_event_cb on_event,
    covas_cancel_token_t* cancel_token,
    void* user_data,
    char** err_out
) {
    if (!engine || !engine->impl) {
        set_err(err_out, "engine is null");
        return nullptr;
    }
    try {
        covas::DeltaCallback dcb;
        if (on_delta) {
            dcb = [on_delta, user_data](const std::string& s) { on_delta(s.c_str(), user_data); };
        }
        covas::EventCallback ecb;
        if (on_event) {
            ecb = [on_event, user_data](const std::string& s) { on_event(s.c_str(), user_data); };
        }
        const std::string out = engine->impl->chat_json(
            request_json ? request_json : "{}",
            dcb,
            ecb,
            cancel_token ? &cancel_token->flag : nullptr
        );
        return dup_string(out);
    } catch (const std::exception& e) {
        set_err(err_out, e.what());
        return nullptr;
    }
}

char* covas_engine_complete(
    covas_engine_t* engine,
    const char* request_json,
    covas_delta_cb on_delta,
    covas_event_cb on_event,
    covas_cancel_token_t* cancel_token,
    void* user_data,
    char** err_out
) {
    if (!engine || !engine->impl) {
        set_err(err_out, "engine is null");
        return nullptr;
    }
    try {
        covas::DeltaCallback dcb;
        if (on_delta) {
            dcb = [on_delta, user_data](const std::string& s) { on_delta(s.c_str(), user_data); };
        }
        covas::EventCallback ecb;
        if (on_event) {
            ecb = [on_event, user_data](const std::string& s) { on_event(s.c_str(), user_data); };
        }
        const std::string out = engine->impl->complete_json(
            request_json ? request_json : "{}",
            dcb,
            ecb,
            cancel_token ? &cancel_token->flag : nullptr
        );
        return dup_string(out);
    } catch (const std::exception& e) {
        set_err(err_out, e.what());
        return nullptr;
    }
}

char* covas_engine_model_info_json(covas_engine_t* engine) {
    if (!engine || !engine->impl) return nullptr;
    try { return dup_string(engine->impl->model_info_json()); } catch (...) { return nullptr; }
}

char* covas_engine_profile_json(covas_engine_t* engine) {
    if (!engine || !engine->impl) return nullptr;
    try { return dup_string(engine->impl->profile_json()); } catch (...) { return nullptr; }
}

char* covas_engine_kv_status_json(covas_engine_t* engine) {
    if (!engine || !engine->impl) return nullptr;
    try { return dup_string(engine->impl->kv_status_json()); } catch (...) { return nullptr; }
}

void covas_engine_kv_clear(covas_engine_t* engine, int32_t seq_id, const char* task_hash) {
    if (!engine || !engine->impl) return;
    try {
        engine->impl->kv_clear(
            seq_id >= 0 ? std::optional<int32_t>(seq_id) : std::nullopt,
            task_hash ? std::string(task_hash) : std::string()
        );
    } catch (...) {
    }
}

char* covas_engine_kv_prune_json(covas_engine_t* engine, const char* prune_json) {
    if (!engine || !engine->impl) return nullptr;
    try { return dup_string(engine->impl->kv_prune_json(prune_json ? prune_json : "{}")); } catch (...) { return nullptr; }
}

char* covas_engine_metrics_json(covas_engine_t* engine) {
    if (!engine || !engine->impl) return nullptr;
    try { return dup_string(engine->impl->metrics_json()); } catch (...) { return nullptr; }
}

void covas_engine_metrics_reset(covas_engine_t* engine) {
    if (!engine || !engine->impl) return;
    engine->impl->metrics_reset();
}

char* covas_engine_tokenize_json(covas_engine_t* engine, const char* req_json, char** err_out) {
    if (!engine || !engine->impl) {
        set_err(err_out, "engine is null");
        return nullptr;
    }
    try { return dup_string(engine->impl->tokenize_json(req_json ? req_json : "{}")); }
    catch (const std::exception& e) { set_err(err_out, e.what()); return nullptr; }
}

char* covas_engine_detokenize_json(covas_engine_t* engine, const char* req_json, char** err_out) {
    if (!engine || !engine->impl) {
        set_err(err_out, "engine is null");
        return nullptr;
    }
    try { return dup_string(engine->impl->detokenize_json(req_json ? req_json : "{}")); }
    catch (const std::exception& e) { set_err(err_out, e.what()); return nullptr; }
}

} // extern "C"
