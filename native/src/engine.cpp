#include "covas/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <vector>

#include "covas/backend.hpp"
#include "covas/sampler.hpp"
#include "nlohmann/json.hpp"

namespace covas {
namespace {

using json = nlohmann::json;
using steady_clock_t = std::chrono::steady_clock;

double elapsed_ms(steady_clock_t::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock_t::now() - t0).count();
}

std::string normalize_content(const json& raw) {
    if (raw.is_null()) {
        return "";
    }
    if (raw.is_string()) {
        return raw.get<std::string>();
    }
    if (raw.is_array()) {
        std::string out;
        for (const auto& item : raw) {
            if (item.is_object() && item.value("type", "") == "text" &&
                item.contains("text") && item["text"].is_string()) {
                out += item["text"].get<std::string>();
            }
        }
        return out;
    }
    return raw.dump();
}

std::vector<ChatMessage> parse_messages(const json& arr) {
    std::vector<ChatMessage> out;
    if (!arr.is_array()) {
        return out;
    }
    for (const auto& m : arr) {
        if (!m.is_object()) {
            continue;
        }
        ChatMessage msg;
        msg.role = m.value("role", "user");
        if (m.contains("content")) {
            msg.content = normalize_content(m["content"]);
        }
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            msg.reasoning_content = m["reasoning_content"].get<std::string>();
        }
        if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
            msg.tool_call_id = m["tool_call_id"].get<std::string>();
        }
        if (m.contains("name") && m["name"].is_string()) {
            msg.tool_name = m["name"].get<std::string>();
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
            for (const auto& tc : m["tool_calls"]) {
                if (!tc.is_object()) continue;
                const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                ChatToolCall c;
                c.id = tc.value("id", "");
                c.name = fn.value("name", "");
                if (fn.contains("arguments")) {
                    c.arguments = fn["arguments"].is_string()
                        ? fn["arguments"].get<std::string>()
                        : fn["arguments"].dump();
                }
                msg.tool_calls.push_back(std::move(c));
            }
        }
        out.push_back(std::move(msg));
    }
    return out;
}

std::vector<ChatTool> parse_tools(const json& arr) {
    std::vector<ChatTool> out;
    if (!arr.is_array()) {
        return out;
    }
    for (const auto& t : arr) {
        if (!t.is_object()) continue;
        const auto& fn = (t.contains("function") && t["function"].is_object()) ? t["function"] : t;
        ChatTool tool;
        tool.name = fn.value("name", "");
        if (tool.name.empty()) continue;
        tool.description = fn.value("description", "");
        if (fn.contains("parameters")) {
            tool.parameters_json = fn["parameters"].is_string()
                ? fn["parameters"].get<std::string>()
                : fn["parameters"].dump();
        }
        out.push_back(std::move(tool));
    }
    return out;
}

SamplerConfig parse_sampler_config(const json& req) {
    SamplerConfig s;
    if (req.contains("seed") && req["seed"].is_number_integer()) {
        s.seed = req["seed"].get<uint32_t>();
    }
    if (req.contains("temperature") && req["temperature"].is_number()) {
        s.temperature = req["temperature"].get<float>();
    }
    if (req.contains("top_k") && req["top_k"].is_number_integer()) {
        s.top_k = req["top_k"].get<int32_t>();
    }
    if (req.contains("top_p") && req["top_p"].is_number()) {
        s.top_p = req["top_p"].get<float>();
    }
    if (req.contains("min_p") && req["min_p"].is_number()) {
        s.min_p = req["min_p"].get<float>();
    }
    if (req.contains("repeat_penalty") && req["repeat_penalty"].is_number()) {
        s.repeat_penalty = req["repeat_penalty"].get<float>();
    }
    if (req.contains("frequency_penalty") && req["frequency_penalty"].is_number()) {
        s.frequency_penalty = req["frequency_penalty"].get<float>();
    }
    if (req.contains("presence_penalty") && req["presence_penalty"].is_number()) {
        s.presence_penalty = req["presence_penalty"].get<float>();
    }
    if (req.contains("logit_bias") && req["logit_bias"].is_object()) {
        for (auto it = req["logit_bias"].begin(); it != req["logit_bias"].end(); ++it) {
            if (it.value().is_number()) {
                s.logit_bias.emplace_back(std::stoi(it.key()), it.value().get<float>());
            }
        }
    }
    return s;
}

std::vector<std::string> parse_stops(const json& req) {
    std::vector<std::string> stops;
    if (!req.contains("stop")) {
        return stops;
    }
    const auto& st = req["stop"];
    if (st.is_string() && !st.get<std::string>().empty()) {
        stops.push_back(st.get<std::string>());
    } else if (st.is_array()) {
        for (const auto& item : st) {
            if (item.is_string() && !item.get<std::string>().empty()) {
                stops.push_back(item.get<std::string>());
            }
        }
    }
    return stops;
}

} // namespace

NativeEngine::NativeEngine(const EngineConfig& config) : config_(config) {
    init_backend();
    if (config_.model_path.empty()) {
        throw std::invalid_argument("EngineConfig.model_path must not be empty");
    }

    const std::filesystem::path p(config_.model_path);
    filename_ = p.filename().string();
    model_id_ = config_.model_alias.empty() ? p.stem().string() : config_.model_alias;

    const bool cpu_only = (config_.device == "cpu" || config_.device == "CPU");
    if (cpu_only) {
        config_.n_gpu_layers = 0;
        config_.offload_kqv = false;
        config_.kv_cache_storage = "ram";
    }

    if (!config_.vk_queue_priority.empty() && config_.vk_queue_priority != "default") {
#ifdef _WIN32
        _putenv_s("GGML_VK_QUEUE_PRIORITY", config_.vk_queue_priority.c_str());
#else
        setenv("GGML_VK_QUEUE_PRIORITY", config_.vk_queue_priority.c_str(), 1);
#endif
    } else {
#ifdef _WIN32
        _putenv_s("GGML_VK_QUEUE_PRIORITY", "");
#else
        unsetenv("GGML_VK_QUEUE_PRIORITY");
#endif
    }

    ModelConfig mcfg;
    mcfg.model_path = config_.model_path;
    mcfg.n_gpu_layers = config_.n_gpu_layers;
    mcfg.main_gpu = config_.main_gpu;
    mcfg.split_mode = config_.split_mode;
    mcfg.device = config_.device;
    mcfg.check_tensors = config_.check_tensors;
    model_ = Model::load(mcfg);

    const ModelInfo minfo = model_->info();
    const bool wants_rerope = (config_.kv_cache_mode == "rerope" || config_.kv_cache_mode == "auto");
    const bool can_try_rerope = wants_rerope && !minfo.is_recurrent;

    ContextConfig ccfg;
    ccfg.n_ctx = config_.n_ctx;
    ccfg.n_batch = std::max(config_.n_batch, config_.n_ubatch);
    ccfg.n_ubatch = config_.n_ubatch;
    ccfg.gpu_yield_ms = config_.gpu_yield_ms;
    ccfg.n_seq_max = can_try_rerope ? std::max<uint32_t>(config_.n_seq_max, 2u) : config_.n_seq_max;
    ccfg.n_threads = config_.n_threads;
    ccfg.n_threads_batch = config_.n_threads_batch;
    ccfg.flash_attn = config_.flash_attn;
    ccfg.offload_kqv = config_.offload_kqv;
    ccfg.kv_unified = can_try_rerope ? true : config_.kv_unified;
    ccfg.swa_full = config_.swa_full;
    ccfg.type_k = config_.type_k;
    ccfg.type_v = config_.type_v;
    ctx_ = std::make_shared<Context>(model_, ccfg);

    pipeline_ = std::make_unique<PromptPipeline>(model_, config_.chat_template);

    const bool supports_rerope =
        ctx_->kv_unified() && ctx_->n_seq_max() >= 2 && ctx_->memory_can_shift() &&
        !minfo.is_recurrent && !minfo.is_hybrid;
    const bool supports_hybrid =
        ctx_->kv_unified() && ctx_->n_seq_max() >= 2 && ctx_->memory_can_shift() &&
        minfo.is_hybrid && !minfo.is_recurrent;
    const bool will_use_hybrid = wants_rerope && supports_hybrid;

    profile_ = probe_kv_memory_profile(*ctx_, config_.type_k, config_.type_v, will_use_hybrid);

    CachePruningConfig pruning = config_.pruning;
    if (!config_.kv_cache_max_bytes.has_value()) {
        const auto sizing = recommend_kv_cache_bytes(
            *ctx_,
            config_.kv_cache_storage,
            config_.kv_cache_target_ctx_multiplier,
            3,
            std::max(2, config_.kv_cache_max_slot_checkpoints),
            &profile_
        );
        pruning.max_bytes = sizing.recommended_bytes;
    } else {
        pruning.max_bytes = *config_.kv_cache_max_bytes;
    }

    if (wants_rerope && supports_rerope) {
        kv_ = std::make_unique<ReRopeKvCacheManager>(
            ctx_, pruning, config_.kv_cache_max_tokens_per_chunk, config_.kv_cache_storage
        );
    } else if (will_use_hybrid) {
        kv_ = std::make_unique<HybridReRopeKvCacheManager>(
            ctx_,
            pruning,
            config_.kv_cache_max_tokens_per_chunk,
            config_.kv_cache_storage,
            profile_.replay_window,
            profile_.decay_curve
        );
    } else {
        kv_ = std::make_unique<PrefixKvCacheManager>(
            ctx_,
            pruning,
            config_.kv_cache_storage,
            config_.kv_cache_checkpoints,
            config_.kv_cache_max_slot_checkpoints,
            config_.kv_cache_prefix_snapshots
        );
    }
}

std::shared_ptr<NativeEngine> NativeEngine::from_json(const std::string& config_json) {
    const auto j = json::parse(config_json);
    EngineConfig cfg;
    cfg.model_path = j.at("model_path").get<std::string>();
    if (j.contains("model_alias") && j["model_alias"].is_string()) cfg.model_alias = j["model_alias"];
    if (j.contains("n_gpu_layers")) cfg.n_gpu_layers = j["n_gpu_layers"];
    if (j.contains("main_gpu")) cfg.main_gpu = j["main_gpu"];
    if (j.contains("split_mode")) cfg.split_mode = j["split_mode"];
    if (j.contains("device") && j["device"].is_string()) cfg.device = j["device"].get<std::string>();
    if (j.contains("n_ctx")) cfg.n_ctx = j["n_ctx"];
    if (j.contains("n_batch")) cfg.n_batch = j["n_batch"];
    if (j.contains("n_ubatch")) cfg.n_ubatch = j["n_ubatch"];
    if (j.contains("gpu_yield_ms")) cfg.gpu_yield_ms = j["gpu_yield_ms"];
    if (j.contains("vk_queue_priority") && j["vk_queue_priority"].is_string()) {
        cfg.vk_queue_priority = j["vk_queue_priority"].get<std::string>();
    }
    if (j.contains("n_seq_max")) cfg.n_seq_max = j["n_seq_max"];
    if (j.contains("n_threads")) cfg.n_threads = j["n_threads"];
    if (j.contains("n_threads_batch")) cfg.n_threads_batch = j["n_threads_batch"];
    if (j.contains("flash_attn")) cfg.flash_attn = j["flash_attn"];
    if (j.contains("offload_kqv")) cfg.offload_kqv = j["offload_kqv"];
    if (j.contains("kv_unified")) cfg.kv_unified = j["kv_unified"];
    if (j.contains("swa_full")) cfg.swa_full = j["swa_full"];
    if (j.contains("type_k")) cfg.type_k = j["type_k"];
    if (j.contains("type_v")) cfg.type_v = j["type_v"];
    if (j.contains("kv_cache_mode")) cfg.kv_cache_mode = j["kv_cache_mode"];
    if (j.contains("kv_cache_storage")) cfg.kv_cache_storage = j["kv_cache_storage"];
    if (j.contains("kv_cache_max_bytes") && !j["kv_cache_max_bytes"].is_null()) {
        cfg.kv_cache_max_bytes = j["kv_cache_max_bytes"].get<uint64_t>();
    } else if (j.contains("kv_cache_max_mb") && !j["kv_cache_max_mb"].is_null()) {
        cfg.kv_cache_max_bytes = static_cast<uint64_t>(j["kv_cache_max_mb"].get<double>() * 1024.0 * 1024.0);
    }
    if (j.contains("kv_cache_target_ctx_multiplier")) {
        cfg.kv_cache_target_ctx_multiplier = j["kv_cache_target_ctx_multiplier"];
    }
    if (j.contains("kv_cache_max_tokens_per_chunk")) {
        cfg.kv_cache_max_tokens_per_chunk = j["kv_cache_max_tokens_per_chunk"];
    }
    if (j.contains("chat_template")) cfg.chat_template = j["chat_template"];
    if (j.contains("default_max_tokens")) cfg.default_max_tokens = j["default_max_tokens"];
    if (j.contains("default_enable_thinking")) cfg.default_enable_thinking = j["default_enable_thinking"];
    if (j.contains("default_reasoning_effort") && j["default_reasoning_effort"].is_string()) {
        cfg.default_reasoning_effort = j["default_reasoning_effort"].get<std::string>();
    }
    if (j.contains("default_reasoning_format")) cfg.default_reasoning_format = j["default_reasoning_format"];
    return std::make_shared<NativeEngine>(cfg);
}

NativeEngine::~NativeEngine() {
    std::lock_guard<std::mutex> lock(engine_mu_);
    if (kv_) {
        kv_->clear();
    }
}

int32_t NativeEngine::resolve_reasoning_budget(const std::string& effort, bool enable_thinking) const {
    if (!enable_thinking || effort == "none") return 0;
    if (effort == "minimal") return config_.reasoning_budget_minimal;
    if (effort == "low") return config_.reasoning_budget_low;
    if (effort == "medium") return config_.reasoning_budget_medium;
    if (effort == "high") return config_.reasoning_budget_high;
    return -1;
}

std::string NativeEngine::chat_json(
    const std::string& request_json,
    const DeltaCallback& on_delta,
    const EventCallback& on_event,
    const std::atomic<bool>* cancel_flag
) {
    std::lock_guard<std::mutex> lock(engine_mu_);
    const auto t_req0 = steady_clock_t::now();
    const auto req = json::parse(request_json);

    ChatSessionConfig scfg;
    scfg.messages = parse_messages(req.value("messages", json::array()));
    if (req.contains("tools") && !req["tools"].is_null()) {
        scfg.tools = parse_tools(req["tools"]);
    }
    if (req.contains("tool_choice")) {
        const auto& tc = req["tool_choice"];
        if (tc.is_string()) {
            scfg.tool_choice = tc.get<std::string>();
        } else if (tc.is_object() && tc.value("type", "") == "function" && tc.contains("function")) {
            scfg.tool_choice = "required";
            scfg.allowed_tools = {tc["function"].value("name", "")};
        }
    }
    scfg.parallel_tool_calls = req.value("parallel_tool_calls", true);
    scfg.add_generation_prompt = req.value("add_generation_prompt", true);
    const std::string effort = (req.contains("reasoning_effort") && req["reasoning_effort"].is_string())
                                   ? req["reasoning_effort"].get<std::string>()
                                   : config_.default_reasoning_effort;
    if (req.contains("enable_thinking") && req["enable_thinking"].is_boolean()) {
        scfg.enable_thinking = req["enable_thinking"].get<bool>();
    } else if (effort == "none") {
        scfg.enable_thinking = false;
    } else if (!effort.empty()) {
        scfg.enable_thinking = true;
    } else {
        scfg.enable_thinking = config_.default_enable_thinking;
    }
    scfg.reasoning_format = req.value("reasoning_format", config_.default_reasoning_format);
    if (req.contains("chat_template") && req["chat_template"].is_string()) {
        scfg.custom_template = req["chat_template"].get<std::string>();
    }
    if (req.contains("grammar") && req["grammar"].is_string()) {
        scfg.grammar = req["grammar"].get<std::string>();
    }
    if (req.contains("response_format") && req["response_format"].is_object()) {
        const auto& rf = req["response_format"];
        if (rf.value("type", "") == "json_schema" && rf.contains("json_schema") &&
            rf["json_schema"].contains("schema")) {
            scfg.json_schema = rf["json_schema"]["schema"].dump();
        }
    }

    const int32_t max_tokens = req.value("max_completion_tokens", req.value("max_tokens", config_.default_max_tokens));
    const int32_t seq_id = req.value("seq_id", 0);
    const bool use_cache = req.value("use_cache", true);

    auto compiled = pipeline_->compile_chat(scfg);
    auto pre = kv_->prefill(compiled, seq_id, use_cache, cancel_flag, on_event);

    SamplerConfig samp_cfg = parse_sampler_config(req);
    const int32_t r_budget = resolve_reasoning_budget(effort, scfg.enable_thinking);
    if (r_budget >= 0 && compiled.chat_session && compiled.chat_session->supports_thinking()) {
        samp_cfg.reasoning_budget_tokens = r_budget;
        samp_cfg.reasoning_budget_start_tag = compiled.chat_session->thinking_start_tag();
        samp_cfg.reasoning_budget_end_tags = compiled.chat_session->thinking_end_tags();
    }
    Sampler sampler(model_, samp_cfg, compiled.chat_session);

    auto stops = parse_stops(req);
    if (compiled.chat_session) {
        for (const auto& s : compiled.chat_session->additional_stops()) {
            stops.push_back(s);
        }
    }

    std::string finish_reason = pre.aborted ? "cancelled" : "length";
    int32_t pos = pre.prompt_tokens;
    int32_t n_gen = 0;
    double ttfb_ms = 0.0;
    const auto t_gen0 = steady_clock_t::now();
    std::string raw_accum;
    std::vector<int32_t> generated_tokens;

    if (!pre.aborted) {
        for (int32_t step = 0; step < max_tokens; ++step) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                finish_reason = "cancelled";
                break;
            }
            const int32_t tok = sampler.sample(*ctx_, -1);
            if (n_gen == 0) {
                ttfb_ms = elapsed_ms(t_req0);
                if (on_event) {
                    on_event(json{
                        {"type", "tg_first_token"},
                        {"task_hash", pre.task_hash},
                        {"ttft_ms", std::round(ttfb_ms * 100.0) / 100.0},
                    }.dump());
                }
            }
            if (model_->is_eog(tok)) {
                finish_reason = "stop";
                break;
            }
            const bool special = compiled.chat_session && compiled.chat_session->is_preserved_token(tok);
            const std::string piece = model_->token_to_piece(tok, 0, special);
            raw_accum += piece;
            ++n_gen;
            generated_tokens.push_back(tok);
            if (on_event && (n_gen == 1 || n_gen % 4 == 0)) {
                const double g_ms = elapsed_ms(t_gen0);
                on_event(json{
                    {"type", "tg_progress"},
                    {"task_hash", pre.task_hash},
                    {"tokens", n_gen},
                    {"max_tokens", max_tokens},
                    {"tps", g_ms > 0.0 ? std::round((n_gen / (g_ms / 1000.0)) * 10.0) / 10.0 : 0.0},
                }.dump());
            }

            bool hit_stop = false;
            for (const auto& s : stops) {
                if (!s.empty() && raw_accum.size() >= s.size() &&
                    raw_accum.compare(raw_accum.size() - s.size(), s.size(), s) == 0) {
                    hit_stop = true;
                    break;
                }
            }

            if (compiled.chat_session) {
                const auto deltas = compiled.chat_session->feed_token(piece, tok);
                if (on_delta) {
                    for (const auto& d : deltas) {
                        json dj = json::object();
                        if (!d.content_delta.empty()) dj["content"] = d.content_delta;
                        if (!d.reasoning_content_delta.empty()) dj["reasoning_content"] = d.reasoning_content_delta;
                        if (d.tool_call_index >= 0) {
                            dj["tool_call"] = {
                                {"index", d.tool_call_index},
                                {"id", d.tool_call_delta.id},
                                {"name", d.tool_call_delta.name},
                                {"arguments", d.tool_call_delta.arguments},
                            };
                        }
                        if (!dj.empty()) {
                            on_delta(dj.dump());
                        }
                    }
                }
            } else if (on_delta && !piece.empty()) {
                on_delta(json{{"content", piece}}.dump());
            }

            if (hit_stop) {
                finish_reason = "stop";
                break;
            }
            if (step + 1 < max_tokens) {
                if (ctx_->decode_tokens({tok}, pos, seq_id, true) != 0) {
                    break;
                }
                ++pos;
            }
        }
    }

    if (compiled.chat_session) {
        const auto tail_deltas = compiled.chat_session->finish();
        if (on_delta) {
            for (const auto& d : tail_deltas) {
                json dj = json::object();
                if (!d.content_delta.empty()) dj["content"] = d.content_delta;
                if (!d.reasoning_content_delta.empty()) dj["reasoning_content"] = d.reasoning_content_delta;
                if (d.tool_call_index >= 0) {
                    dj["tool_call"] = {
                        {"index", d.tool_call_index},
                        {"id", d.tool_call_delta.id},
                        {"name", d.tool_call_delta.name},
                        {"arguments", d.tool_call_delta.arguments},
                    };
                }
                if (!dj.empty()) {
                    on_delta(dj.dump());
                }
            }
        }
    }

    const double gen_ms = elapsed_ms(t_gen0);
    if (on_event) {
        on_event(json{
            {"type", "tg_done"},
            {"task_hash", pre.task_hash},
            {"tokens", n_gen},
            {"generation_ms", std::round(gen_ms * 100.0) / 100.0},
            {"tps", gen_ms > 0.0 ? std::round((n_gen / (gen_ms / 1000.0)) * 10.0) / 10.0 : 0.0},
            {"finish_reason", finish_reason},
        }.dump());
    }
    if (!generated_tokens.empty()) {
        kv_->commit_tokens(seq_id, generated_tokens);
    }
    const auto fin = kv_->finalize_request(pre, on_event);

    ParsedChatMessage final_msg;
    if (compiled.chat_session) {
        final_msg = compiled.chat_session->current_message();
        if (!final_msg.tool_calls.empty() && finish_reason == "stop") {
            finish_reason = "tool_calls";
        }
    } else {
        final_msg.content = raw_accum;
    }

    metrics_.record(RequestMetricRecord{
        pre.task_hash,
        pre.prompt_tokens,
        pre.cached_tokens,
        pre.decoded_tokens,
        n_gen,
        ttfb_ms > 0.0 ? ttfb_ms : pre.prefill_total_ms,
        pre.prefill_total_ms,
        pre.prefill_decode_ms,
        pre.cache_restore_ms,
        pre.cache_rerope_ms,
        fin.cache_store_ms,
        gen_ms,
        fin.stored_bytes,
        fin.evicted_bytes,
        fin.evicted_entries,
        pre.aborted,
    });

    json tc_arr = json::array();
    for (const auto& tc : final_msg.tool_calls) {
        tc_arr.push_back({
            {"id", tc.id},
            {"type", "function"},
            {"function", {{"name", tc.name}, {"arguments", tc.arguments}}},
        });
    }

    json msg_json = {
        {"role", "assistant"},
        {"content", final_msg.content},
    };
    if (!final_msg.reasoning_content.empty()) {
        msg_json["reasoning_content"] = final_msg.reasoning_content;
    }
    if (!tc_arr.empty()) {
        msg_json["tool_calls"] = tc_arr;
    }

    return json{
        {"model", model_id_},
        {"message", msg_json},
        {"finish_reason", finish_reason},
        {"usage", {
            {"prompt_tokens", pre.prompt_tokens},
            {"completion_tokens", n_gen},
            {"total_tokens", pre.prompt_tokens + n_gen},
            {"prompt_tokens_details", {{"cached_tokens", pre.cached_tokens}}},
        }},
        {"timings", {
            {"ttfb_ms", ttfb_ms > 0.0 ? ttfb_ms : pre.prefill_total_ms},
            {"prefill_total_ms", pre.prefill_total_ms},
            {"prefill_decode_ms", pre.prefill_decode_ms},
            {"cache_restore_ms", pre.cache_restore_ms},
            {"cache_rerope_ms", pre.cache_rerope_ms},
            {"cache_store_ms", fin.cache_store_ms},
            {"generation_ms", gen_ms},
        }},
    }.dump();
}

std::string NativeEngine::complete_json(
    const std::string& request_json,
    const DeltaCallback& on_delta,
    const EventCallback& on_event,
    const std::atomic<bool>* cancel_flag
) {
    std::lock_guard<std::mutex> lock(engine_mu_);
    const auto t_req0 = steady_clock_t::now();
    const auto req = json::parse(request_json);
    const std::string prompt_text = req.value("prompt", "");
    const int32_t max_tokens = req.value("max_tokens", config_.default_max_tokens);
    const int32_t seq_id = req.value("seq_id", 0);
    const bool use_cache = req.value("use_cache", true);

    auto compiled = pipeline_->compile_text(prompt_text, true);
    auto pre = kv_->prefill(compiled, seq_id, use_cache, cancel_flag, on_event);

    Sampler sampler(model_, parse_sampler_config(req), nullptr);
    const auto stops = parse_stops(req);

    std::string finish_reason = pre.aborted ? "cancelled" : "length";
    std::string out_text;
    std::vector<int32_t> generated_tokens;
    int32_t pos = pre.prompt_tokens;
    int32_t n_gen = 0;
    double ttfb_ms = 0.0;
    const auto t_gen0 = steady_clock_t::now();

    if (!pre.aborted) {
        for (int32_t step = 0; step < max_tokens; ++step) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                finish_reason = "cancelled";
                break;
            }
            const int32_t tok = sampler.sample(*ctx_, -1);
            if (n_gen == 0) ttfb_ms = elapsed_ms(t_req0);
            if (model_->is_eog(tok)) {
                finish_reason = "stop";
                break;
            }
            const std::string piece = model_->token_to_piece(tok, 0, false);
            out_text += piece;
            ++n_gen;
            generated_tokens.push_back(tok);
            if (on_delta && !piece.empty()) {
                on_delta(json{{"text", piece}}.dump());
            }
            bool hit_stop = false;
            for (const auto& s : stops) {
                if (!s.empty() && out_text.size() >= s.size() &&
                    out_text.compare(out_text.size() - s.size(), s.size(), s) == 0) {
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) {
                finish_reason = "stop";
                break;
            }
            if (step + 1 < max_tokens) {
                if (ctx_->decode_tokens({tok}, pos, seq_id, true) != 0) break;
                ++pos;
            }
        }
    }

    const double gen_ms = elapsed_ms(t_gen0);
    if (on_event) {
        on_event(json{
            {"type", "tg_done"},
            {"task_hash", pre.task_hash},
            {"tokens", n_gen},
            {"generation_ms", std::round(gen_ms * 100.0) / 100.0},
            {"tps", gen_ms > 0.0 ? std::round((n_gen / (gen_ms / 1000.0)) * 10.0) / 10.0 : 0.0},
            {"finish_reason", finish_reason},
        }.dump());
    }
    if (!generated_tokens.empty()) {
        kv_->commit_tokens(seq_id, generated_tokens);
    }
    const auto fin = kv_->finalize_request(pre, on_event);

    metrics_.record(RequestMetricRecord{
        pre.task_hash, pre.prompt_tokens, pre.cached_tokens, pre.decoded_tokens, n_gen,
        ttfb_ms > 0.0 ? ttfb_ms : pre.prefill_total_ms, pre.prefill_total_ms, pre.prefill_decode_ms,
        pre.cache_restore_ms, pre.cache_rerope_ms, fin.cache_store_ms, gen_ms,
        fin.stored_bytes, fin.evicted_bytes, fin.evicted_entries, pre.aborted,
    });

    return json{
        {"model", model_id_},
        {"text", out_text},
        {"finish_reason", finish_reason},
        {"usage", {
            {"prompt_tokens", pre.prompt_tokens},
            {"completion_tokens", n_gen},
            {"total_tokens", pre.prompt_tokens + n_gen},
            {"prompt_tokens_details", {{"cached_tokens", pre.cached_tokens}}},
        }},
    }.dump();
}

std::string NativeEngine::model_info_json() const {
    const ModelInfo info = model_->info();
    return json{
        {"id", model_id_},
        {"filename", filename_},
        {"description", info.description},
        {"n_vocab", info.n_vocab},
        {"n_ctx", ctx_->n_ctx()},
        {"n_ctx_train", info.n_ctx_train},
        {"n_embd", info.n_embd},
        {"n_layer", info.n_layer},
        {"n_head", info.n_head},
        {"n_head_kv", info.n_head_kv},
        {"n_params", info.n_params},
        {"size_bytes", info.size_bytes},
        {"is_hybrid", info.is_hybrid},
        {"is_recurrent", info.is_recurrent},
        {"n_swa", info.n_swa},
        {"kv_mode", kv_->mode_name()},
    }.dump();
}

std::string NativeEngine::profile_json() const {
    return kv_memory_profile_to_json(profile_, filename_);
}

std::string NativeEngine::kv_status_json() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return kv_->stats_json();
}

void NativeEngine::kv_clear(std::optional<int32_t> seq_id, const std::string& task_hash) {
    std::lock_guard<std::mutex> lock(engine_mu_);
    kv_->clear(seq_id, task_hash);
}

std::string NativeEngine::kv_prune_json(const std::string& prune_json) {
    std::lock_guard<std::mutex> lock(engine_mu_);
    const auto j = prune_json.empty() ? json::object() : json::parse(prune_json);
    std::optional<uint64_t> tb;
    std::optional<uint64_t> me;
    if (j.contains("target_bytes") && !j["target_bytes"].is_null()) tb = j["target_bytes"].get<uint64_t>();
    if (j.contains("max_entries") && !j["max_entries"].is_null()) me = j["max_entries"].get<uint64_t>();
    const std::string th = j.value("task_hash", "");
    const bool inc_pin = j.value("include_pinned", false);
    const auto pr = kv_->prune(tb, me, th, inc_pin);
    return json{
        {"evicted_entries", pr.evicted_entries},
        {"evicted_bytes", pr.evicted_bytes},
        {"remaining_entries", pr.remaining_entries},
        {"remaining_bytes", pr.remaining_bytes},
        {"pressure_before", pr.pressure_before},
        {"pressure_after", pr.pressure_after},
        {"prune_ms", pr.prune_ms},
    }.dump();
}

std::string NativeEngine::metrics_json() const {
    std::lock_guard<std::mutex> lock(engine_mu_);
    return metrics_.snapshot_json(kv_->stats_json());
}

void NativeEngine::metrics_reset() {
    metrics_.reset();
}

std::string NativeEngine::tokenize_json(const std::string& req_json) const {
    const auto j = json::parse(req_json);
    const auto toks = model_->tokenize(
        j.value("content", j.value("text", "")),
        j.value("add_special", false),
        j.value("parse_special", true)
    );
    return json{{"tokens", toks}}.dump();
}

std::string NativeEngine::detokenize_json(const std::string& req_json) const {
    const auto j = json::parse(req_json);
    const auto toks = j.value("tokens", std::vector<int32_t>{});
    const std::string text = model_->detokenize(
        toks,
        j.value("remove_special", false),
        j.value("unparse_special", false)
    );
    return json{{"content", text}}.dump();
}

} // namespace covas
