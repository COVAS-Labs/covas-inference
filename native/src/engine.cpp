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
#include "model_catalog.hpp"
#include "nlohmann/json.hpp"

namespace covas {
namespace {

using json = nlohmann::json;
using steady_clock_t = std::chrono::steady_clock;

const json& catalog_entry(const std::string& filename) {
    static const json models = json::parse(kEmbeddedModelProfilesJson).at("models");
    static const json empty = json::object();
    const auto it = models.find(filename);
    return it == models.end() ? empty : *it;
}

double elapsed_ms(steady_clock_t::time_point t0) {
    return std::chrono::duration<double, std::milli>(steady_clock_t::now() - t0).count();
}

void add_telemetry(json& response, const PrefillResult& pre, const FinalizeResult& fin,
                   double compile_ms, double ttfb_ms, double gen_ms, int32_t generated, double total_ms) {
    const auto rate = [](int32_t tokens, double ms) { return ms > 0 ? 1000. * tokens / ms : 0.; };
    const auto ttft = ttfb_ms > 0 ? ttfb_ms : compile_ms + pre.prefill_total_ms;
    response["timings"] = {
        {"ttfb_ms", ttft}, {"ttft_ms", ttft}, {"total_ms", total_ms}, {"prompt_compile_ms", compile_ms},
        {"prefill_total_ms", pre.prefill_total_ms}, {"prefill_decode_ms", pre.prefill_decode_ms},
        {"cache_restore_ms", pre.cache_restore_ms}, {"cache_rerope_ms", pre.cache_rerope_ms},
        {"cache_store_ms", fin.cache_store_ms}, {"cache_prune_ms", fin.cache_prune_ms},
        {"cache_rotate_ms", 0.}, {"cache_serialize_ms", fin.cache_serialize_ms},
        {"generation_ms", gen_ms}, {"generation_tps", rate(generated, gen_ms)},
        {"prompt_eval_tps", rate(pre.decoded_tokens, pre.prefill_decode_ms)},
        {"effective_prompt_tps", rate(pre.prompt_tokens, pre.prefill_total_ms)},
    };
    auto segments = json::array();
    for (const auto& seg : pre.segments) {
        const auto it = fin.stored_blocks.find(seg.msg_hash);
        const bool stored = it != fin.stored_blocks.end() && seg.status == "miss";
        json item = {
            {"index", seg.index}, {"name", seg.name}, {"role", seg.role}, {"msg_hash", seg.msg_hash},
            {"start_pos", seg.start_pos}, {"end_pos", seg.end_pos}, {"n_tokens", seg.n_tokens},
            {"status", seg.status}, {"rerope_shift", seg.rerope_shift}, {"reuse_count", seg.reuse_count},
            {"kv_bytes", stored ? it->second.bytes : seg.kv_bytes}, {"restore_ms", seg.restore_ms},
            {"stored", stored},
        };
        if (seg.cached_base_pos) item["cached_base_pos"] = *seg.cached_base_pos;
        if (stored || seg.first_inserted_at > 0) {
            item["first_inserted_at"] = stored ? it->second.first_inserted_at : seg.first_inserted_at;
            item["last_used_at"] = stored ? it->second.last_used_at : seg.last_used_at;
        }
        segments.push_back(std::move(item));
    }
    response["covas_cache"] = {
        {"mode", pre.mode}, {"enabled", pre.cache_enabled}, {"task_hash", pre.task_hash},
        {"prompt_tokens", pre.prompt_tokens}, {"cached_tokens", pre.cached_tokens},
        {"decoded_tokens", pre.decoded_tokens}, {"cache_hits", pre.cache_hits}, {"cache_misses", pre.cache_misses},
        {"hit_ratio", pre.prompt_tokens ? double(pre.cached_tokens) / pre.prompt_tokens : 0.},
        {"stored_entries", fin.stored_entries}, {"stored_bytes", fin.stored_bytes},
        {"task_entry_count", fin.task_entry_count}, {"task_total_bytes", fin.task_total_bytes},
        {"evicted_entries", fin.evicted_entries}, {"evicted_bytes", fin.evicted_bytes},
        {"cache_total_entries", fin.cache_total_entries}, {"cache_total_bytes", fin.cache_total_bytes},
        {"cache_pressure", fin.cache_pressure}, {"segments", std::move(segments)},
    };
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

std::string reasoning_effort(const json& req, const EngineConfig& config) {
    return req.contains("reasoning_effort") && req["reasoning_effort"].is_string()
        ? req["reasoning_effort"].get<std::string>() : config.default_reasoning_effort;
}

bool thinking_enabled(const json& req, const EngineConfig& config) {
    if (req.contains("enable_thinking") && req["enable_thinking"].is_boolean())
        return req["enable_thinking"].get<bool>();
    const auto kwargs = req.find("chat_template_kwargs");
    if (kwargs != req.end() && kwargs->contains("enable_thinking") && (*kwargs)["enable_thinking"].is_boolean())
        return (*kwargs)["enable_thinking"].get<bool>();
    const auto effort = reasoning_effort(req, config);
    return effort.empty() ? config.default_enable_thinking : effort != "none" && effort != "off";
}

ChatSessionConfig parse_chat_config(const json& req, const EngineConfig& config) {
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
            if (std::none_of(scfg.tools.begin(), scfg.tools.end(), [&](const ChatTool& tool) {
                    return tool.name == scfg.allowed_tools.front();
                })) throw std::invalid_argument("tool_choice specifies an unknown function");
        }
    }
    if (scfg.tool_choice != "none" && scfg.tool_choice != "auto" && scfg.tool_choice != "required")
        throw std::invalid_argument("Invalid tool_choice");
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
        for (const auto& [key, val] : req["chat_template_kwargs"].items())
            scfg.chat_template_kwargs[key] = val.dump();
    }
    scfg.parallel_tool_calls = req.value("parallel_tool_calls", true);
    scfg.add_generation_prompt = req.value("add_generation_prompt", true);
    scfg.enable_thinking = thinking_enabled(req, config);
    // llama.cpp merges extra template variables last. Keep the sampler and template in sync.
    scfg.chat_template_kwargs.erase("enable_thinking");
    scfg.reasoning_format = req.value("reasoning_format", config.default_reasoning_format);
    if (req.contains("chat_template") && req["chat_template"].is_string()) {
        scfg.custom_template = req["chat_template"].get<std::string>();
    }
    if (req.contains("grammar") && req["grammar"].is_string()) {
        scfg.grammar = req["grammar"].get<std::string>();
    }
    scfg.json_schema = req.value("json_schema", "");
    if (req.contains("response_format") && req["response_format"].is_object()) {
        const auto& rf = req["response_format"];
        if (rf.value("type", "") == "json_schema" && rf.contains("json_schema") &&
            rf["json_schema"].contains("schema")) {
            scfg.json_schema = rf["json_schema"]["schema"].dump();
        }
    }

    return scfg;
}

SamplerConfig parse_sampler_config(const json& req, SamplerConfig s = {}, bool normalize = false) {
    s.typical_p = req.value("typical_p", s.typical_p);
    s.penalty_last_n = req.value("penalty_last_n", s.penalty_last_n);
    if (req.contains("seed") && req["seed"].is_number_integer()) {
        s.seed = req["seed"].get<uint32_t>();
    }
    if (req.contains("temperature") && req["temperature"].is_number()) {
        const float requested = req["temperature"].get<float>();
        if (requested < 0) throw std::invalid_argument("temperature must be >= 0");
        s.temperature = normalize ? requested * s.temperature : requested;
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
    } else if (req.contains("repetition_penalty") && req["repetition_penalty"].is_number()) {
        s.repeat_penalty = req["repetition_penalty"].get<float>();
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
    if (req.contains("grammar") && req["grammar"].is_string()) {
        s.grammar = req["grammar"].get<std::string>();
    }
    if (req.contains("grammar_root") && req["grammar_root"].is_string() && !req["grammar_root"].get<std::string>().empty()) {
        s.grammar_root = req["grammar_root"].get<std::string>();
    }
    return s;
}

json sampling_json(const SamplerConfig& s) {
    return {
        {"temperature", s.temperature}, {"top_p", s.top_p}, {"top_k", s.top_k},
        {"min_p", s.min_p}, {"typical_p", s.typical_p}, {"penalty_last_n", s.penalty_last_n},
        {"repeat_penalty", s.repeat_penalty}, {"presence_penalty", s.presence_penalty},
        {"frequency_penalty", s.frequency_penalty},
    };
}

/// Sanitize arbitrary bytes into valid UTF-8 (replacing incomplete/invalid sequences with U+FFFD).
std::string sanitize_utf8(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    size_t i = 0;
    const size_t n = in.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else if ((c & 0xE0) == 0xC0) {
            if (i + 1 < n && (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 && c >= 0xC2) {
                out.append(in, i, 2);
                i += 2;
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 < n &&
                (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(in[i + 2]) & 0xC0) == 0x80) {
                out.append(in, i, 3);
                i += 3;
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
        } else if ((c & 0xF8) == 0xF0 && c <= 0xF4) {
            if (i + 3 < n &&
                (static_cast<unsigned char>(in[i + 1]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(in[i + 2]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(in[i + 3]) & 0xC0) == 0x80) {
                out.append(in, i, 4);
                i += 4;
            } else {
                out.append("\xEF\xBF\xBD");
                ++i;
            }
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    return out;
}

/// Return the largest prefix length <= `limit` of `s` that does not split a trailing UTF-8 sequence.
size_t utf8_complete_prefix_len(const std::string& s, size_t limit) {
    if (limit == 0) return 0;
    const size_t n = std::min(limit, s.size());
    size_t back = 0;
    while (back < 3 && back < n) {
        const unsigned char c = static_cast<unsigned char>(s[n - 1 - back]);
        if ((c & 0x80) == 0x00) {
            return n;
        }
        if ((c & 0xC0) == 0xC0) {
            size_t expected = 1;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            if (back + 1 < expected) {
                return n - 1 - back;
            }
            return n;
        }
        ++back;
    }
    return n;
}

class TokenLogprobs {
public:
    explicit TokenLogprobs(const json& req, int32_t offset = 0) : offset_(offset) {
        if (req.contains("logprobs")) {
            const auto& value = req["logprobs"];
            if (value.is_number_integer()) k_ = value.get<int32_t>();
            if (value.is_boolean() && value.get<bool>()) k_ = std::max(1, req.value("top_logprobs", 1));
        }
    }

    void record(Context& ctx, Model& model, int32_t tok, const std::string& piece) {
        if (k_ <= 0) return;
        const auto top = ctx.get_top_logprobs(-1, k_);
        float chosen_lp = 0.0f;
        bool found_chosen = false;
        json top_map = json::object();
        for (const auto& tlp : top) {
            const std::string tp = sanitize_utf8(model.token_to_piece(tlp.token, 0, false));
            top_map[tp] = tlp.logprob;
            if (tlp.token == tok) {
                chosen_lp = tlp.logprob;
                found_chosen = true;
            }
        }
        if (!found_chosen) {
            const auto logits = ctx.get_logits(-1);
            if (tok >= 0 && static_cast<size_t>(tok) < logits.size()) {
                const float max_l = *std::max_element(logits.begin(), logits.end());
                double sum_exp = 0.0;
                for (float l : logits) sum_exp += std::exp(static_cast<double>(l - max_l));
                chosen_lp = static_cast<float>(static_cast<double>(logits[tok] - max_l) - std::log(sum_exp));
            }
        }
        const std::string safe_piece = sanitize_utf8(piece);
        ids_.push_back(tok);
        tokens_.push_back(safe_piece);
        values_.push_back(chosen_lp);
        tops_.push_back(std::move(top_map));
        offsets_.push_back(offset_);
        offset_ += static_cast<int32_t>(safe_piece.size());
        pending_ = true;
    }

    bool pending() const { return pending_; }

    void attach(json& delta) {
        if (!pending_) return;
        delta["logprob"] = {{"token_id", ids_.back()}, {"token", tokens_.back()},
                            {"logprob", values_.back()}, {"top_logprobs", tops_.back()}};
        pending_ = false;
    }

    void finish(json& output) {
        if (k_ <= 0) return;
        output["logprobs"] = {{"tokens", std::move(tokens_)}, {"token_ids", std::move(ids_)},
                              {"token_logprobs", std::move(values_)}, {"top_logprobs", std::move(tops_)},
                              {"text_offset", std::move(offsets_)}};
    }

private:
    int32_t k_ = 0;
    int32_t offset_;
    bool pending_ = false;
    json ids_ = json::array();
    json tokens_ = json::array();
    json values_ = json::array();
    json tops_ = json::array();
    json offsets_ = json::array();
};

/// Holds back potential stop-string prefixes and incomplete UTF-8 byte sequences so
/// stop strings never leak into streamed/final text and every emitted delta is valid UTF-8.
class StopAndUtf8Buffer {
public:
    explicit StopAndUtf8Buffer(std::vector<std::string> stops) : stops_(std::move(stops)) {
        for (const auto& s : stops_) {
            if (s.size() > max_stop_len_) max_stop_len_ = s.size();
        }
    }

    bool push(const std::string& piece, std::string& safe_out) {
        safe_out.clear();
        pending_ += piece;
        if (!stops_.empty()) {
            size_t earliest = std::string::npos;
            for (const auto& s : stops_) {
                if (s.empty()) continue;
                const size_t idx = pending_.find(s);
                if (idx != std::string::npos && idx < earliest) {
                    earliest = idx;
                }
            }
            if (earliest != std::string::npos) {
                safe_out = sanitize_utf8(pending_.substr(0, earliest));
                pending_.clear();
                return true;
            }
        }
        size_t hold = 0;
        if (max_stop_len_ > 1 && !pending_.empty()) {
            const size_t max_check = std::min(pending_.size(), max_stop_len_ - 1);
            for (size_t k = max_check; k >= 1; --k) {
                const std::string_view tail(pending_.data() + pending_.size() - k, k);
                bool is_prefix = false;
                for (const auto& s : stops_) {
                    if (s.size() > k && std::string_view(s.data(), k) == tail) {
                        is_prefix = true;
                        break;
                    }
                }
                if (is_prefix) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t safe_limit = pending_.size() - hold;
        const size_t emit_len = utf8_complete_prefix_len(pending_, safe_limit);
        if (emit_len > 0) {
            safe_out = sanitize_utf8(pending_.substr(0, emit_len));
            pending_.erase(0, emit_len);
        }
        return false;
    }

    std::string flush() {
        std::string out = sanitize_utf8(pending_);
        pending_.clear();
        return out;
    }

private:
    std::vector<std::string> stops_;
    size_t max_stop_len_ = 0;
    std::string pending_;
};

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

ChatSessionConfig chat_config_from_json(const std::string& request_json) {
    return parse_chat_config(json::parse(request_json), EngineConfig{});
}

NativeEngine::NativeEngine(const EngineConfig& config) : config_(config) {
    init_backend();
    if (config_.model_path.empty()) {
        throw std::invalid_argument("EngineConfig.model_path must not be empty");
    }

    const std::filesystem::path p(config_.model_path);
    filename_ = p.filename().string();
    model_id_ = config_.model_alias.empty() ? p.stem().string() : config_.model_alias;

    const auto& entry = catalog_entry(filename_);
    const auto sampling = entry.value("sampling", json::object());
    thinking_defaults_ = parse_sampler_config(sampling);
    non_thinking_defaults_ = parse_sampler_config(
        sampling.value("non_thinking", json::object()), thinking_defaults_);
    if (config_.default_temperature) {
        const auto temperature = *config_.default_temperature;
        if (!(temperature >= 0 && temperature <= 2))
            throw std::invalid_argument("default_temperature must be between 0 and 2");
        thinking_defaults_.temperature = non_thinking_defaults_.temperature = temperature;
    }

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

    pipeline_ = std::make_unique<PromptPipeline>(
        model_, config_.chat_template, config_.chat_template_patches, config_.split_tokens
    );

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
    refresh_kv_snapshot_locked();
}

std::shared_ptr<NativeEngine> NativeEngine::from_json(const std::string& config_json) {
    auto j = json::parse(config_json);
    EngineConfig cfg;
    cfg.model_path = j.at("model_path").get<std::string>();
    const auto& entry = catalog_entry(std::filesystem::path(cfg.model_path).filename().string());
    for (const auto* key : {"chat_template_patches", "split_tokens"}) {
        if (!j.contains(key) && entry.contains(key)) j[key] = entry[key];
    }
    if (j.contains("default_temperature") && !j["default_temperature"].is_null())
        cfg.default_temperature = j["default_temperature"].get<float>();
    cfg.normalize_requested_temperature = j.value("normalize_requested_temperature", true);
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
    if (j.contains("kv_cache_enabled") && j["kv_cache_enabled"].is_boolean()) {
        cfg.kv_cache_enabled = j["kv_cache_enabled"].get<bool>();
    }
    if (j.contains("kv_cache_mode")) cfg.kv_cache_mode = j["kv_cache_mode"];
    if (j.contains("kv_cache_storage")) cfg.kv_cache_storage = j["kv_cache_storage"];
    if (j.contains("kv_cache_max_bytes") && !j["kv_cache_max_bytes"].is_null()) {
        cfg.kv_cache_max_bytes = j["kv_cache_max_bytes"].get<uint64_t>();
    } else if (j.contains("kv_cache_max_mb") && !j["kv_cache_max_mb"].is_null()) {
        cfg.kv_cache_max_bytes = static_cast<uint64_t>(j["kv_cache_max_mb"].get<double>() * 1024.0 * 1024.0);
    }
    if (j.contains("kv_cache_max_entries") && !j["kv_cache_max_entries"].is_null()) {
        cfg.pruning.max_entries = j["kv_cache_max_entries"].get<uint64_t>();
    }
    if (j.contains("kv_cache_pin_task_root") && j["kv_cache_pin_task_root"].is_boolean()) {
        cfg.pruning.pin_task_root = j["kv_cache_pin_task_root"].get<bool>();
    }
    if (j.contains("kv_cache_target_ratio") && j["kv_cache_target_ratio"].is_number()) {
        cfg.pruning.target_ratio = j["kv_cache_target_ratio"].get<double>();
    }
    if (j.contains("kv_cache_recency_weight") && j["kv_cache_recency_weight"].is_number()) {
        cfg.pruning.recency_weight = j["kv_cache_recency_weight"].get<double>();
    }
    if (j.contains("kv_cache_frequency_weight") && j["kv_cache_frequency_weight"].is_number()) {
        cfg.pruning.frequency_weight = j["kv_cache_frequency_weight"].get<double>();
    }
    if (j.contains("kv_cache_recency_half_life_seconds") && j["kv_cache_recency_half_life_seconds"].is_number()) {
        cfg.pruning.recency_half_life_seconds = j["kv_cache_recency_half_life_seconds"].get<double>();
    }
    if (j.contains("kv_cache_recency_half_life_requests") && j["kv_cache_recency_half_life_requests"].is_number_integer()) {
        cfg.pruning.recency_half_life_requests = j["kv_cache_recency_half_life_requests"].get<int32_t>();
    }
    if (j.contains("kv_cache_target_ctx_multiplier")) {
        cfg.kv_cache_target_ctx_multiplier = j["kv_cache_target_ctx_multiplier"];
    }
    if (j.contains("kv_cache_max_tokens_per_chunk")) {
        cfg.kv_cache_max_tokens_per_chunk = j["kv_cache_max_tokens_per_chunk"];
    }
    if (j.contains("chat_template")) cfg.chat_template = j["chat_template"];
    if (j.contains("chat_template_patches") && j["chat_template_patches"].is_array()) {
        for (const auto& item : j["chat_template_patches"]) {
            if (item.is_object() && item.contains("find") && item["find"].is_string()) {
                cfg.chat_template_patches.push_back(TemplatePatch{
                    item["find"].get<std::string>(),
                    item.value("replace", std::string{}),
                });
            }
        }
    }
    if (j.contains("split_tokens") && j["split_tokens"].is_array()) {
        for (const auto& item : j["split_tokens"]) {
            if (item.is_string() && !item.get<std::string>().empty()) {
                cfg.split_tokens.push_back(item.get<std::string>());
            }
        }
    }
    cfg.check_tensors = j.value("check_tensors", cfg.check_tensors);
    cfg.kv_cache_checkpoints = j.value("kv_cache_checkpoints", cfg.kv_cache_checkpoints);
    cfg.kv_cache_max_slot_checkpoints = j.value("kv_cache_max_slot_checkpoints", cfg.kv_cache_max_slot_checkpoints);
    cfg.kv_cache_prefix_snapshots = j.value("kv_cache_prefix_snapshots", cfg.kv_cache_prefix_snapshots);
    cfg.reasoning_budget_minimal = j.value("reasoning_budget_minimal", cfg.reasoning_budget_minimal);
    cfg.reasoning_budget_low = j.value("reasoning_budget_low", cfg.reasoning_budget_low);
    cfg.reasoning_budget_medium = j.value("reasoning_budget_medium", cfg.reasoning_budget_medium);
    cfg.reasoning_budget_high = j.value("reasoning_budget_high", cfg.reasoning_budget_high);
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

    auto scfg = parse_chat_config(req, config_);
    const auto effort = reasoning_effort(req, config_);
    bool template_effort = false;
    if (!effort.empty()) {
        const auto caps = model_->chat_template_caps(scfg.custom_template.empty() ?
            config_.chat_template : scfg.custom_template);
        const auto contains = [&](const auto& values) {
            return std::find(values.begin(), values.end(), effort) != values.end();
        };
        if (contains(caps.reasoning_effort_rejected))
            throw std::invalid_argument("reasoning_effort " + effort + " is rejected by the chat template");
        const std::vector<std::string> standard{"none", "off", "minimal", "low", "medium", "high", "max"};
        if (!contains(standard) && !contains(caps.reasoning_effort_levels))
            throw std::invalid_argument("Unsupported reasoning_effort " + effort);
        template_effort = caps.supports_reasoning_effort &&
            ((effort != "none" && effort != "off") || contains(caps.reasoning_effort_levels));
        if (template_effort) scfg.chat_template_kwargs.try_emplace("reasoning_effort", json(effort).dump());
    }

    const int32_t max_tokens = req.value("max_completion_tokens", req.value("max_tokens", config_.default_max_tokens));
    const int32_t seq_id = req.value("seq_id", 0);
    const bool use_cache = config_.kv_cache_enabled && req.value("use_cache", true);

    auto compiled = pipeline_->compile_chat(scfg);
    const double compile_ms = elapsed_ms(t_req0);
    auto pre = kv_->prefill(compiled, seq_id, use_cache, cancel_flag, on_event);

    SamplerConfig samp_cfg = parse_sampler_config(req,
        scfg.enable_thinking ? thinking_defaults_ : non_thinking_defaults_, config_.normalize_requested_temperature);
    int32_t r_budget = template_effort ? -1 : resolve_reasoning_budget(effort, scfg.enable_thinking);
    if (req.contains("reasoning_budget") && req["reasoning_budget"].is_number_integer()) {
        r_budget = req["reasoning_budget"].get<int32_t>();
    }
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
    std::vector<int32_t> decoded_tokens;
    StopAndUtf8Buffer stop_buf(stops);

    TokenLogprobs logprobs(req);
    auto emit_chat_piece = [&](const std::string& safe_txt, int32_t tok_id) {
        if (safe_txt.empty()) return;
        raw_accum += safe_txt;
        if (compiled.chat_session) {
            const auto deltas = compiled.chat_session->feed_token(safe_txt, tok_id);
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
                        logprobs.attach(dj);
                        on_delta(dj.dump());
                    }
                }
            }
        } else if (on_delta) {
            json delta = {{"content", safe_txt}};
            logprobs.attach(delta);
            on_delta(delta.dump());
        }
    };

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
            ++n_gen;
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

            std::string safe_txt;
            const bool hit_stop = stop_buf.push(piece, safe_txt);
            logprobs.record(*ctx_, *model_, tok, piece);
            emit_chat_piece(safe_txt, tok);
            if (on_delta && logprobs.pending()) {
                // A parser may buffer the token or emit several deltas for it.
                json pending;
                logprobs.attach(pending);
                on_delta(pending.dump());
            }

            if (hit_stop) {
                finish_reason = "stop";
                break;
            }
            if (step + 1 < max_tokens) {
                if (ctx_->decode_tokens({tok}, pos, seq_id, true) != 0) {
                    break;
                }
                decoded_tokens.push_back(tok);
                ++pos;
            }
        }
        const std::string tail_txt = stop_buf.flush();
        emit_chat_piece(tail_txt, -1);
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
    if (use_cache && !decoded_tokens.empty()) {
        kv_->commit_tokens(seq_id, decoded_tokens);
    }
    const auto fin = use_cache ? kv_->finalize_request(pre, on_event) : FinalizeResult{};
    refresh_kv_snapshot_locked();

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
        pre.aborted, fin.stored_entries,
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

    json out_json = {
        {"model", model_id_},
        {"message", msg_json},
        {"finish_reason", finish_reason},
        {"usage", {
            {"prompt_tokens", pre.prompt_tokens},
            {"completion_tokens", n_gen},
            {"total_tokens", pre.prompt_tokens + n_gen},
            {"prompt_tokens_details", {{"cached_tokens", pre.cached_tokens}}},
        }},
    };
    out_json["sampling"] = sampling_json(samp_cfg);
    add_telemetry(out_json, pre, fin, compile_ms, ttfb_ms, gen_ms, n_gen, elapsed_ms(t_req0));
    logprobs.finish(out_json);
    return out_json.dump();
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
    const bool use_cache = config_.kv_cache_enabled && req.value("use_cache", true);
    auto compiled = pipeline_->compile_text(prompt_text, true);
    const double compile_ms = elapsed_ms(t_req0);
    auto pre = kv_->prefill(compiled, seq_id, use_cache, cancel_flag, on_event);

    const auto samp_cfg = parse_sampler_config(req,
        thinking_enabled(req, config_) ? thinking_defaults_ : non_thinking_defaults_,
        config_.normalize_requested_temperature);
    Sampler sampler(model_, samp_cfg, nullptr);
    const auto stops = parse_stops(req);

    std::string finish_reason = pre.aborted ? "cancelled" : "length";
    std::string out_text;
    std::vector<int32_t> decoded_tokens;
    StopAndUtf8Buffer stop_buf(stops);
    TokenLogprobs logprobs(req, static_cast<int32_t>(prompt_text.size()));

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
            logprobs.record(*ctx_, *model_, tok, piece);
            ++n_gen;
            std::string safe_txt;
            const bool hit_stop = stop_buf.push(piece, safe_txt);
            if (!safe_txt.empty() || logprobs.pending()) {
                out_text += safe_txt;
                if (on_delta) {
                    json delta = {{"text", safe_txt}};
                    logprobs.attach(delta);
                    on_delta(delta.dump());
                }
            }
            if (hit_stop) {
                finish_reason = "stop";
                break;
            }
            if (step + 1 < max_tokens) {
                if (ctx_->decode_tokens({tok}, pos, seq_id, true) != 0) break;
                decoded_tokens.push_back(tok);
                ++pos;
            }
        }
        const std::string tail_txt = stop_buf.flush();
        if (!tail_txt.empty()) {
            out_text += tail_txt;
            if (on_delta) {
                on_delta(json{{"text", tail_txt}}.dump());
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
    if (use_cache && !decoded_tokens.empty()) {
        kv_->commit_tokens(seq_id, decoded_tokens);
    }
    const auto fin = use_cache ? kv_->finalize_request(pre, on_event) : FinalizeResult{};
    refresh_kv_snapshot_locked();

    metrics_.record(RequestMetricRecord{
        pre.task_hash, pre.prompt_tokens, pre.cached_tokens, pre.decoded_tokens, n_gen,
        ttfb_ms > 0.0 ? ttfb_ms : pre.prefill_total_ms, pre.prefill_total_ms, pre.prefill_decode_ms,
        pre.cache_restore_ms, pre.cache_rerope_ms, fin.cache_store_ms, gen_ms,
        fin.stored_bytes, fin.evicted_bytes, fin.evicted_entries, pre.aborted, fin.stored_entries,
    });

    json out_json = {
        {"model", model_id_},
        {"text", out_text},
        {"finish_reason", finish_reason},
        {"usage", {
            {"prompt_tokens", pre.prompt_tokens},
            {"completion_tokens", n_gen},
            {"total_tokens", pre.prompt_tokens + n_gen},
            {"prompt_tokens_details", {{"cached_tokens", pre.cached_tokens}}},
        }},
    };
    out_json["sampling"] = sampling_json(samp_cfg);
    add_telemetry(out_json, pre, fin, compile_ms, ttfb_ms, gen_ms, n_gen, elapsed_ms(t_req0));
    logprobs.finish(out_json);
    return out_json.dump();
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
    auto profile = json::parse(kv_memory_profile_to_json(profile_, filename_));
    const bool thinking = thinking_enabled(json::object(), config_);
    profile["sampling"] = sampling_json(thinking ? thinking_defaults_ : non_thinking_defaults_);
    profile["normalize_requested_temperature"] = config_.normalize_requested_temperature;
    const auto& entry = catalog_entry(filename_);
    if (entry.contains("sampling_sources")) profile["sampling_sources"] = entry["sampling_sources"];
    return profile.dump();
}

void NativeEngine::refresh_kv_snapshot_locked() const {
    const std::string snap = kv_ ? kv_->stats_json() : "{}";
    std::lock_guard<std::mutex> slock(snapshot_mu_);
    last_kv_status_json_ = snap;
}

std::string NativeEngine::kv_status_json() const {
    std::unique_lock<std::mutex> lock(engine_mu_, std::try_to_lock);
    if (lock.owns_lock()) {
        refresh_kv_snapshot_locked();
    }
    std::lock_guard<std::mutex> slock(snapshot_mu_);
    return last_kv_status_json_;
}

void NativeEngine::kv_clear(std::optional<int32_t> seq_id, const std::string& task_hash) {
    std::lock_guard<std::mutex> lock(engine_mu_);
    kv_->clear(seq_id, task_hash);
    refresh_kv_snapshot_locked();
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
    refresh_kv_snapshot_locked();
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
    return metrics_.snapshot_json(kv_status_json());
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
