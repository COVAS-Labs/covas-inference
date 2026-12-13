#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "covas/backend.hpp"
#include "covas/chat.hpp"
#include "covas/context.hpp"
#include "covas/engine.hpp"
#include "covas/model.hpp"
#include "covas/sampler.hpp"
#include "covas/types.hpp"

namespace nb = nanobind;
using namespace covas;

void bind_cache(nb::module_& m);

NB_MODULE(_native, m) {
    m.doc() = "Native C++20 llama.cpp inference bindings for covas-inference";

    m.attr("STATE_SEQ_FLAG_NONE") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_NONE);
    m.attr("STATE_SEQ_FLAG_PARTIAL_ONLY") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    m.attr("STATE_SEQ_FLAG_ATTN_ONLY") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_ATTN_ONLY);
    m.attr("STATE_SEQ_FLAG_ON_DEVICE") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

    nb::enum_<LogLevel>(m, "LogLevel")
        .value("ERROR", LogLevel::Error)
        .value("WARN", LogLevel::Warn)
        .value("INFO", LogLevel::Info)
        .value("DEBUG", LogLevel::Debug);

    nb::class_<DeviceInfo>(m, "DeviceInfo")
        .def(nb::init<>())
        .def_rw("name", &DeviceInfo::name)
        .def_rw("description", &DeviceInfo::description)
        .def_rw("type", &DeviceInfo::type)
        .def_rw("memory_free", &DeviceInfo::memory_free)
        .def_rw("memory_total", &DeviceInfo::memory_total);

    nb::class_<BackendInfo>(m, "BackendInfo")
        .def(nb::init<>())
        .def_rw("llama_version", &BackendInfo::llama_version)
        .def_rw("system_info", &BackendInfo::system_info)
        .def_rw("supports_gpu_offload", &BackendInfo::supports_gpu_offload)
        .def_rw("supports_mmap", &BackendInfo::supports_mmap)
        .def_rw("supports_mlock", &BackendInfo::supports_mlock)
        .def_rw("max_devices", &BackendInfo::max_devices)
        .def_rw("max_parallel_sequences", &BackendInfo::max_parallel_sequences)
        .def_rw("devices", &BackendInfo::devices);

    nb::class_<ModelConfig>(m, "ModelConfig")
        .def(
            "__init__",
            [](ModelConfig* self,
               std::string model_path,
               int32_t n_gpu_layers,
               int32_t main_gpu,
               int32_t split_mode,
               bool vocab_only,
               bool check_tensors,
               std::string device) {
                new (self) ModelConfig{};
                self->model_path = std::move(model_path);
                self->n_gpu_layers = n_gpu_layers;
                self->main_gpu = main_gpu;
                self->split_mode = split_mode;
                self->device = std::move(device);
                self->vocab_only = vocab_only;
                self->check_tensors = check_tensors;
            },
            nb::arg("model_path") = "",
            nb::arg("n_gpu_layers") = -1,
            nb::arg("main_gpu") = 0,
            nb::arg("split_mode") = 1,
            nb::arg("vocab_only") = false,
            nb::arg("check_tensors") = false,
            nb::arg("device") = ""
        )
        .def_rw("model_path", &ModelConfig::model_path)
        .def_rw("n_gpu_layers", &ModelConfig::n_gpu_layers)
        .def_rw("main_gpu", &ModelConfig::main_gpu)
        .def_rw("split_mode", &ModelConfig::split_mode)
        .def_rw("device", &ModelConfig::device)
        .def_rw("vocab_only", &ModelConfig::vocab_only)
        .def_rw("check_tensors", &ModelConfig::check_tensors);

    nb::class_<ModelInfo>(m, "ModelInfo")
        .def(nb::init<>())
        .def_rw("description", &ModelInfo::description)
        .def_rw("chat_template", &ModelInfo::chat_template)
        .def_rw("n_vocab", &ModelInfo::n_vocab)
        .def_rw("n_ctx_train", &ModelInfo::n_ctx_train)
        .def_rw("n_embd", &ModelInfo::n_embd)
        .def_rw("n_layer", &ModelInfo::n_layer)
        .def_rw("n_head", &ModelInfo::n_head)
        .def_rw("n_head_kv", &ModelInfo::n_head_kv)
        .def_rw("n_params", &ModelInfo::n_params)
        .def_rw("size_bytes", &ModelInfo::size_bytes)
        .def_rw("bos_token", &ModelInfo::bos_token)
        .def_rw("eos_token", &ModelInfo::eos_token)
        .def_rw("eot_token", &ModelInfo::eot_token)
        .def_rw("add_bos", &ModelInfo::add_bos)
        .def_rw("add_eos", &ModelInfo::add_eos)
        .def_rw("has_encoder", &ModelInfo::has_encoder)
        .def_rw("has_decoder", &ModelInfo::has_decoder)
        .def_rw("is_recurrent", &ModelInfo::is_recurrent)
        .def_rw("is_hybrid", &ModelInfo::is_hybrid)
        .def_rw("n_swa", &ModelInfo::n_swa);

    nb::class_<ContextConfig>(m, "ContextConfig")
        .def(
            "__init__",
            [](ContextConfig* self,
               uint32_t n_ctx,
               uint32_t n_batch,
               uint32_t n_ubatch,
               uint32_t n_seq_max,
               int32_t n_threads,
               int32_t n_threads_batch,
               int32_t flash_attn,
               bool offload_kqv,
               bool kv_unified,
               bool swa_full,
               std::string type_k,
               std::string type_v,
               bool embeddings,
               bool no_perf,
               uint32_t gpu_yield_ms) {
                new (self) ContextConfig{};
                self->n_ctx = n_ctx;
                self->n_batch = n_batch;
                self->n_ubatch = n_ubatch;
                self->gpu_yield_ms = gpu_yield_ms;
                self->n_seq_max = n_seq_max;
                self->n_threads = n_threads;
                self->n_threads_batch = n_threads_batch;
                self->flash_attn = flash_attn;
                self->offload_kqv = offload_kqv;
                self->kv_unified = kv_unified;
                self->swa_full = swa_full;
                self->type_k = std::move(type_k);
                self->type_v = std::move(type_v);
                self->embeddings = embeddings;
                self->no_perf = no_perf;
            },
            nb::arg("n_ctx") = 4096,
            nb::arg("n_batch") = 2048,
            nb::arg("n_ubatch") = 512,
            nb::arg("n_seq_max") = 4,
            nb::arg("n_threads") = 0,
            nb::arg("n_threads_batch") = 0,
            nb::arg("flash_attn") = -1,
            nb::arg("offload_kqv") = true,
            nb::arg("kv_unified") = false,
            nb::arg("swa_full") = true,
            nb::arg("type_k") = "f16",
            nb::arg("type_v") = "f16",
            nb::arg("embeddings") = false,
            nb::arg("no_perf") = false,
            nb::arg("gpu_yield_ms") = 0
        )
        .def_rw("n_ctx", &ContextConfig::n_ctx)
        .def_rw("n_batch", &ContextConfig::n_batch)
        .def_rw("n_ubatch", &ContextConfig::n_ubatch)
        .def_rw("gpu_yield_ms", &ContextConfig::gpu_yield_ms)
        .def_rw("n_seq_max", &ContextConfig::n_seq_max)
        .def_rw("n_threads", &ContextConfig::n_threads)
        .def_rw("n_threads_batch", &ContextConfig::n_threads_batch)
        .def_rw("flash_attn", &ContextConfig::flash_attn)
        .def_rw("offload_kqv", &ContextConfig::offload_kqv)
        .def_rw("kv_unified", &ContextConfig::kv_unified)
        .def_rw("swa_full", &ContextConfig::swa_full)
        .def_rw("type_k", &ContextConfig::type_k)
        .def_rw("type_v", &ContextConfig::type_v)
        .def_rw("embeddings", &ContextConfig::embeddings)
        .def_rw("no_perf", &ContextConfig::no_perf);

    nb::class_<BatchEntry>(m, "BatchEntry")
        .def(
            "__init__",
            [](BatchEntry* self,
               int32_t token,
               int32_t pos,
               std::vector<int32_t> seq_ids,
               bool output_logits) {
                new (self) BatchEntry{
                    token,
                    pos,
                    std::move(seq_ids),
                    output_logits,
                };
            },
            nb::arg("token") = static_cast<int32_t>(LLAMA_TOKEN_NULL),
            nb::arg("pos") = 0,
            nb::arg("seq_ids") = std::vector<int32_t>{0},
            nb::arg("output_logits") = false
        )
        .def_rw("token", &BatchEntry::token)
        .def_rw("pos", &BatchEntry::pos)
        .def_rw("seq_ids", &BatchEntry::seq_ids)
        .def_rw("output_logits", &BatchEntry::output_logits);

    nb::class_<SamplerConfig>(m, "SamplerConfig")
        .def(
            "__init__",
            [](SamplerConfig* self,
               uint32_t seed,
               float temperature,
               int32_t top_k,
               float top_p,
               float min_p,
               float typical_p,
               int32_t penalty_last_n,
               float repeat_penalty,
               float frequency_penalty,
               float presence_penalty,
               std::vector<std::pair<int32_t, float>> logit_bias,
               std::string grammar,
               std::string grammar_root,
               int32_t reasoning_budget_tokens,
               std::string reasoning_budget_start_tag,
               std::vector<std::string> reasoning_budget_end_tags,
               std::string reasoning_budget_message) {
                new (self) SamplerConfig{
                    seed,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    typical_p,
                    penalty_last_n,
                    repeat_penalty,
                    frequency_penalty,
                    presence_penalty,
                    std::move(logit_bias),
                    std::move(grammar),
                    std::move(grammar_root),
                    reasoning_budget_tokens,
                    std::move(reasoning_budget_start_tag),
                    std::move(reasoning_budget_end_tags),
                    std::move(reasoning_budget_message),
                };
            },
            nb::arg("seed") = static_cast<uint32_t>(LLAMA_DEFAULT_SEED),
            nb::arg("temperature") = 0.7f,
            nb::arg("top_k") = 40,
            nb::arg("top_p") = 0.95f,
            nb::arg("min_p") = 0.05f,
            nb::arg("typical_p") = 1.0f,
            nb::arg("penalty_last_n") = 64,
            nb::arg("repeat_penalty") = 1.0f,
            nb::arg("frequency_penalty") = 0.0f,
            nb::arg("presence_penalty") = 0.0f,
            nb::arg("logit_bias") = std::vector<std::pair<int32_t, float>>{},
            nb::arg("grammar") = "",
            nb::arg("grammar_root") = "root",
            nb::arg("reasoning_budget_tokens") = -1,
            nb::arg("reasoning_budget_start_tag") = "",
            nb::arg("reasoning_budget_end_tags") = std::vector<std::string>{},
            nb::arg("reasoning_budget_message") =
                "\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
        )
        .def_rw("seed", &SamplerConfig::seed)
        .def_rw("temperature", &SamplerConfig::temperature)
        .def_rw("top_k", &SamplerConfig::top_k)
        .def_rw("top_p", &SamplerConfig::top_p)
        .def_rw("min_p", &SamplerConfig::min_p)
        .def_rw("typical_p", &SamplerConfig::typical_p)
        .def_rw("penalty_last_n", &SamplerConfig::penalty_last_n)
        .def_rw("repeat_penalty", &SamplerConfig::repeat_penalty)
        .def_rw("frequency_penalty", &SamplerConfig::frequency_penalty)
        .def_rw("presence_penalty", &SamplerConfig::presence_penalty)
        .def_rw("logit_bias", &SamplerConfig::logit_bias)
        .def_rw("grammar", &SamplerConfig::grammar)
        .def_rw("grammar_root", &SamplerConfig::grammar_root)
        .def_rw("reasoning_budget_tokens", &SamplerConfig::reasoning_budget_tokens)
        .def_rw("reasoning_budget_start_tag", &SamplerConfig::reasoning_budget_start_tag)
        .def_rw("reasoning_budget_end_tags", &SamplerConfig::reasoning_budget_end_tags)
        .def_rw("reasoning_budget_message", &SamplerConfig::reasoning_budget_message);

    nb::class_<ChatToolCall>(m, "ChatToolCall")
        .def(
            "__init__",
            [](ChatToolCall* self, std::string id, std::string name, std::string arguments) {
                new (self) ChatToolCall{std::move(id), std::move(name), std::move(arguments)};
            },
            nb::arg("id") = "",
            nb::arg("name") = "",
            nb::arg("arguments") = ""
        )
        .def_rw("id", &ChatToolCall::id)
        .def_rw("name", &ChatToolCall::name)
        .def_rw("arguments", &ChatToolCall::arguments);

    nb::class_<ChatMessage>(m, "ChatMessage")
        .def(
            "__init__",
            [](ChatMessage* self,
               std::string role,
               std::string content,
               std::string reasoning_content,
               std::vector<ChatToolCall> tool_calls,
               std::string tool_call_id,
               std::string tool_name) {
                new (self) ChatMessage{
                    std::move(role),
                    std::move(content),
                    std::move(reasoning_content),
                    std::move(tool_calls),
                    std::move(tool_call_id),
                    std::move(tool_name),
                };
            },
            nb::arg("role") = "",
            nb::arg("content") = "",
            nb::arg("reasoning_content") = "",
            nb::arg("tool_calls") = std::vector<ChatToolCall>{},
            nb::arg("tool_call_id") = "",
            nb::arg("tool_name") = ""
        )
        .def_rw("role", &ChatMessage::role)
        .def_rw("content", &ChatMessage::content)
        .def_rw("reasoning_content", &ChatMessage::reasoning_content)
        .def_rw("tool_calls", &ChatMessage::tool_calls)
        .def_rw("tool_call_id", &ChatMessage::tool_call_id)
        .def_rw("tool_name", &ChatMessage::tool_name);

    nb::class_<ChatTool>(m, "ChatTool")
        .def(
            "__init__",
            [](ChatTool* self, std::string name, std::string description, std::string parameters_json) {
                new (self) ChatTool{std::move(name), std::move(description), std::move(parameters_json)};
            },
            nb::arg("name") = "",
            nb::arg("description") = "",
            nb::arg("parameters_json") = "{}"
        )
        .def_rw("name", &ChatTool::name)
        .def_rw("description", &ChatTool::description)
        .def_rw("parameters_json", &ChatTool::parameters_json);

    nb::class_<ChatTemplateCaps>(m, "ChatTemplateCaps")
        .def(nb::init<>())
        .def_ro("supports_tools", &ChatTemplateCaps::supports_tools)
        .def_ro("supports_tool_calls", &ChatTemplateCaps::supports_tool_calls)
        .def_ro("supports_system_role", &ChatTemplateCaps::supports_system_role)
        .def_ro("supports_parallel_tool_calls", &ChatTemplateCaps::supports_parallel_tool_calls)
        .def_ro("supports_preserve_reasoning", &ChatTemplateCaps::supports_preserve_reasoning)
        .def_ro("supports_reasoning_effort", &ChatTemplateCaps::supports_reasoning_effort)
        .def_ro("supports_string_content", &ChatTemplateCaps::supports_string_content)
        .def_ro("supports_typed_content", &ChatTemplateCaps::supports_typed_content)
        .def_ro("supports_object_arguments", &ChatTemplateCaps::supports_object_arguments)
        .def_ro("supports_thinking", &ChatTemplateCaps::supports_thinking)
        .def_ro("supports_enable_thinking", &ChatTemplateCaps::supports_enable_thinking)
        .def_ro("reasoning_effort_levels", &ChatTemplateCaps::reasoning_effort_levels)
        .def_ro("reasoning_effort_rejected", &ChatTemplateCaps::reasoning_effort_rejected);

    nb::class_<ChatMessageSpan>(m, "ChatMessageSpan")
        .def(nb::init<>())
        .def_ro("role", &ChatMessageSpan::role)
        .def_ro("pos", &ChatMessageSpan::pos)
        .def_ro("len", &ChatMessageSpan::len);

    nb::class_<ChatSessionConfig>(m, "ChatSessionConfig")
        .def(
            "__init__",
            [](ChatSessionConfig* self,
               std::vector<ChatMessage> messages,
               std::vector<ChatTool> tools,
               std::string tool_choice,
               std::vector<std::string> allowed_tools,
               bool parallel_tool_calls,
               bool add_generation_prompt,
               bool enable_thinking,
               std::string reasoning_format,
               std::string custom_template,
               std::map<std::string, std::string> chat_template_kwargs,
               std::string grammar,
               std::string json_schema,
               bool use_jinja) {
                new (self) ChatSessionConfig{
                    std::move(messages),
                    std::move(tools),
                    std::move(tool_choice),
                    std::move(allowed_tools),
                    parallel_tool_calls,
                    add_generation_prompt,
                    enable_thinking,
                    std::move(reasoning_format),
                    std::move(custom_template),
                    std::move(chat_template_kwargs),
                    std::move(grammar),
                    std::move(json_schema),
                    use_jinja,
                };
            },
            nb::arg("messages") = std::vector<ChatMessage>{},
            nb::arg("tools") = std::vector<ChatTool>{},
            nb::arg("tool_choice") = "auto",
            nb::arg("allowed_tools") = std::vector<std::string>{},
            nb::arg("parallel_tool_calls") = false,
            nb::arg("add_generation_prompt") = true,
            nb::arg("enable_thinking") = true,
            nb::arg("reasoning_format") = "auto",
            nb::arg("custom_template") = "",
            nb::arg("chat_template_kwargs") = std::map<std::string, std::string>{},
            nb::arg("grammar") = "",
            nb::arg("json_schema") = "",
            nb::arg("use_jinja") = true
        )
        .def_rw("messages", &ChatSessionConfig::messages)
        .def_rw("tools", &ChatSessionConfig::tools)
        .def_rw("tool_choice", &ChatSessionConfig::tool_choice)
        .def_rw("allowed_tools", &ChatSessionConfig::allowed_tools)
        .def_rw("parallel_tool_calls", &ChatSessionConfig::parallel_tool_calls)
        .def_rw("add_generation_prompt", &ChatSessionConfig::add_generation_prompt)
        .def_rw("enable_thinking", &ChatSessionConfig::enable_thinking)
        .def_rw("reasoning_format", &ChatSessionConfig::reasoning_format)
        .def_rw("custom_template", &ChatSessionConfig::custom_template)
        .def_rw("chat_template_kwargs", &ChatSessionConfig::chat_template_kwargs)
        .def_rw("grammar", &ChatSessionConfig::grammar)
        .def_rw("json_schema", &ChatSessionConfig::json_schema)
        .def_rw("use_jinja", &ChatSessionConfig::use_jinja);

    nb::class_<ParsedChatMessage>(m, "ParsedChatMessage")
        .def(nb::init<>())
        .def_ro("role", &ParsedChatMessage::role)
        .def_ro("content", &ParsedChatMessage::content)
        .def_ro("reasoning_content", &ParsedChatMessage::reasoning_content)
        .def_ro("tool_calls", &ParsedChatMessage::tool_calls);

    nb::class_<ParsedChatDelta>(m, "ParsedChatDelta")
        .def(nb::init<>())
        .def_ro("reasoning_content_delta", &ParsedChatDelta::reasoning_content_delta)
        .def_ro("content_delta", &ParsedChatDelta::content_delta)
        .def_ro("tool_call_index", &ParsedChatDelta::tool_call_index)
        .def_ro("tool_call_delta", &ParsedChatDelta::tool_call_delta);

    nb::class_<TokenLogprob>(m, "TokenLogprob")
        .def(nb::init<>())
        .def_ro("token", &TokenLogprob::token)
        .def_prop_ro("piece_bytes", [](const TokenLogprob& x) {
            return nb::bytes(x.piece_bytes.data(), x.piece_bytes.size());
        })
        .def_ro("logprob", &TokenLogprob::logprob);

    nb::class_<KvSeqBounds>(m, "KvSeqBounds")
        .def(nb::init<>())
        .def_ro("seq_id", &KvSeqBounds::seq_id)
        .def_ro("pos_min", &KvSeqBounds::pos_min)
        .def_ro("pos_max", &KvSeqBounds::pos_max)
        .def_ro("empty", &KvSeqBounds::empty);

    nb::class_<PerfStats>(m, "PerfStats")
        .def(nb::init<>())
        .def_ro("t_start_ms", &PerfStats::t_start_ms)
        .def_ro("t_load_ms", &PerfStats::t_load_ms)
        .def_ro("t_p_eval_ms", &PerfStats::t_p_eval_ms)
        .def_ro("t_eval_ms", &PerfStats::t_eval_ms)
        .def_ro("n_p_eval", &PerfStats::n_p_eval)
        .def_ro("n_eval", &PerfStats::n_eval)
        .def_ro("n_reused", &PerfStats::n_reused);

    m.def("init_backend", &init_backend);
    m.def("set_log_level", &set_log_level, nb::arg("level"));
    m.def("get_backend_info", &get_backend_info);

    nb::class_<Model>(m, "Model")
        .def_static(
            "load",
            &Model::load,
            nb::arg("config"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("info", &Model::info)
        .def(
            "tokenize",
            &Model::tokenize,
            nb::arg("text"),
            nb::arg("add_special") = false,
            nb::arg("parse_special") = true
        )
        .def(
            "detokenize",
            &Model::detokenize,
            nb::arg("tokens"),
            nb::arg("remove_special") = false,
            nb::arg("unparse_special") = false
        )
        .def(
            "token_to_piece_bytes",
            [](const Model& self, int32_t token, int32_t lstrip, bool special) {
                const std::string bytes = self.token_to_piece(token, lstrip, special);
                return nb::bytes(bytes.data(), bytes.size());
            },
            nb::arg("token"),
            nb::arg("lstrip") = 0,
            nb::arg("special") = false
        )
        .def("is_eog", &Model::is_eog, nb::arg("token"))
        .def("is_control", &Model::is_control, nb::arg("token"))
        .def(
            "apply_chat_template",
            &Model::apply_chat_template,
            nb::arg("messages"),
            nb::arg("add_generation_prompt") = true,
            nb::arg("custom_template") = ""
        )
        .def(
            "chat_template_caps",
            &Model::chat_template_caps,
            nb::arg("custom_template") = "",
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("meta_value", &Model::meta_value, nb::arg("key"));

    nb::class_<Context>(m, "Context")
        .def(
            nb::init<std::shared_ptr<Model>, const ContextConfig&>(),
            nb::arg("model"),
            nb::arg("config") = ContextConfig{},
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "decode_tokens",
            &Context::decode_tokens,
            nb::arg("tokens"),
            nb::arg("start_pos"),
            nb::arg("seq_id") = 0,
            nb::arg("output_last_logits") = true,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "decode_batch",
            &Context::decode_batch,
            nb::arg("entries"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "encode_batch",
            &Context::encode_batch,
            nb::arg("entries"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "get_logits",
            &Context::get_logits,
            nb::arg("output_index") = -1,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "get_top_logprobs",
            &Context::get_top_logprobs,
            nb::arg("output_index") = -1,
            nb::arg("top_k") = 5,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_clear",
            &Context::kv_clear,
            nb::arg("clear_data") = false,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_seq_rm",
            &Context::kv_seq_rm,
            nb::arg("seq_id"),
            nb::arg("p0") = -1,
            nb::arg("p1") = -1,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_seq_cp",
            &Context::kv_seq_cp,
            nb::arg("src_seq_id"),
            nb::arg("dst_seq_id"),
            nb::arg("p0") = -1,
            nb::arg("p1") = -1,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_seq_keep",
            &Context::kv_seq_keep,
            nb::arg("seq_id"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_seq_add",
            &Context::kv_seq_add,
            nb::arg("seq_id"),
            nb::arg("p0"),
            nb::arg("p1"),
            nb::arg("delta"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_seq_div",
            &Context::kv_seq_div,
            nb::arg("seq_id"),
            nb::arg("p0"),
            nb::arg("p1"),
            nb::arg("divisor"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("kv_seq_pos_min", &Context::kv_seq_pos_min, nb::arg("seq_id"))
        .def("kv_seq_pos_max", &Context::kv_seq_pos_max, nb::arg("seq_id"))
        .def("kv_seq_bounds", &Context::kv_seq_bounds, nb::arg("seq_id"))
        .def("memory_can_shift", &Context::memory_can_shift)
        .def(
            "kv_update",
            &Context::kv_update,
            nb::arg("optimize") = false,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def_prop_ro("kv_unified", &Context::kv_unified)
        .def_prop_ro("swa_full", &Context::swa_full)
        .def(
            "state_seq_get_size",
            &Context::state_seq_get_size,
            nb::arg("seq_id"),
            nb::arg("flags") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_NONE)
        )
        .def(
            "state_seq_get_bytes",
            [](Context& self, int32_t seq_id, uint32_t flags) {
                std::vector<uint8_t> buf;
                {
                    nb::gil_scoped_release release;
                    buf = self.state_seq_get_bytes(seq_id, flags);
                }
                return nb::bytes(reinterpret_cast<const char*>(buf.data()), buf.size());
            },
            nb::arg("seq_id"),
            nb::arg("flags") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_NONE)
        )
        .def(
            "state_seq_set_bytes",
            [](Context& self, int32_t dest_seq_id, nb::bytes data, uint32_t flags) {
                const auto* ptr = reinterpret_cast<const uint8_t*>(data.data());
                const size_t size = data.size();
                nb::gil_scoped_release release;
                return self.state_seq_set_bytes(dest_seq_id, ptr, size, flags);
            },
            nb::arg("dest_seq_id"),
            nb::arg("data"),
            nb::arg("flags") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_NONE)
        )
        .def(
            "state_seq_save_blob",
            &Context::state_seq_save_blob,
            nb::arg("seq_id"),
            nb::arg("flags") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_NONE),
            nb::arg("storage") = std::string("ram"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "state_seq_load_blob",
            &Context::state_seq_load_blob,
            nb::arg("dest_seq_id"),
            nb::arg("blob"),
            nb::arg("flags") = static_cast<uint32_t>(LLAMA_STATE_SEQ_FLAGS_NONE),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "state_seq_save_file",
            &Context::state_seq_save_file,
            nb::arg("filepath"),
            nb::arg("seq_id"),
            nb::arg("tokens"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "state_seq_load_file",
            &Context::state_seq_load_file,
            nb::arg("filepath"),
            nb::arg("dest_seq_id"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("request_abort", &Context::request_abort)
        .def("clear_abort", &Context::clear_abort)
        .def("is_aborted", &Context::is_aborted)
        .def_prop_ro("n_ctx", &Context::n_ctx)
        .def_prop_ro("n_ctx_seq", &Context::n_ctx_seq)
        .def_prop_ro("n_batch", &Context::n_batch)
        .def_prop_ro("n_ubatch", &Context::n_ubatch)
        .def_prop_ro("n_seq_max", &Context::n_seq_max)
        .def_prop_ro("model", &Context::model)
        .def("perf", &Context::perf)
        .def("reset_perf", &Context::reset_perf);

    nb::class_<StateBlob>(m, "StateBlob")
        .def_prop_ro("storage", &StateBlob::storage)
        .def_prop_ro("is_on_device", &StateBlob::is_on_device)
        .def_prop_ro("size_bytes", &StateBlob::size_bytes)
        .def_prop_ro("vram_bytes", &StateBlob::vram_bytes)
        .def_prop_ro("ram_bytes", &StateBlob::ram_bytes)
        .def_prop_ro("flags", &StateBlob::flags)
        .def_prop_ro("empty", &StateBlob::empty)
        .def("to_ram", &StateBlob::to_ram, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "to_vram",
            &StateBlob::to_vram,
            nb::arg("ctx") = nullptr,
            nb::arg("staging_seq_id") = -1,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("release", &StateBlob::release, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<ChatSession>(m, "ChatSession")
        .def(
            nb::init<std::shared_ptr<Model>, const ChatSessionConfig&>(),
            nb::arg("model"),
            nb::arg("config") = ChatSessionConfig{},
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("prompt_text", &ChatSession::prompt_text)
        .def("generation_prompt", &ChatSession::generation_prompt)
        .def("format_name", &ChatSession::format_name)
        .def("supports_thinking", &ChatSession::supports_thinking)
        .def("thinking_start_tag", &ChatSession::thinking_start_tag)
        .def("thinking_end_tags", &ChatSession::thinking_end_tags)
        .def("additional_stops", &ChatSession::additional_stops)
        .def("grammar", &ChatSession::grammar)
        .def("grammar_lazy", &ChatSession::grammar_lazy)
        .def("is_preserved_token", &ChatSession::is_preserved_token, nb::arg("token"))
        .def("preserved_tokens", &ChatSession::preserved_tokens)
        .def(
            "split_message_spans",
            &ChatSession::split_message_spans,
            nb::arg("tokens"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "feed_token",
            &ChatSession::feed_token,
            nb::arg("piece"),
            nb::arg("token_id"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "feed_text",
            &ChatSession::feed_text,
            nb::arg("text"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "finish",
            &ChatSession::finish,
            nb::arg("tail") = "",
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("current_message", &ChatSession::current_message);

    nb::class_<Sampler>(m, "Sampler")
        .def(
            "__init__",
            [](Sampler* self,
               std::shared_ptr<Model> model,
               const SamplerConfig& config,
               std::optional<std::shared_ptr<ChatSession>> chat_session) {
                new (self) Sampler(
                    std::move(model),
                    config,
                    chat_session.value_or(std::shared_ptr<ChatSession>{})
                );
            },
            nb::arg("model"),
            nb::arg("config") = SamplerConfig{},
            nb::arg("chat_session") = std::nullopt
        )
        .def(
            "sample",
            &Sampler::sample,
            nb::arg("ctx"),
            nb::arg("output_index") = -1,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("accept", &Sampler::accept, nb::arg("token"))
        .def("reset", &Sampler::reset)
        .def("clone", &Sampler::clone);

    struct PyCancelToken {
        std::atomic<bool> flag{false};
        void trigger() noexcept { flag.store(true, std::memory_order_relaxed); }
        void reset() noexcept { flag.store(false, std::memory_order_relaxed); }
        bool is_cancelled() const noexcept { return flag.load(std::memory_order_relaxed); }
    };

    nb::class_<PyCancelToken>(m, "CancelToken")
        .def(nb::init<>())
        .def("trigger", &PyCancelToken::trigger)
        .def("reset", &PyCancelToken::reset)
        .def_prop_ro("is_cancelled", &PyCancelToken::is_cancelled);

    bind_cache(m);

    nb::class_<NativeEngine>(m, "NativeEngine")
        .def_static(
            "from_json",
            &NativeEngine::from_json,
            nb::arg("config_json"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "chat_json",
            [](NativeEngine& self,
               const std::string& request_json,
               nb::object on_delta,
               nb::object on_event,
               std::shared_ptr<PyCancelToken> cancel_token) {
                DeltaCallback dcb;
                if (!on_delta.is_none()) {
                    dcb = [on_delta](const std::string& s) {
                        nb::gil_scoped_acquire gil;
                        on_delta(s);
                    };
                }
                EventCallback ecb;
                if (!on_event.is_none()) {
                    ecb = [on_event](const std::string& s) {
                        nb::gil_scoped_acquire gil;
                        on_event(s);
                    };
                }
                const std::atomic<bool>* cflag = cancel_token ? &cancel_token->flag : nullptr;
                nb::gil_scoped_release release;
                return self.chat_json(request_json, dcb, ecb, cflag);
            },
            nb::arg("request_json"),
            nb::arg("on_delta") = nb::none(),
            nb::arg("on_event") = nb::none(),
            nb::arg("cancel_token") = nullptr
        )
        .def(
            "complete_json",
            [](NativeEngine& self,
               const std::string& request_json,
               nb::object on_delta,
               nb::object on_event,
               std::shared_ptr<PyCancelToken> cancel_token) {
                DeltaCallback dcb;
                if (!on_delta.is_none()) {
                    dcb = [on_delta](const std::string& s) {
                        nb::gil_scoped_acquire gil;
                        on_delta(s);
                    };
                }
                EventCallback ecb;
                if (!on_event.is_none()) {
                    ecb = [on_event](const std::string& s) {
                        nb::gil_scoped_acquire gil;
                        on_event(s);
                    };
                }
                const std::atomic<bool>* cflag = cancel_token ? &cancel_token->flag : nullptr;
                nb::gil_scoped_release release;
                return self.complete_json(request_json, dcb, ecb, cflag);
            },
            nb::arg("request_json"),
            nb::arg("on_delta") = nb::none(),
            nb::arg("on_event") = nb::none(),
            nb::arg("cancel_token") = nullptr
        )
        .def_prop_ro("model", &NativeEngine::model)
        .def_prop_ro("model_id", &NativeEngine::model_id)
        .def("model_info_json", &NativeEngine::model_info_json, nb::call_guard<nb::gil_scoped_release>())
        .def("profile_json", &NativeEngine::profile_json, nb::call_guard<nb::gil_scoped_release>())
        .def("kv_status_json", &NativeEngine::kv_status_json, nb::call_guard<nb::gil_scoped_release>())
        .def(
            "kv_clear",
            &NativeEngine::kv_clear,
            nb::arg("seq_id") = std::nullopt,
            nb::arg("task_hash") = "",
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "kv_prune_json",
            &NativeEngine::kv_prune_json,
            nb::arg("prune_json") = "{}",
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("metrics_json", &NativeEngine::metrics_json, nb::call_guard<nb::gil_scoped_release>())
        .def("metrics_reset", &NativeEngine::metrics_reset, nb::call_guard<nb::gil_scoped_release>())
        .def("tokenize_json", &NativeEngine::tokenize_json, nb::arg("req_json"), nb::call_guard<nb::gil_scoped_release>())
        .def("detokenize_json", &NativeEngine::detokenize_json, nb::arg("req_json"), nb::call_guard<nb::gil_scoped_release>());
}
