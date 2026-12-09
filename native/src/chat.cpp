#include "covas/chat.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chat.h"
#include "json.h"
#include "sampling.h"

namespace covas {
namespace {

std::shared_ptr<common_chat_templates> make_chat_templates(
    const llama_model* model,
    const std::string& custom_template
) {
    auto ptr = common_chat_templates_init(model, custom_template);
    if (!ptr) {
        throw std::runtime_error("Failed to initialize common_chat_templates");
    }
    return std::shared_ptr<common_chat_templates>(ptr.release(), common_chat_templates_free);
}

bool probe_enable_thinking_toggle(const common_chat_templates* tmpls) {
    try {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        common_chat_msg msg;
        msg.role = "user";
        msg.content = "test";
        inputs.messages = {msg};

        inputs.enable_thinking = true;
        const auto on_params = common_chat_templates_apply(tmpls, inputs);
        inputs.enable_thinking = false;
        const auto off_params = common_chat_templates_apply(tmpls, inputs);
        return on_params.prompt.str() != off_params.prompt.str();
    } catch (...) {
        return false;
    }
}

ChatTemplateCaps extract_caps(const common_chat_templates* tmpls) {
    ChatTemplateCaps out;
    if (!tmpls) {
        return out;
    }

    try {
        const common_json jcaps = common_chat_templates_get_caps(tmpls);
        out.supports_tools = jcaps.value("supports_tools", false);
        out.supports_tool_calls = jcaps.value("supports_tool_calls", false);
        out.supports_system_role = jcaps.value("supports_system_role", false);
        out.supports_parallel_tool_calls = jcaps.value("supports_parallel_tool_calls", false);
        out.supports_preserve_reasoning = jcaps.value("supports_preserve_reasoning", false);
        out.supports_reasoning_effort = jcaps.value("supports_reasoning_effort", false);
        out.supports_string_content = jcaps.value("supports_string_content", true);
        out.supports_typed_content = jcaps.value("supports_typed_content", false);
        out.supports_object_arguments = jcaps.value("supports_object_arguments", false);
        if (jcaps.contains("reasoning_effort_levels")) {
            out.reasoning_effort_levels =
                jcaps.at("reasoning_effort_levels").get<std::vector<std::string>>();
        }
        if (jcaps.contains("reasoning_effort_rejected")) {
            out.reasoning_effort_rejected =
                jcaps.at("reasoning_effort_rejected").get<std::vector<std::string>>();
        }
    } catch (...) {
        // Keep conservative defaults if capability probing fails on an exotic template.
    }

    try {
        out.supports_thinking = common_chat_templates_support_enable_thinking(tmpls);
    } catch (...) {
        out.supports_thinking = false;
    }

    if (out.supports_thinking) {
        out.supports_enable_thinking = probe_enable_thinking_toggle(tmpls);
    }

    return out;
}

common_chat_tool_choice parse_tool_choice(
    const std::string& mode,
    const std::vector<std::string>& allowed,
    const std::vector<ChatTool>& tools
) {
    common_chat_tool_choice out;
    if (mode.empty() || mode == "auto") {
        out.mode = COMMON_CHAT_TOOL_CHOICE_AUTO;
    } else if (mode == "required") {
        out.mode = COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    } else if (mode == "none") {
        out.mode = COMMON_CHAT_TOOL_CHOICE_NONE;
    } else {
        throw std::invalid_argument("Invalid tool_choice mode: " + mode);
    }

    out.allowed = allowed;
    for (const auto& name : out.allowed) {
        const auto matches = std::count_if(tools.begin(), tools.end(), [&](const ChatTool& t) {
            return t.name == name;
        });
        if (name.empty() || matches != 1) {
            throw std::invalid_argument(
                "allowed tool name must match exactly one supplied tool: " + name
            );
        }
    }
    return out;
}

std::string random_tool_call_id(std::mt19937_64& rng) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::uniform_int_distribution<uint64_t> dist;
    std::string out = "call_";
    out.reserve(5 + 24);
    for (int word = 0; word < 2; ++word) {
        uint64_t val = dist(rng);
        const int nibbles = (word == 0) ? 16 : 8;
        for (int i = 0; i < nibbles; ++i) {
            out.push_back(kHex[(val >> (i * 4)) & 0xFU]);
        }
    }
    return out;
}

ParsedChatDelta to_parsed_delta(const common_chat_msg_diff& d) {
    ParsedChatDelta out;
    out.reasoning_content_delta = d.reasoning_content_delta;
    out.content_delta = d.content_delta;
    if (d.tool_call_index != std::string::npos) {
        out.tool_call_index = static_cast<int32_t>(d.tool_call_index);
        out.tool_call_delta.id = d.tool_call_delta.id;
        out.tool_call_delta.name = d.tool_call_delta.name;
        out.tool_call_delta.arguments = d.tool_call_delta.arguments;
    }
    return out;
}

ParsedChatMessage to_parsed_message(const common_chat_msg& msg) {
    ParsedChatMessage out;
    out.role = msg.role.empty() ? "assistant" : msg.role;
    out.content = msg.content;
    out.reasoning_content = msg.reasoning_content;
    out.tool_calls.reserve(msg.tool_calls.size());
    for (const auto& tc : msg.tool_calls) {
        out.tool_calls.push_back(ChatToolCall{tc.id, tc.name, tc.arguments});
    }
    return out;
}

} // namespace

std::shared_ptr<void> Model::default_chat_templates() const {
    std::lock_guard<std::mutex> lock(chat_templates_mu_);
    if (!default_chat_templates_) {
        default_chat_templates_ = make_chat_templates(model_, "");
    }
    return default_chat_templates_;
}

ChatTemplateCaps Model::chat_template_caps(const std::string& custom_template) const {
    if (custom_template.empty()) {
        auto tmpls_void = default_chat_templates();
        std::lock_guard<std::mutex> lock(chat_templates_mu_);
        if (!has_default_caps_) {
            const auto* tmpls = static_cast<const common_chat_templates*>(tmpls_void.get());
            default_caps_ = extract_caps(tmpls);
            has_default_caps_ = true;
        }
        return default_caps_;
    }

    auto custom_tmpls = make_chat_templates(model_, custom_template);
    return extract_caps(custom_tmpls.get());
}

struct ChatSession::Impl {
    std::shared_ptr<Model> model;
    std::shared_ptr<void> templates_handle;
    common_chat_session session;
    std::string prompt_text;
    std::set<llama_token> preserved_tokens;
    bool grammar_lazy = false;
    common_chat_msg prev_msg;
    std::vector<std::string> generated_tool_call_ids;
    std::set<size_t> sent_tool_call_names;
    bool finished = false;
    std::mt19937_64 id_rng;

    Impl(std::shared_ptr<Model> m, std::shared_ptr<void> tmpls, common_chat_session sess)
        : model(std::move(m)),
          templates_handle(std::move(tmpls)),
          session(std::move(sess)),
          prompt_text(session.prompt().str()),
          id_rng(std::random_device{}()) {
        prev_msg.role = "assistant";
        common_params_sampling tmp_sampling;
        session.apply_sampling(tmp_sampling);
        grammar_lazy = tmp_sampling.grammar_lazy;
        preserved_tokens = std::move(tmp_sampling.preserved_tokens);
    }

    std::vector<ParsedChatDelta> compute_filtered_diffs(
        const common_chat_msg& next_raw,
        bool is_partial
    ) {
        std::vector<ParsedChatDelta> out;
        if (next_raw.empty()) {
            return out;
        }

        common_chat_msg next_msg = next_raw;
        next_msg.set_tool_call_ids(generated_tool_call_ids, [this]() {
            return random_tool_call_id(id_rng);
        });

        common_chat_msg prev_copy = prev_msg;
        prev_msg = next_msg;

        auto all_diffs = common_chat_msg_diff::compute_diffs(prev_copy, prev_msg);
        for (auto& d : all_diffs) {
            for (size_t i = 0; i < prev_msg.tool_calls.size(); ++i) {
                if (sent_tool_call_names.count(i) || prev_msg.tool_calls[i].name.empty()) {
                    continue;
                }
                if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                    common_chat_msg_diff header;
                    header.tool_call_index = i;
                    header.tool_call_delta.id = prev_msg.tool_calls[i].id;
                    header.tool_call_delta.name = prev_msg.tool_calls[i].name;
                    out.push_back(to_parsed_delta(header));
                    sent_tool_call_names.insert(i);
                }
            }

            if (d.tool_call_index == std::string::npos) {
                out.push_back(to_parsed_delta(d));
            } else {
                const size_t i = d.tool_call_index;
                if (sent_tool_call_names.count(i)) {
                    if (!d.tool_call_delta.arguments.empty()) {
                        d.tool_call_delta.id.clear();
                        d.tool_call_delta.name.clear();
                        out.push_back(to_parsed_delta(d));
                    }
                } else if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                    d.tool_call_delta.id = prev_msg.tool_calls[i].id;
                    d.tool_call_delta.name = prev_msg.tool_calls[i].name;
                    out.push_back(to_parsed_delta(d));
                    sent_tool_call_names.insert(i);
                }
            }
        }

        if (!is_partial) {
            for (size_t i = 0; i < prev_msg.tool_calls.size(); ++i) {
                if (!sent_tool_call_names.count(i) && !prev_msg.tool_calls[i].name.empty()) {
                    common_chat_msg_diff header;
                    header.tool_call_index = i;
                    header.tool_call_delta.id = prev_msg.tool_calls[i].id;
                    header.tool_call_delta.name = prev_msg.tool_calls[i].name;
                    out.push_back(to_parsed_delta(header));
                    sent_tool_call_names.insert(i);
                }
            }
        }

        return out;
    }
};

ChatSession::ChatSession(std::shared_ptr<Model> model, const ChatSessionConfig& config) {
    if (!model) {
        throw std::invalid_argument("ChatSession requires a non-null Model");
    }

    std::shared_ptr<void> tmpls_handle = config.custom_template.empty()
        ? model->default_chat_templates()
        : make_chat_templates(model->raw(), config.custom_template);
    const auto* tmpls = static_cast<const common_chat_templates*>(tmpls_handle.get());

    common_chat_templates_inputs inputs;
    inputs.use_jinja = config.use_jinja;
    inputs.add_generation_prompt = config.add_generation_prompt;
    inputs.parallel_tool_calls = config.parallel_tool_calls;
    inputs.enable_thinking = config.enable_thinking;
    inputs.grammar = config.grammar;
    inputs.json_schema = config.json_schema;
    inputs.chat_template_kwargs = config.chat_template_kwargs;

    const std::string fmt_name = config.reasoning_format.empty() ? "auto" : config.reasoning_format;
    try {
        inputs.reasoning_format = common_reasoning_format_from_name(fmt_name);
    } catch (const std::exception& e) {
        throw std::invalid_argument(e.what());
    }

    inputs.messages.reserve(config.messages.size());
    for (const auto& msg : config.messages) {
        common_chat_msg cmsg;
        cmsg.role = msg.role;
        cmsg.content = msg.content;
        cmsg.reasoning_content = msg.reasoning_content;
        cmsg.tool_call_id = msg.tool_call_id;
        cmsg.tool_name = msg.tool_name;
        cmsg.tool_calls.reserve(msg.tool_calls.size());
        for (const auto& tc : msg.tool_calls) {
            cmsg.tool_calls.push_back(common_chat_tool_call{tc.name, tc.arguments, tc.id});
        }
        inputs.messages.push_back(std::move(cmsg));
    }

    inputs.tools.reserve(config.tools.size());
    for (const auto& t : config.tools) {
        common_chat_tool ct;
        ct.name = t.name;
        ct.description = t.description;
        ct.parameters = t.parameters_json.empty() ? "{}" : t.parameters_json;
        inputs.tools.push_back(std::move(ct));
    }

    inputs.tool_choice = parse_tool_choice(config.tool_choice, config.allowed_tools, config.tools);

    common_chat_session sess(tmpls, model->vocab(), inputs);
    impl_ = std::make_unique<Impl>(std::move(model), std::move(tmpls_handle), std::move(sess));
}

ChatSession::~ChatSession() = default;

const std::string& ChatSession::prompt_text() const noexcept {
    return impl_->prompt_text;
}

const std::string& ChatSession::generation_prompt() const noexcept {
    return impl_->session.generation_prompt();
}

std::string ChatSession::format_name() const {
    return common_chat_format_name(impl_->session.format());
}

bool ChatSession::supports_thinking() const noexcept {
    return !impl_->session.thinking_end_tags().empty();
}

const std::string& ChatSession::thinking_start_tag() const noexcept {
    return impl_->session.thinking_start_tag();
}

const std::vector<std::string>& ChatSession::thinking_end_tags() const noexcept {
    return impl_->session.thinking_end_tags();
}

const std::vector<std::string>& ChatSession::additional_stops() const noexcept {
    return impl_->session.additional_stops();
}

const std::string& ChatSession::grammar() const noexcept {
    return impl_->session.grammar();
}

bool ChatSession::grammar_lazy() const noexcept {
    return impl_->grammar_lazy;
}

bool ChatSession::is_preserved_token(int32_t token) const noexcept {
    return impl_->preserved_tokens.count(static_cast<llama_token>(token)) > 0;
}

std::vector<int32_t> ChatSession::preserved_tokens() const {
    return std::vector<int32_t>(impl_->preserved_tokens.begin(), impl_->preserved_tokens.end());
}

std::vector<ChatMessageSpan> ChatSession::split_message_spans(
    const std::vector<int32_t>& tokens
) const {
    const auto& raw_delims = impl_->session.message_delimiters().delimiters;
    common_chat_msg_delimiters filtered;
    for (const auto& d : raw_delims) {
        if (!d.tokens.empty()) {
            filtered.delimiters.push_back(d);
        }
    }
    if (filtered.delimiters.empty() || tokens.empty()) {
        return {};
    }

    const common_chat_msg_spans spans = filtered.split(tokens);
    std::vector<ChatMessageSpan> out;
    out.reserve(spans.spans.size());
    for (const auto& s : spans.spans) {
        const char* role_str = common_chat_role_to_string(s.role);
        out.push_back(ChatMessageSpan{
            role_str ? role_str : "unknown",
            s.pos,
            s.len,
        });
    }
    return out;
}

std::vector<ParsedChatDelta> ChatSession::feed_token(const std::string& piece, int32_t token_id) {
    if (impl_->finished) {
        throw std::runtime_error("ChatSession::feed_token called after finish()");
    }
    common_chat_input chunk;
    if (piece.empty()) {
        return {};
    }
    chunk.append(piece, static_cast<llama_token>(token_id));
    const auto& msg = impl_->session.feed(chunk);
    return impl_->compute_filtered_diffs(msg, /*is_partial=*/true);
}

std::vector<ParsedChatDelta> ChatSession::feed_text(const std::string& text) {
    if (impl_->finished) {
        throw std::runtime_error("ChatSession::feed_text called after finish()");
    }
    if (text.empty()) {
        return {};
    }
    common_chat_input chunk(text);
    const auto& msg = impl_->session.feed(chunk);
    return impl_->compute_filtered_diffs(msg, /*is_partial=*/true);
}

std::vector<ParsedChatDelta> ChatSession::finish(const std::string& tail) {
    if (impl_->finished) {
        return {};
    }
    impl_->finished = true;
    common_chat_input chunk;
    if (!tail.empty()) {
        chunk = common_chat_input(tail);
    }
    const auto& msg = impl_->session.finish(chunk);
    return impl_->compute_filtered_diffs(msg, /*is_partial=*/false);
}

ParsedChatMessage ChatSession::current_message() const {
    if (!impl_->prev_msg.empty()) {
        return to_parsed_message(impl_->prev_msg);
    }
    return to_parsed_message(impl_->session.msg());
}

void ChatSession::apply_to_sampling_params(void* common_params_sampling_ptr) const {
    auto* sparams = static_cast<common_params_sampling*>(common_params_sampling_ptr);
    impl_->session.apply_sampling(*sparams);
}

} // namespace covas
