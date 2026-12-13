#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "covas/chat.hpp"
#include "covas/model.hpp"
#include "covas/types.hpp"

namespace covas {

COVAS_API std::string task_message_hash(const std::string& role, const std::string& content);

struct TemplatePatch {
    std::string find;
    std::string replace;
};

struct PromptSegment {
    std::string name;
    std::string role;
    std::string text;
    std::vector<int32_t> tokens;
    std::string content_hash;
    bool cacheable = true;
    bool pinned = false;
};

struct CompiledPrompt {
    std::string formatted_text;
    std::vector<int32_t> tokens;
    std::string task_hash;
    std::vector<PromptSegment> segments;
    std::shared_ptr<ChatSession> chat_session;
    std::string mode = "chat";
    std::string template_name = "model";
    std::string format_name;
    bool supports_thinking = false;
};

/// Native prompt compiler backed by llama.cpp ChatSession and tokenizer.
/// Handles message span splitting, JSON `<tools>` splitting, Gemma 4 tool/footer
/// splitting, and canonical SHA-256 content/task hashing.
class COVAS_API PromptPipeline {
public:
    explicit PromptPipeline(
        std::shared_ptr<Model> model,
        std::string default_chat_template = "",
        std::vector<TemplatePatch> template_patches = {},
        std::vector<std::string> split_tokens = {}
    );

    CompiledPrompt compile_chat(const ChatSessionConfig& config) const;
    CompiledPrompt compile_text(const std::string& prompt, bool add_special = true) const;

private:
    bool should_add_special(const std::string& text) const;
    std::vector<PromptSegment> segment_chat_session(
        const ChatSession& session,
        const ChatSessionConfig& config,
        const std::string& formatted_text,
        const std::vector<int32_t>& full_tokens,
        bool add_special
    ) const;
    bool split_tools_segment(
        const std::vector<int32_t>& seg0_tokens,
        const std::string& seg0_text,
        const std::string& seg0_role,
        const std::vector<ChatTool>& tools,
        bool add_special,
        std::vector<PromptSegment>& out
    ) const;
    bool split_gemma4_system_footer(
        const std::vector<int32_t>& seg0_tokens,
        const std::string& seg0_text,
        bool add_special,
        std::vector<PromptSegment>& out
    ) const;

    std::shared_ptr<Model> model_;
    std::string default_chat_template_;
    std::vector<TemplatePatch> template_patches_;
    std::vector<std::vector<int32_t>> split_token_seqs_;
    ModelInfo info_;
    std::string bos_text_;
};

} // namespace covas
