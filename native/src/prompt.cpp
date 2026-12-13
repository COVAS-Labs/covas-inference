#include "covas/prompt.hpp"

#include <algorithm>
#include <cctype>
#include <utility>

#include "covas/sha256.hpp"
#include "nlohmann/json.hpp"

namespace covas {
namespace {

using json = nlohmann::json;

std::string trim_ascii(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return std::string(s.substr(a, b - a));
}

bool find_matching_json_object_end(std::string_view text, size_t start, size_t& end_out) {
    if (start >= text.size() || text[start] != '{') {
        return false;
    }
    int depth = 0;
    bool in_str = false;
    bool escape = false;
    for (size_t i = start; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_str) {
            if (escape) {
                escape = false;
            } else if (ch == '\\') {
                escape = true;
            } else if (ch == '"') {
                in_str = false;
            }
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) {
                end_out = i + 1;
                return true;
            }
        }
    }
    return false;
}

bool find_tool_json_spans(
    const std::string& seg0_text,
    const std::vector<std::string>& tool_names,
    std::vector<std::pair<size_t, size_t>>& out_spans
) {
    if (tool_names.empty() || seg0_text.empty()) {
        return false;
    }

    struct Cand {
        size_t start;
        size_t end;
        std::string name;
    };
    std::vector<Cand> cands;
    size_t pos = 0;
    while (pos < seg0_text.size()) {
        const size_t brace = seg0_text.find('{', pos);
        if (brace == std::string::npos) {
            break;
        }
        size_t end_pos = 0;
        if (!find_matching_json_object_end(seg0_text, brace, end_pos)) {
            pos = brace + 1;
            continue;
        }
        try {
            const auto obj = json::parse(seg0_text.substr(brace, end_pos - brace));
            pos = end_pos;
            if (!obj.is_object()) {
                continue;
            }
            std::string matched;
            if (obj.contains("type") && obj["type"] == "function" &&
                obj.contains("function") && obj["function"].is_object() &&
                obj["function"].contains("name") && obj["function"]["name"].is_string()) {
                matched = obj["function"]["name"].get<std::string>();
            } else if (obj.contains("name") && obj["name"].is_string() &&
                       (obj.contains("parameters") || obj.contains("description"))) {
                matched = obj["name"].get<std::string>();
            }
            if (!matched.empty()) {
                cands.push_back({brace, end_pos, std::move(matched)});
            }
        } catch (...) {
            pos = brace + 1;
        }
    }

    const size_t count = tool_names.size();
    if (cands.size() < count) {
        return false;
    }

    bool found = false;
    for (size_t start_idx = 0; start_idx + count <= cands.size(); ++start_idx) {
        bool names_ok = true;
        for (size_t k = 0; k < count; ++k) {
            if (cands[start_idx + k].name != tool_names[k]) {
                names_ok = false;
                break;
            }
        }
        if (!names_ok) {
            continue;
        }
        bool gaps_ok = true;
        for (size_t k = 0; k + 1 < count; ++k) {
            const size_t g0 = cands[start_idx + k].end;
            const size_t g1 = cands[start_idx + k + 1].start;
            if (g1 < g0 || g1 - g0 > 16) {
                gaps_ok = false;
                break;
            }
            const std::string gap = trim_ascii(std::string_view(seg0_text).substr(g0, g1 - g0));
            if (!gap.empty() && gap != ",") {
                gaps_ok = false;
                break;
            }
        }
        if (gaps_ok) {
            out_spans.clear();
            out_spans.reserve(count);
            for (size_t k = 0; k < count; ++k) {
                out_spans.emplace_back(cands[start_idx + k].start, cands[start_idx + k].end);
            }
            found = true;
        }
    }
    return found;
}

bool find_gemma4_tool_spans(
    const std::string& seg0_text,
    const std::vector<std::string>& tool_names,
    std::vector<std::pair<size_t, size_t>>& out_spans
) {
    static constexpr std::string_view kOpenTag = "<|tool>";
    static constexpr std::string_view kDeclPrefix = "<|tool>declaration:";
    static constexpr std::string_view kCloseTag = "<tool|>";

    if (tool_names.empty() || seg0_text.find(kDeclPrefix) == std::string::npos) {
        return false;
    }

    struct Cand {
        size_t start;
        size_t end;
        std::string name;
    };
    std::vector<Cand> cands;
    size_t pos = 0;
    while (pos < seg0_text.size()) {
        const size_t start = seg0_text.find(kDeclPrefix, pos);
        if (start == std::string::npos) {
            break;
        }
        const size_t end_tag = seg0_text.find(kCloseTag, start + kDeclPrefix.size());
        if (end_tag == std::string::npos) {
            break;
        }
        const size_t end = end_tag + kCloseTag.size();
        const size_t name_start = start + kDeclPrefix.size();
        size_t brace = seg0_text.find('{', name_start);
        if (brace == std::string::npos || brace > end_tag) {
            brace = end_tag;
        }
        const std::string matched = trim_ascii(
            std::string_view(seg0_text).substr(name_start, brace - name_start)
        );
        const std::string_view inner =
            std::string_view(seg0_text).substr(name_start, end_tag - name_start);
        if (!matched.empty() && inner.find(kOpenTag) == std::string_view::npos) {
            cands.push_back({start, end, matched});
        }
        pos = end;
    }

    const size_t count = tool_names.size();
    if (cands.size() < count) {
        return false;
    }

    bool found = false;
    for (size_t start_idx = 0; start_idx + count <= cands.size(); ++start_idx) {
        bool names_ok = true;
        for (size_t k = 0; k < count; ++k) {
            if (cands[start_idx + k].name != tool_names[k]) {
                names_ok = false;
                break;
            }
        }
        if (!names_ok) {
            continue;
        }
        bool gaps_ok = true;
        for (size_t k = 0; k + 1 < count; ++k) {
            const size_t g0 = cands[start_idx + k].end;
            const size_t g1 = cands[start_idx + k + 1].start;
            if (g1 < g0 || g1 - g0 > 16) {
                gaps_ok = false;
                break;
            }
            const std::string gap = trim_ascii(std::string_view(seg0_text).substr(g0, g1 - g0));
            if (!gap.empty()) {
                gaps_ok = false;
                break;
            }
        }
        if (gaps_ok) {
            out_spans.clear();
            out_spans.reserve(count);
            for (size_t k = 0; k < count; ++k) {
                out_spans.emplace_back(cands[start_idx + k].start, cands[start_idx + k].end);
            }
            found = true;
        }
    }
    return found;
}

} // namespace

PromptPipeline::PromptPipeline(
    std::shared_ptr<Model> model,
    std::string default_chat_template,
    std::vector<TemplatePatch> template_patches,
    std::vector<std::string> split_tokens
)
    : model_(std::move(model)),
      default_chat_template_(std::move(default_chat_template)),
      template_patches_(std::move(template_patches)),
      info_(model_->info()) {
    if (info_.bos_token >= 0) {
        bos_text_ = model_->token_to_piece(info_.bos_token, 0, true);
    }
    for (const auto& tok_str : split_tokens) {
        if (tok_str.empty()) continue;
        auto seq = model_->tokenize(tok_str, false, true);
        if (!seq.empty()) {
            split_token_seqs_.push_back(std::move(seq));
        }
    }
}

bool PromptPipeline::should_add_special(const std::string& text) const {
    return !(!bos_text_.empty() && text.rfind(bos_text_, 0) == 0);
}

bool PromptPipeline::split_tools_segment(
    const std::vector<int32_t>& seg0_tokens,
    const std::string& seg0_text,
    const std::string& seg0_role,
    const std::vector<ChatTool>& tools,
    bool add_special,
    std::vector<PromptSegment>& out
) const {
    if (tools.empty() || seg0_tokens.empty()) {
        return false;
    }

    std::vector<std::string> tool_names;
    tool_names.reserve(tools.size());
    for (const auto& t : tools) {
        tool_names.push_back(t.name);
    }

    std::vector<std::pair<size_t, size_t>> spans;
    if (!find_tool_json_spans(seg0_text, tool_names, spans)) {
        if (!find_gemma4_tool_spans(seg0_text, tool_names, spans)) {
            return false;
        }
    }

    const std::string preamble_text = seg0_text.substr(0, spans[0].first);
    if (preamble_text.empty()) {
        return false;
    }

    auto try_tokenize_split = [&](bool attach_sep_space_to_next,
                                  std::vector<std::string>& tool_texts_out,
                                  std::vector<int32_t>& preamble_tokens_out,
                                  std::vector<std::vector<int32_t>>& tool_token_lists_out,
                                  std::vector<int32_t>& footer_tokens_out) -> bool {
        tool_texts_out.clear();
        tool_texts_out.reserve(spans.size());
        size_t cur_start = spans[0].first;
        for (size_t k = 0; k + 1 < spans.size(); ++k) {
            size_t split_at = spans[k + 1].first;
            if (attach_sep_space_to_next) {
                while (split_at > spans[k].second &&
                       seg0_text[split_at - 1] == ' ') {
                    --split_at;
                }
            }
            tool_texts_out.push_back(seg0_text.substr(cur_start, split_at - cur_start));
            cur_start = split_at;
        }
        const size_t last_e = spans.back().second;
        size_t last_end = last_e;
        if (seg0_text.compare(last_e, 2, "\r\n") == 0) {
            last_end = last_e + 2;
        } else if (seg0_text.compare(last_e, 1, "\n") == 0) {
            last_end = last_e + 1;
        }
        tool_texts_out.push_back(seg0_text.substr(cur_start, last_end - cur_start));
        const std::string footer = seg0_text.substr(last_end);

        const bool preamble_add_special = add_special && should_add_special(preamble_text);
        preamble_tokens_out = model_->tokenize(preamble_text, preamble_add_special, true);
        if (preamble_tokens_out.empty()) {
            return false;
        }

        tool_token_lists_out.clear();
        tool_token_lists_out.reserve(tool_texts_out.size());
        for (const auto& tt : tool_texts_out) {
            auto toks = model_->tokenize(tt, false, true);
            if (toks.empty()) {
                return false;
            }
            tool_token_lists_out.push_back(std::move(toks));
        }

        footer_tokens_out.clear();
        if (!footer.empty()) {
            footer_tokens_out = model_->tokenize(footer, false, true);
        }

        std::vector<int32_t> reconstructed;
        reconstructed.reserve(seg0_tokens.size());
        reconstructed.insert(reconstructed.end(), preamble_tokens_out.begin(), preamble_tokens_out.end());
        for (const auto& tl : tool_token_lists_out) {
            reconstructed.insert(reconstructed.end(), tl.begin(), tl.end());
        }
        reconstructed.insert(reconstructed.end(), footer_tokens_out.begin(), footer_tokens_out.end());
        return reconstructed == seg0_tokens;
    };

    const size_t last_e = spans.back().second;
    size_t last_end = last_e;
    if (seg0_text.compare(last_e, 2, "\r\n") == 0) {
        last_end = last_e + 2;
    } else if (seg0_text.compare(last_e, 1, "\n") == 0) {
        last_end = last_e + 1;
    }
    const std::string footer_text = seg0_text.substr(last_end);

    std::vector<std::string> tool_texts;
    std::vector<int32_t> preamble_tokens;
    std::vector<std::vector<int32_t>> tool_token_lists;
    std::vector<int32_t> footer_tokens;
    if (!try_tokenize_split(false, tool_texts, preamble_tokens, tool_token_lists, footer_tokens) &&
        !try_tokenize_split(true, tool_texts, preamble_tokens, tool_token_lists, footer_tokens)) {
        return false;
    }

    out.clear();
    out.push_back(PromptSegment{
        "message_0_system",
        "system",
        preamble_text,
        std::move(preamble_tokens),
        hash_message("system", preamble_text),
        true,
        false,
    });
    for (size_t i = 0; i < tools.size(); ++i) {
        out.push_back(PromptSegment{
            "tool_" + std::to_string(i) + "_" + tools[i].name,
            "tool_def",
            tool_texts[i],
            std::move(tool_token_lists[i]),
            hash_message("tool_def", tool_texts[i]),
            true,
            false,
        });
    }
    if (!footer_tokens.empty()) {
        out.push_back(PromptSegment{
            "tools_footer",
            "system",
            footer_text,
            std::move(footer_tokens),
            hash_message("system", footer_text),
            true,
            false,
        });
    }
    return true;
}

bool PromptPipeline::split_gemma4_system_footer(
    const std::vector<int32_t>& seg0_tokens,
    const std::string& seg0_text,
    bool add_special,
    std::vector<PromptSegment>& out
) const {
    static constexpr std::string_view kFooter = "<turn|>\n";
    if (seg0_text.size() <= kFooter.size() ||
        seg0_text.compare(seg0_text.size() - kFooter.size(), kFooter.size(), kFooter) != 0 ||
        seg0_text.find("<|turn>system") == std::string::npos) {
        return false;
    }

    const std::string preamble_text = seg0_text.substr(0, seg0_text.size() - kFooter.size());
    if (preamble_text.empty()) {
        return false;
    }
    const bool preamble_add_special = add_special && should_add_special(preamble_text);
    auto preamble_tokens = model_->tokenize(preamble_text, preamble_add_special, true);
    auto footer_tokens = model_->tokenize(std::string(kFooter), false, true);
    if (preamble_tokens.empty() || footer_tokens.empty()) {
        return false;
    }
    if (preamble_tokens.size() + footer_tokens.size() != seg0_tokens.size()) {
        return false;
    }
    if (!std::equal(preamble_tokens.begin(), preamble_tokens.end(), seg0_tokens.begin()) ||
        !std::equal(footer_tokens.begin(), footer_tokens.end(), seg0_tokens.begin() + preamble_tokens.size())) {
        return false;
    }

    out.clear();
    out.push_back(PromptSegment{
        "message_0_system",
        "system",
        preamble_text,
        std::move(preamble_tokens),
        hash_message("system", preamble_text),
        true,
        false,
    });
    out.push_back(PromptSegment{
        "system_footer",
        "system",
        std::string(kFooter),
        std::move(footer_tokens),
        hash_message("system", kFooter),
        true,
        false,
    });
    return true;
}

std::vector<PromptSegment> PromptPipeline::segment_chat_session(
    const ChatSession& session,
    const ChatSessionConfig& config,
    const std::string& formatted_text,
    const std::vector<int32_t>& full_tokens,
    bool add_special
) const {
    if (config.messages.empty()) {
        return {PromptSegment{
            "prompt",
            config.add_generation_prompt ? "assistant" : "system",
            formatted_text,
            full_tokens,
            config.add_generation_prompt ? "" : hash_message("system", formatted_text),
            !config.add_generation_prompt,
            false,
        }};
    }

    const std::string gen_prompt = config.add_generation_prompt ? session.generation_prompt() : "";
    std::string body_text = formatted_text;
    std::vector<int32_t> body_tokens = full_tokens;
    std::vector<int32_t> gen_tokens;

    if (!gen_prompt.empty() &&
        formatted_text.size() >= gen_prompt.size() &&
        formatted_text.compare(formatted_text.size() - gen_prompt.size(), gen_prompt.size(), gen_prompt) == 0) {
        const std::string cand_body = formatted_text.substr(0, formatted_text.size() - gen_prompt.size());
        auto cand_toks = model_->tokenize(cand_body, add_special, true);
        if (cand_toks.size() <= full_tokens.size() &&
            std::equal(cand_toks.begin(), cand_toks.end(), full_tokens.begin())) {
            gen_tokens.assign(full_tokens.begin() + cand_toks.size(), full_tokens.end());
            body_text = cand_body;
            body_tokens = std::move(cand_toks);
        }
    }

    const auto spans = body_tokens.empty() ? std::vector<ChatMessageSpan>{} : session.split_message_spans(body_tokens);
    struct Range {
        std::string role;
        size_t start;
        size_t end;
    };
    std::vector<Range> ranges;

    if (!spans.empty()) {
        size_t start_idx = 0;
        if (spans[0].pos > 0) {
            if (config.tools.empty() &&
                spans.size() == config.messages.size() &&
                config.messages[0].role != "system") {
                ranges.push_back({spans[0].role, 0, spans[0].pos + spans[0].len});
                start_idx = 1;
            } else {
                const std::string lead_role =
                    config.messages[0].role == "system" ? "system" : "system";
                ranges.push_back({lead_role, 0, spans[0].pos});
            }
        }
        for (size_t i = start_idx; i < spans.size(); ++i) {
            ranges.push_back({spans[i].role, spans[i].pos, spans[i].pos + spans[i].len});
        }

        // Verify contiguous non-overlapping coverage of body_tokens.
        size_t cursor = 0;
        bool valid = !ranges.empty();
        for (const auto& r : ranges) {
            if (r.start != cursor || r.end <= r.start || r.end > body_tokens.size()) {
                valid = false;
                break;
            }
            cursor = r.end;
        }
        if (valid && cursor < body_tokens.size()) {
            ranges.back().end = body_tokens.size();
        }
        if (!valid) {
            ranges.clear();
        }
    }

    if ((ranges.empty() || ranges.size() == 1) && !body_tokens.empty() && !split_token_seqs_.empty()) {
        // Generic delimiter-based splitting using catalog-configured turn/control tokens.
        ranges.clear();
        std::vector<size_t> cuts;
        size_t pos = 0;
        while (pos < body_tokens.size()) {
            size_t matched_len = 0;
            for (const auto& seq : split_token_seqs_) {
                if (seq.size() > matched_len &&
                    pos + seq.size() <= body_tokens.size() &&
                    std::equal(seq.begin(), seq.end(), body_tokens.begin() + pos)) {
                    matched_len = seq.size();
                }
            }
            if (matched_len > 0) {
                // Keep a leading BOS token attached to the first segment rather than
                // emitting a 1-token BOS-only segment before the first turn marker.
                const bool after_leading_bos =
                    (pos == 1 && info_.bos_token >= 0 && body_tokens[0] == info_.bos_token);
                if (pos > 0 && !after_leading_bos) {
                    cuts.push_back(pos);
                }
                pos += matched_len;
            } else {
                ++pos;
            }
        }
        size_t seg_start = 0;
        for (size_t cut : cuts) {
            if (cut > seg_start) {
                const std::string role = (seg_start == 0) ? config.messages[0].role : "turn";
                ranges.push_back({role, seg_start, cut});
                seg_start = cut;
            }
        }
        if (seg_start < body_tokens.size()) {
            const std::string role = (seg_start == 0) ? config.messages[0].role : "turn";
            ranges.push_back({role, seg_start, body_tokens.size()});
        }
    }

    if (ranges.empty() && !body_tokens.empty()) {
        ranges.push_back({config.messages[0].role, 0, body_tokens.size()});
    }

    std::vector<PromptSegment> segments;
    bool tools_split_done = false;
    for (size_t idx = 0; idx < ranges.size(); ++idx) {
        const auto& r = ranges[idx];
        std::vector<int32_t> seg_toks(body_tokens.begin() + r.start, body_tokens.begin() + r.end);
        const std::string seg_text = model_->detokenize(seg_toks, false, true);

        if (!tools_split_done && !config.tools.empty() && idx <= 1) {
            std::vector<PromptSegment> split_segs;
            if (split_tools_segment(seg_toks, seg_text, r.role, config.tools, idx == 0 && add_special, split_segs)) {
                tools_split_done = true;
                for (size_t si = 0; si < split_segs.size(); ++si) {
                    if (idx > 0 && si == 0) {
                        split_segs[si].name = "tools_header";
                    }
                    segments.push_back(std::move(split_segs[si]));
                }
                continue;
            }
        }
        if (idx == 0 && r.role == "system" && config.tools.empty()) {
            std::vector<PromptSegment> split_segs;
            if (split_gemma4_system_footer(seg_toks, seg_text, add_special, split_segs)) {
                for (auto& s : split_segs) {
                    segments.push_back(std::move(s));
                }
                continue;
            }
        }

        segments.push_back(PromptSegment{
            "message_" + std::to_string(idx) + "_" + r.role,
            r.role,
            seg_text,
            std::move(seg_toks),
            hash_message(r.role, seg_text),
            true,
            false,
        });
    }

    if (!gen_tokens.empty()) {
        segments.push_back(PromptSegment{
            "generation_prompt",
            "assistant",
            gen_prompt,
            std::move(gen_tokens),
            "",
            false,
            false,
        });
    }

    return segments;
}

std::string task_message_hash(const std::string& role, const std::string& content) {
    return sha256_hex(json{{"role", role}, {"content", content}}.dump());
}

CompiledPrompt PromptPipeline::compile_chat(const ChatSessionConfig& config) const {
    // Identify the task before templates and tools change the rendered chunks.
    const auto system = std::find_if(config.messages.begin(), config.messages.end(),
        [](const ChatMessage& msg) { return msg.role == "system"; });
    std::string task_hash;
    if (!config.messages.empty()) {
        const auto& msg = system != config.messages.end() ? *system : config.messages.front();
        task_hash = task_message_hash(msg.role, msg.content);
    } else {
        task_hash = sha256_hex("[]");
    }

    ChatSessionConfig cfg = config;
    if (cfg.custom_template.empty()) {
        cfg.custom_template = default_chat_template_;
    }
    if (!template_patches_.empty()) {
        std::string tpl = cfg.custom_template.empty() ? info_.chat_template : cfg.custom_template;
        bool patched = false;
        for (const auto& p : template_patches_) {
            if (p.find.empty()) continue;
            size_t pos = 0;
            while ((pos = tpl.find(p.find, pos)) != std::string::npos) {
                tpl.replace(pos, p.find.size(), p.replace);
                pos += p.replace.size();
                patched = true;
            }
        }
        if (patched) {
            cfg.custom_template = std::move(tpl);
        }
    }
    auto session = std::make_shared<ChatSession>(model_, cfg);
    const std::string formatted = session->prompt_text();
    const bool add_special = should_add_special(formatted);
    auto tokens = model_->tokenize(formatted, add_special, true);
    auto segments = segment_chat_session(*session, cfg, formatted, tokens, add_special);

    CompiledPrompt out;
    out.formatted_text = formatted;
    out.tokens = std::move(tokens);
    out.task_hash = std::move(task_hash);
    out.segments = std::move(segments);
    out.chat_session = std::move(session);
    out.mode = "chat";
    out.template_name = cfg.custom_template.empty() ? "model" : cfg.custom_template;
    out.format_name = out.chat_session->format_name();
    out.supports_thinking = out.chat_session->supports_thinking();
    return out;
}

CompiledPrompt PromptPipeline::compile_text(const std::string& prompt, bool add_special) const {
    const bool eff_special = add_special && should_add_special(prompt);
    auto tokens = model_->tokenize(prompt, eff_special, true);
    const std::string h = hash_message("prompt", prompt);

    CompiledPrompt out;
    out.formatted_text = prompt;
    out.tokens = tokens;
    out.task_hash = h;
    out.segments.push_back(PromptSegment{
        "prompt",
        "prompt",
        prompt,
        std::move(tokens),
        h,
        true,
        false,
    });
    out.mode = "text";
    out.template_name = "raw";
    return out;
}

} // namespace covas
