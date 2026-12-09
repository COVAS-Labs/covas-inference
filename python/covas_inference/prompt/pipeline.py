from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from covas_inference import _native
from covas_inference.prompt.types import CompiledPrompt, PromptSegment, hash_message


@runtime_checkable
class PromptPipeline(Protocol):
    """Protocol for custom prompt rendering, segmentation, and tokenization strategies."""

    def compile_chat(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        custom_template: str = "",
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool = False,
        enable_thinking: bool = True,
        reasoning_format: str = "auto",
        chat_template_kwargs: dict[str, Any] | None = None,
        grammar: str = "",
        json_schema: str = "",
    ) -> CompiledPrompt: ...

    def compile_text(
        self,
        prompt: str,
        add_special: bool = True,
    ) -> CompiledPrompt: ...


def _find_tool_json_spans(
    seg0_text: str,
    tool_names: list[str],
) -> list[tuple[int, int]] | None:
    """Locate rendered per-tool JSON spans matching `tool_names` in order within `seg0_text`."""
    if not tool_names or not seg0_text:
        return None

    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, str]] = []
    pos = 0
    n = len(seg0_text)

    while pos < n:
        brace = seg0_text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end_pos = decoder.raw_decode(seg0_text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        pos = end_pos
        if not isinstance(obj, dict):
            continue

        matched_name: str | None = None
        if (
            obj.get("type") == "function"
            and isinstance(obj.get("function"), dict)
            and isinstance(obj["function"].get("name"), str)
        ):
            matched_name = obj["function"]["name"]
        elif isinstance(obj.get("name"), str) and (
            "parameters" in obj or "description" in obj
        ):
            matched_name = obj["name"]

        if matched_name is not None:
            candidates.append((brace, end_pos, matched_name))

    count = len(tool_names)
    if len(candidates) < count:
        return None

    best_run: list[tuple[int, int]] | None = None
    for start_idx in range(0, len(candidates) - count + 1):
        window = candidates[start_idx : start_idx + count]
        if [c[2] for c in window] != tool_names:
            continue
        gaps_ok = True
        for k in range(count - 1):
            gap = seg0_text[window[k][1] : window[k + 1][0]]
            if len(gap) > 16 or gap.strip() not in ("", ","):
                gaps_ok = False
                break
        if gaps_ok:
            best_run = [(s, e) for s, e, _ in window]

    return best_run


def _find_gemma4_tool_spans(
    seg0_text: str,
    tool_names: list[str],
) -> list[tuple[int, int]] | None:
    """Locate Gemma 4 `<|tool>declaration:name{...}<tool|>` spans matching `tool_names`."""
    if not tool_names or "<|tool>declaration:" not in seg0_text:
        return None

    open_tag = "<|tool>"
    decl_prefix = "<|tool>declaration:"
    close_tag = "<tool|>"
    candidates: list[tuple[int, int, str]] = []
    pos = 0
    n = len(seg0_text)

    while pos < n:
        start = seg0_text.find(decl_prefix, pos)
        if start == -1:
            break
        end_tag = seg0_text.find(close_tag, start + len(decl_prefix))
        if end_tag == -1:
            break
        end = end_tag + len(close_tag)
        name_start = start + len(decl_prefix)
        brace = seg0_text.find("{", name_start, end_tag)
        name_end = brace if brace != -1 else end_tag
        matched_name = seg0_text[name_start:name_end].strip()
        if matched_name and open_tag not in seg0_text[name_start:end_tag]:
            candidates.append((start, end, matched_name))
        pos = end

    count = len(tool_names)
    if len(candidates) < count:
        return None

    best_run: list[tuple[int, int]] | None = None
    for start_idx in range(0, len(candidates) - count + 1):
        window = candidates[start_idx : start_idx + count]
        if [c[2] for c in window] != tool_names:
            continue
        gaps_ok = True
        for k in range(count - 1):
            gap = seg0_text[window[k][1] : window[k + 1][0]]
            if len(gap) > 16 or gap.strip() != "":
                gaps_ok = False
                break
        if gaps_ok:
            best_run = [(s, e) for s, e, _ in window]

    return best_run


def _normalize_message_content(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(raw_content)


def _to_native_messages(messages: Sequence[dict[str, Any]]) -> list[_native.ChatMessage]:
    out: list[_native.ChatMessage] = []
    for m in messages:
        tool_calls_out: list[_native.ChatToolCall] = []
        raw_tcs = m.get("tool_calls") or []
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            args_raw = fn.get("arguments", "")
            args_str = (
                args_raw
                if isinstance(args_raw, str)
                else json.dumps(args_raw, separators=(",", ":"), ensure_ascii=False)
            )
            tool_calls_out.append(
                _native.ChatToolCall(
                    id=str(tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=args_str,
                )
            )

        out.append(
            _native.ChatMessage(
                role=str(m.get("role", "user")),
                content=_normalize_message_content(m.get("content", "")),
                reasoning_content=str(m.get("reasoning_content") or ""),
                tool_calls=tool_calls_out,
                tool_call_id=str(m.get("tool_call_id") or ""),
                tool_name=str(m.get("name") or ""),
            )
        )
    return out


def _to_native_tools(tools: Sequence[dict[str, Any]] | None) -> list[_native.ChatTool]:
    if not tools:
        return []
    out: list[_native.ChatTool] = []
    for t in tools:
        if not isinstance(t, dict):
            raise ValueError(f"Invalid tool specification: {t!r}")
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "")
        if not name:
            raise ValueError(f"Tool definition missing function name: {t!r}")
        desc = str(fn.get("description") or "")
        params = fn.get("parameters", {})
        params_json = (
            params
            if isinstance(params, str)
            else json.dumps(params if params is not None else {}, ensure_ascii=False)
        )
        out.append(_native.ChatTool(name=name, description=desc, parameters_json=params_json))
    return out


def _parse_tool_choice(tool_choice: str | dict[str, Any] | None) -> tuple[str, list[str]]:
    if tool_choice is None or tool_choice == "auto":
        return "auto", []
    if tool_choice in ("required", "none"):
        return str(tool_choice), []
    if isinstance(tool_choice, dict):
        tc_type = tool_choice.get("type")
        if tc_type == "function" and isinstance(tool_choice.get("function"), dict):
            fn_name = str(tool_choice["function"].get("name") or "")
            if not fn_name:
                raise ValueError("tool_choice.function.name must be non-empty")
            return "required", [fn_name]
        if tc_type == "allowed_tools" and isinstance(tool_choice.get("allowed_tools"), dict):
            allowed_block = tool_choice["allowed_tools"]
            mode = str(allowed_block.get("mode") or "auto")
            if mode not in ("auto", "required"):
                raise ValueError(f"allowed_tools.mode must be 'auto' or 'required', got {mode!r}")
            raw_tools = allowed_block.get("tools")
            if not isinstance(raw_tools, list):
                raise ValueError("allowed_tools.tools must be a list")
            names: list[str] = []
            for item in raw_tools:
                if (
                    not isinstance(item, dict)
                    or item.get("type") != "function"
                    or not isinstance(item.get("function"), dict)
                ):
                    raise ValueError(f"Invalid entry in allowed_tools.tools: {item!r}")
                names.append(str(item["function"].get("name") or ""))
            if not names:
                if mode == "required":
                    raise ValueError("Required allowed_tools must contain at least one function")
                return "none", []
            return mode, names
    raise ValueError(f"Unsupported tool_choice: {tool_choice!r}")


class DefaultPromptPipeline:
    """Default prompt compiler backed by llama.cpp common ChatSession and tokenizer."""

    def __init__(
        self,
        model: _native.Model,
        default_chat_template: str = "",
    ) -> None:
        self._model = model
        self._default_chat_template = default_chat_template
        self._info = model.info()
        self._bos_text = ""
        if self._info.bos_token >= 0:
            self._bos_text = model.token_to_piece_bytes(
                self._info.bos_token, 0, True
            ).decode("utf-8", errors="ignore")

    def _should_add_special(self, formatted_text: str) -> bool:
        return not (self._bos_text and formatted_text.startswith(self._bos_text))

    def _apply_template_with_fallback(
        self,
        native_msgs: list[_native.ChatMessage],
        add_generation_prompt: bool,
        custom_template: str,
    ) -> tuple[str, str]:
        template = custom_template or self._default_chat_template
        try:
            text = self._model.apply_chat_template(
                native_msgs,
                add_generation_prompt=add_generation_prompt,
                custom_template=template,
            )
            return text, template or "model"
        except RuntimeError:
            if template == "chatml":
                raise
            text = self._model.apply_chat_template(
                native_msgs,
                add_generation_prompt=add_generation_prompt,
                custom_template="chatml",
            )
            return text, "chatml"

    def compile_chat(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        custom_template: str = "",
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool = False,
        enable_thinking: bool = True,
        reasoning_format: str = "auto",
        chat_template_kwargs: dict[str, Any] | None = None,
        grammar: str = "",
        json_schema: str = "",
    ) -> CompiledPrompt:
        native_msgs = _to_native_messages(messages)
        native_tools = _to_native_tools(tools)
        tc_mode, tc_allowed = _parse_tool_choice(tool_choice)
        serialized_kwargs = {
            str(k): json.dumps(v, ensure_ascii=False)
            for k, v in (chat_template_kwargs or {}).items()
        }

        template = custom_template or self._default_chat_template
        session_cfg = _native.ChatSessionConfig(
            messages=native_msgs,
            tools=native_tools,
            tool_choice=tc_mode,
            allowed_tools=tc_allowed,
            parallel_tool_calls=parallel_tool_calls,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_format=reasoning_format,
            custom_template=template,
            chat_template_kwargs=serialized_kwargs,
            grammar=grammar,
            json_schema=json_schema,
            use_jinja=True,
        )
        session = _native.ChatSession(self._model, session_cfg)

        formatted_text = session.prompt_text()
        add_special = self._should_add_special(formatted_text)
        tokens = self._model.tokenize(
            formatted_text,
            add_special=add_special,
            parse_special=True,
        )

        segments = self._segment_chat_session(
            session=session,
            native_msgs=native_msgs,
            native_tools=native_tools,
            has_template_kwargs=bool(serialized_kwargs),
            formatted_text=formatted_text,
            full_tokens=tokens,
            add_special=add_special,
            add_generation_prompt=add_generation_prompt,
            template_used=template,
        )

        if segments and segments[0].content_hash:
            task_hash = segments[0].content_hash
        elif native_msgs:
            task_hash = hash_message(native_msgs[0].role, native_msgs[0].content)
        else:
            task_hash = ""

        return CompiledPrompt(
            formatted_text=formatted_text,
            tokens=tokens,
            task_hash=task_hash,
            segments=segments,
            metadata={
                "mode": "chat",
                "template": template or "model",
                "format": session.format_name(),
                "supports_thinking": session.supports_thinking(),
            },
            chat_session=session,
        )

    def _split_tools_segment(
        self,
        seg0_tokens: list[int],
        seg0_text: str,
        seg0_role: str,
        native_tools: list[_native.ChatTool],
        add_special: bool,
    ) -> list[PromptSegment] | None:
        if not native_tools or seg0_role != "system" or not seg0_tokens:
            return None

        tool_names = [t.name for t in native_tools]
        spans = _find_tool_json_spans(seg0_text, tool_names)
        if spans is None:
            spans = _find_gemma4_tool_spans(seg0_text, tool_names)
        if spans is None:
            return None

        preamble_text = seg0_text[: spans[0][0]]
        if not preamble_text:
            return None

        tool_texts = [
            seg0_text[spans[k][0] : spans[k + 1][0]] for k in range(len(spans) - 1)
        ]
        last_s, last_e = spans[-1]
        tail = seg0_text[last_e:]
        if tail.startswith("\r\n"):
            last_end = last_e + 2
        elif tail.startswith("\n"):
            last_end = last_e + 1
        else:
            last_end = last_e
        tool_texts.append(seg0_text[last_s:last_end])
        footer_text = seg0_text[last_end:]

        preamble_add_special = add_special and not (
            self._bos_text and preamble_text.startswith(self._bos_text)
        )
        preamble_tokens = self._model.tokenize(
            preamble_text,
            add_special=preamble_add_special,
            parse_special=True,
        )
        if not preamble_tokens:
            return None

        tool_token_lists: list[list[int]] = []
        for t_text in tool_texts:
            t_tokens = self._model.tokenize(t_text, add_special=False, parse_special=True)
            if not t_tokens:
                return None
            tool_token_lists.append(t_tokens)

        footer_tokens = (
            self._model.tokenize(footer_text, add_special=False, parse_special=True)
            if footer_text
            else []
        )

        reconstructed = list(preamble_tokens)
        for t_tokens in tool_token_lists:
            reconstructed.extend(t_tokens)
        reconstructed.extend(footer_tokens)

        if reconstructed != seg0_tokens:
            return None

        out: list[PromptSegment] = [
            PromptSegment(
                name="message_0_system",
                role="system",
                text=preamble_text,
                tokens=preamble_tokens,
                content_hash=hash_message("system", preamble_text),
                cacheable=True,
                pinned=True,
            )
        ]
        for idx, (tool, t_text, t_tokens) in enumerate(
            zip(native_tools, tool_texts, tool_token_lists, strict=True)
        ):
            out.append(
                PromptSegment(
                    name=f"tool_{idx}_{tool.name}",
                    role="tool_def",
                    text=t_text,
                    tokens=t_tokens,
                    content_hash=hash_message("tool_def", t_text),
                    cacheable=True,
                    pinned=False,
                )
            )
        if footer_tokens:
            out.append(
                PromptSegment(
                    name="tools_footer",
                    role="system",
                    text=footer_text,
                    tokens=footer_tokens,
                    content_hash=hash_message("system", footer_text),
                    cacheable=True,
                    pinned=False,
                )
            )
        return out

    def _split_gemma4_system_footer(
        self,
        seg0_tokens: list[int],
        seg0_text: str,
        add_special: bool,
    ) -> list[PromptSegment] | None:
        """Split trailing `<turn|>\\n` off a Gemma 4 no-tools system turn so its preamble matches
        the `message_0_system` preamble produced when tools are injected before `<turn|>\\n`."""
        footer_text = "<turn|>\n"
        if not seg0_text.endswith(footer_text) or "<|turn>system" not in seg0_text:
            return None
        preamble_text = seg0_text[: -len(footer_text)]
        if not preamble_text:
            return None
        preamble_add_special = add_special and not (
            self._bos_text and preamble_text.startswith(self._bos_text)
        )
        preamble_tokens = self._model.tokenize(
            preamble_text,
            add_special=preamble_add_special,
            parse_special=True,
        )
        footer_tokens = self._model.tokenize(
            footer_text,
            add_special=False,
            parse_special=True,
        )
        if not preamble_tokens or not footer_tokens:
            return None
        if preamble_tokens + footer_tokens != seg0_tokens:
            return None
        return [
            PromptSegment(
                name="message_0_system",
                role="system",
                text=preamble_text,
                tokens=preamble_tokens,
                content_hash=hash_message("system", preamble_text),
                cacheable=True,
                pinned=True,
            ),
            PromptSegment(
                name="system_footer",
                role="system",
                text=footer_text,
                tokens=footer_tokens,
                content_hash=hash_message("system", footer_text),
                cacheable=True,
                pinned=False,
            ),
        ]

    def _segment_chat_session(
        self,
        session: _native.ChatSession,
        native_msgs: list[_native.ChatMessage],
        native_tools: list[_native.ChatTool],
        has_template_kwargs: bool,
        formatted_text: str,
        full_tokens: list[int],
        add_special: bool,
        add_generation_prompt: bool,
        template_used: str,
    ) -> list[PromptSegment]:
        has_tools = bool(native_tools)
        if not native_msgs:
            return [
                PromptSegment(
                    name="prompt",
                    role="assistant" if add_generation_prompt else "system",
                    text=formatted_text,
                    tokens=list(full_tokens),
                    cacheable=not add_generation_prompt,
                )
            ]

        gen_prompt = session.generation_prompt() if add_generation_prompt else ""
        if gen_prompt and formatted_text.endswith(gen_prompt):
            body_text = formatted_text[: -len(gen_prompt)]
            body_tokens = self._model.tokenize(
                body_text,
                add_special=add_special,
                parse_special=True,
            )
            if (
                len(body_tokens) <= len(full_tokens)
                and full_tokens[: len(body_tokens)] == body_tokens
            ):
                gen_tokens = full_tokens[len(body_tokens) :]
            else:
                body_text = formatted_text
                body_tokens = full_tokens
                gen_tokens = []
        else:
            body_text = formatted_text
            body_tokens = full_tokens
            gen_tokens = []

        spans = session.split_message_spans(body_tokens) if body_tokens else []
        ranges: list[tuple[str, int, int]] = []
        if spans:
            valid = True
            first_pos = spans[0].pos
            if first_pos > 0:
                if (
                    not has_tools
                    and len(spans) == len(native_msgs)
                    and native_msgs[0].role != "system"
                ):
                    # Absorb leading BOS/prefix tokens into the first user/assistant message.
                    ranges.append((spans[0].role, 0, first_pos + spans[0].len))
                    span_iter = spans[1:]
                else:
                    lead_role = (
                        native_msgs[0].role
                        if native_msgs[0].role == "system"
                        else "system"
                    )
                    ranges.append((lead_role, 0, first_pos))
                    span_iter = spans
            else:
                span_iter = spans

            for sp in span_iter:
                ranges.append((sp.role, sp.pos, sp.pos + sp.len))

            # Verify contiguous non-overlapping coverage of body_tokens.
            cursor = 0
            for _role, start, end in ranges:
                if start != cursor or end <= start or end > len(body_tokens):
                    valid = False
                    break
                cursor = end
            if valid and cursor == len(body_tokens):
                segments: list[PromptSegment] = []
                exact_len_match = len(ranges) == len(native_msgs)
                plain_aligned = not has_template_kwargs
                for idx, (seg_role, start, end) in enumerate(ranges):
                    seg_tokens = body_tokens[start:end]
                    seg_text = self._model.detokenize(
                        seg_tokens, remove_special=False, unparse_special=True
                    )
                    if idx == 0 and has_tools and seg_role == "system":
                        split_tools = self._split_tools_segment(
                            seg0_tokens=seg_tokens,
                            seg0_text=seg_text,
                            seg0_role=seg_role,
                            native_tools=native_tools,
                            add_special=add_special,
                        )
                        if split_tools is not None:
                            segments.extend(split_tools)
                            continue
                    elif idx == 0 and not has_tools and seg_role == "system":
                        split_sys = self._split_gemma4_system_footer(
                            seg0_tokens=seg_tokens,
                            seg0_text=seg_text,
                            add_special=add_special,
                        )
                        if split_sys is not None:
                            segments.extend(split_sys)
                            continue

                    can_use_raw = (
                        plain_aligned
                        and idx < len(native_msgs)
                        and not (idx == 0 and has_tools)
                    )
                    msg = native_msgs[idx] if can_use_raw else None
                    if (
                        msg is not None
                        and msg.role == seg_role
                        and not msg.tool_calls
                        and not msg.reasoning_content
                        and not msg.tool_call_id
                        and not msg.tool_name
                        and (exact_len_match or msg.content.strip() in seg_text)
                    ):
                        c_hash = hash_message(msg.role, msg.content)
                    else:
                        if not exact_len_match:
                            plain_aligned = False
                        c_hash = hash_message(seg_role, seg_text)

                    segments.append(
                        PromptSegment(
                            name=f"message_{idx}_{seg_role}",
                            role=seg_role,
                            text=seg_text,
                            tokens=seg_tokens,
                            content_hash=c_hash,
                            cacheable=True,
                            pinned=(idx == 0 and seg_role == "system"),
                        )
                    )

                if gen_tokens:
                    gen_text = (
                        formatted_text[len(body_text) :]
                        if body_text != formatted_text
                        else gen_prompt
                    )
                    segments.append(
                        PromptSegment(
                            name="generation_prompt",
                            role="assistant",
                            text=gen_text,
                            tokens=gen_tokens,
                            content_hash="",
                            cacheable=False,
                        )
                    )
                return segments

        # Fallback for templates without message delimiters (or non-tool prefix match).
        if not has_tools and not has_template_kwargs:
            return self._segment_chat_messages(
                native_msgs=native_msgs,
                formatted_text=formatted_text,
                full_tokens=full_tokens,
                add_special=add_special,
                add_generation_prompt=add_generation_prompt,
                custom_template=template_used,
            )

        return [
            PromptSegment(
                name="chat",
                role="mixed",
                text=formatted_text,
                tokens=list(full_tokens),
                content_hash="",
                cacheable=False,
            )
        ]

    def _segment_chat_messages(
        self,
        native_msgs: list[_native.ChatMessage],
        formatted_text: str,
        full_tokens: list[int],
        add_special: bool,
        add_generation_prompt: bool,
        custom_template: str,
    ) -> list[PromptSegment]:
        if not native_msgs:
            return [
                PromptSegment(
                    name="prompt",
                    role="assistant" if add_generation_prompt else "system",
                    text=formatted_text,
                    tokens=list(full_tokens),
                    cacheable=not add_generation_prompt,
                )
            ]

        segments: list[PromptSegment] = []
        prev_char_pos = 0
        prev_tok_pos = 0

        for idx, msg in enumerate(native_msgs):
            prefix_text, _ = self._apply_template_with_fallback(
                native_msgs[: idx + 1],
                add_generation_prompt=False,
                custom_template=custom_template,
            )
            if not formatted_text.startswith(prefix_text) or len(prefix_text) < prev_char_pos:
                # Template rewrites/reorders earlier turns; keep exact single segment.
                return [
                    PromptSegment(
                        name="chat",
                        role="mixed",
                        text=formatted_text,
                        tokens=list(full_tokens),
                        content_hash="",
                        cacheable=False,
                    )
                ]

            prefix_tokens = self._model.tokenize(
                prefix_text,
                add_special=add_special,
                parse_special=True,
            )
            if (
                len(prefix_tokens) > len(full_tokens)
                or full_tokens[: len(prefix_tokens)] != prefix_tokens
                or len(prefix_tokens) < prev_tok_pos
            ):
                return [
                    PromptSegment(
                        name="chat",
                        role="mixed",
                        text=formatted_text,
                        tokens=list(full_tokens),
                        content_hash="",
                        cacheable=False,
                    )
                ]

            seg_tokens = full_tokens[prev_tok_pos : len(prefix_tokens)]
            segments.append(
                PromptSegment(
                    name=f"message_{idx}_{msg.role}",
                    role=msg.role,
                    text=formatted_text[prev_char_pos : len(prefix_text)],
                    tokens=seg_tokens,
                    content_hash=hash_message(msg.role, msg.content),
                    cacheable=True,
                    pinned=(msg.role == "system" and idx == 0),
                )
            )
            prev_char_pos = len(prefix_text)
            prev_tok_pos = len(prefix_tokens)

        if prev_tok_pos < len(full_tokens):
            segments.append(
                PromptSegment(
                    name="generation_prompt",
                    role="assistant",
                    text=formatted_text[prev_char_pos:],
                    tokens=full_tokens[prev_tok_pos:],
                    content_hash="",
                    cacheable=False,
                )
            )

        return segments

    def compile_text(
        self,
        prompt: str,
        add_special: bool = True,
    ) -> CompiledPrompt:
        tokens = self._model.tokenize(
            prompt,
            add_special=add_special,
            parse_special=True,
        )
        raw_hash = hash_message("raw", prompt)
        segments = [
            PromptSegment(
                name="raw_prompt",
                role="user",
                text=prompt,
                tokens=list(tokens),
                content_hash=raw_hash,
                cacheable=True,
            )
        ]
        return CompiledPrompt(
            formatted_text=prompt,
            tokens=tokens,
            task_hash=raw_hash,
            segments=segments,
            metadata={"mode": "completion"},
        )
