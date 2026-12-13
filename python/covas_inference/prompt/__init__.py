"""OpenAI message conversion for the native prompt compiler."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from covas_inference import _native
from covas_inference._native import CompiledPrompt, PromptSegment
from covas_inference._native import task_message_hash as hash_message


class DefaultPromptPipeline:
    def __init__(self, model: _native.Model, default_chat_template: str = "") -> None:
        self._pipeline = _native.PromptPipeline(model, default_chat_template)

    def compile_chat(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = True,
        custom_template: str = "",
        **kwargs: Any,
    ) -> CompiledPrompt:
        payload = dict(
            kwargs,
            messages=list(messages),
            add_generation_prompt=add_generation_prompt,
            chat_template=custom_template,
        )
        return self._pipeline.compile_chat(_native.chat_config_from_json(json.dumps(payload)))

    def compile_text(self, prompt: str, add_special: bool = True) -> CompiledPrompt:
        return self._pipeline.compile_text(prompt, add_special)


__all__ = ["CompiledPrompt", "DefaultPromptPipeline", "PromptSegment", "hash_message"]
