from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def hash_message(role: str, content: str) -> str:
    """Compute a deterministic SHA-256 hex digest for a canonical (role, content) message."""
    canonical = json.dumps(
        {"role": role, "content": content},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class PromptSegment:
    """Named slice of a compiled prompt with its exact token span and cache hints."""

    name: str
    role: str
    text: str
    tokens: list[int]
    content_hash: str = ""
    cacheable: bool = True
    pinned: bool = False


@dataclass(slots=True)
class CompiledPrompt:
    """Compiled prompt ready for KV cache planning and model prefill."""

    formatted_text: str
    tokens: list[int]
    task_hash: str = ""
    segments: list[PromptSegment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    chat_session: Any | None = None
