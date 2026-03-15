"""Utilities for Qwen prompt rendering and <think> block sanitization."""

from __future__ import annotations

import re
from typing import Any

_EMPTY_THINK_PREAMBLE_RE = re.compile(
    r"(<\|im_start\|>assistant\n)<think>\s*</think>\s*\Z",
    re.DOTALL,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_think_blocks(text: str) -> str:
    """Remove Qwen-style reasoning blocks from model output."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def apply_chat_template_without_thinking(
    tokenizer: Any,
    messages: list[dict[str, Any]],
) -> str:
    """Render a chat prompt with thinking disabled but no empty think prefix.

    Qwen's stock chat template appends an empty ``<think></think>`` block when
    ``enable_thinking=False``. That preamble can leak into generation, so strip
    only that trailing empty block while preserving the assistant prompt.
    """
    try:
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
    return _EMPTY_THINK_PREAMBLE_RE.sub(r"\1", prompt)
