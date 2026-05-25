"""
llm_token_estimate — fast heuristic token count approximation.

No dependencies. Uses character-based heuristics (chars/4 ≈ tokens).
Accurate enough for context-limit checks without loading tiktoken.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# Characters per token — calibrated on GPT/Claude tokenizers
_CHARS_PER_TOKEN = 4.0

# Per-message overhead (role tag + structural tokens)
_MESSAGE_OVERHEAD = 4

# System message overhead
_SYSTEM_OVERHEAD = 3

# Reply priming overhead (added by assistant reply start)
_REPLY_OVERHEAD = 3


@dataclass
class TokenEstimate:
    """Result of a token estimation call."""

    estimated: int
    model: str | None = None
    method: str = "char_heuristic"
    # Components, for debugging
    components: dict[str, int] = field(default_factory=dict)

    def fits_in(self, max_tokens: int, *, overhead: int = 0) -> bool:
        """Return True if this estimate fits within *max_tokens* (minus overhead)."""
        return (self.estimated + overhead) <= max_tokens

    def __int__(self) -> int:
        return self.estimated

    def __repr__(self) -> str:
        parts = [f"estimated={self.estimated}"]
        if self.model:
            parts.append(f"model={self.model!r}")
        return f"TokenEstimate({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _count_text_tokens(text: str) -> int:
    """Estimate token count for a plain text string."""
    if not text:
        return 0
    # Simple char/4 heuristic, rounded up
    return max(1, -(-len(text) // int(_CHARS_PER_TOKEN)))


def _extract_text(content: Any) -> str:
    """Extract text from a string or content-block list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                t = block.get("type", "")
                if t == "text":
                    parts.append(block.get("text", ""))
                elif t == "tool_result":
                    # Recurse into nested content
                    parts.append(_extract_text(block.get("content", "")))
                elif t == "tool_use":
                    # Count input JSON as text
                    import json
                    try:
                        parts.append(json.dumps(block.get("input", {})))
                    except Exception:
                        pass
                elif t == "thinking":
                    parts.append(block.get("thinking", ""))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return " ".join(parts)
    # Fallback: stringify
    return str(content)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def count_tokens(text: str, *, model: str | None = None) -> int:
    """
    Estimate the number of tokens in *text*.

    Uses a character-based heuristic (chars / 4, ceiling).
    No network calls, no extra dependencies.

    Args:
        text: The text to estimate.
        model: Optional model name (reserved for future per-model tuning).

    Returns:
        Estimated token count (int).
    """
    return _count_text_tokens(text)


def estimate_tokens(text: str, *, model: str | None = None) -> TokenEstimate:
    """
    Return a :class:`TokenEstimate` for *text*.

    Like :func:`count_tokens` but wraps the result in a dataclass
    with metadata.

    Args:
        text: The text to estimate.
        model: Optional model name.

    Returns:
        :class:`TokenEstimate`
    """
    n = _count_text_tokens(text)
    return TokenEstimate(estimated=n, model=model, components={"text": n})


def count_message_tokens(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    system: str | None = None,
) -> int:
    """
    Estimate total tokens for an Anthropic/OpenAI message list.

    Each message gets a per-message overhead of ~4 tokens (role tag etc.).
    An optional *system* prompt adds ~3 tokens of overhead.
    A reply-priming overhead of ~3 tokens is always added.

    Args:
        messages: List of ``{"role": ..., "content": ...}`` dicts.
        model: Optional model name.
        system: Optional system prompt string.

    Returns:
        Estimated total token count.
    """
    total = _REPLY_OVERHEAD
    if system:
        total += _SYSTEM_OVERHEAD + _count_text_tokens(system)
    for msg in messages:
        content = msg.get("content", "")
        text = _extract_text(content)
        total += _MESSAGE_OVERHEAD + _count_text_tokens(text)
    return total


def estimate_message_tokens(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    system: str | None = None,
) -> TokenEstimate:
    """
    Return a :class:`TokenEstimate` for a full message list.

    Args:
        messages: List of message dicts.
        model: Optional model name.
        system: Optional system prompt.

    Returns:
        :class:`TokenEstimate`
    """
    total = _REPLY_OVERHEAD
    components: dict[str, int] = {"reply_priming": _REPLY_OVERHEAD}
    if system:
        sys_tokens = _SYSTEM_OVERHEAD + _count_text_tokens(system)
        total += sys_tokens
        components["system"] = sys_tokens
    for i, msg in enumerate(messages):
        content = msg.get("content", "")
        text = _extract_text(content)
        msg_tokens = _MESSAGE_OVERHEAD + _count_text_tokens(text)
        total += msg_tokens
        components[f"message_{i}"] = msg_tokens
    return TokenEstimate(
        estimated=total,
        model=model,
        components=components,
    )


def fits_in_context(
    text: str,
    max_tokens: int,
    *,
    overhead: int = 0,
    model: str | None = None,
) -> bool:
    """
    Return True if *text* fits in a context window of *max_tokens*.

    Args:
        text: The text to check.
        max_tokens: Context window size.
        overhead: Extra tokens to reserve (e.g. for system prompt, reply).
        model: Optional model name.

    Returns:
        bool
    """
    return (_count_text_tokens(text) + overhead) <= max_tokens


def messages_fit_in_context(
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    system: str | None = None,
    overhead: int = 0,
    model: str | None = None,
) -> bool:
    """
    Return True if the message list fits in a context window.

    Args:
        messages: List of message dicts.
        max_tokens: Context window size.
        system: Optional system prompt.
        overhead: Extra tokens to reserve.
        model: Optional model name.

    Returns:
        bool
    """
    total = count_message_tokens(messages, model=model, system=system)
    return (total + overhead) <= max_tokens


def split_text(
    text: str,
    max_tokens: int,
    *,
    overlap_tokens: int = 0,
) -> list[str]:
    """
    Split *text* into chunks that each fit within *max_tokens*.

    Uses character boundaries (no sentence awareness). Suitable for
    chunking documents before embedding or summarization.

    Args:
        text: Text to split.
        max_tokens: Max tokens per chunk.
        overlap_tokens: Token overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be less than max_tokens")
    max_chars = int(max_tokens * _CHARS_PER_TOKEN)
    overlap_chars = int(overlap_tokens * _CHARS_PER_TOKEN)
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        step = max_chars - overlap_chars
        if step <= 0:
            break
        start += step
    return chunks
