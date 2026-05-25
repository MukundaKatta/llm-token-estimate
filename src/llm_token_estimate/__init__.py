"""
llm-token-estimate: Fast heuristic token counter — no model files required.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional


# Typical chars-per-token across GPT/Claude for English text.
# GPT-2/GPT-4: ~4 chars/token; Claude: ~3.5-4 chars/token.
_DEFAULT_CHARS_PER_TOKEN = 4.0
_CODE_CHARS_PER_TOKEN = 3.5   # code has more punctuation = denser tokens
_CJK_CHARS_PER_TOKEN = 1.5    # CJK characters each tend to be one token

_CJK_RE = re.compile(r"[一-鿿぀-ヿ가-힯]")
_CODE_RE = re.compile(r"```[\s\S]*?```|`[^`]+`")


def _detect_content_type(text: str) -> str:
    """Heuristic: detect if text is mostly code or CJK."""
    if not text:
        return "text"
    cjk_count = len(_CJK_RE.findall(text))
    if cjk_count / max(len(text), 1) > 0.3:
        return "cjk"
    code_match_len = sum(len(m) for m in _CODE_RE.findall(text))
    if code_match_len / max(len(text), 1) > 0.4:
        return "code"
    return "text"


def estimate(
    text: str,
    chars_per_token: Optional[float] = None,
    auto_detect: bool = True,
) -> int:
    """
    Estimate the number of tokens in ``text``.

    Parameters
    ----------
    chars_per_token:
        Override chars-per-token ratio (default: auto from content type).
    auto_detect:
        Detect code/CJK content and adjust ratio automatically.
    """
    if not text:
        return 0
    if chars_per_token is not None:
        ratio = chars_per_token
    elif auto_detect:
        kind = _detect_content_type(text)
        ratio = {"text": _DEFAULT_CHARS_PER_TOKEN, "code": _CODE_CHARS_PER_TOKEN, "cjk": _CJK_CHARS_PER_TOKEN}[kind]
    else:
        ratio = _DEFAULT_CHARS_PER_TOKEN
    return max(1, round(len(text) / ratio))


def estimate_messages(
    messages: list[dict[str, Any]],
    overhead_per_message: int = 4,
    **kwargs: Any,
) -> int:
    """
    Estimate total tokens for a list of role/content message dicts.

    Adds ``overhead_per_message`` per message for role/structure tokens.
    """
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate(content, **kwargs) + overhead_per_message
        elif isinstance(content, list):
            # Anthropic multi-part blocks
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += estimate(block.get("text", ""), **kwargs)
            total += overhead_per_message
    return total


@dataclass
class TokenBudget:
    """Track estimated token usage against a budget."""
    max_tokens: int
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used)

    @property
    def fraction_used(self) -> float:
        return self.used / self.max_tokens if self.max_tokens else 0.0

    def add(self, text: str, **kwargs: Any) -> int:
        """Estimate tokens in text and add to used. Returns estimated tokens."""
        n = estimate(text, **kwargs)
        self.used += n
        return n

    def would_exceed(self, text: str, **kwargs: Any) -> bool:
        return estimate(text, **kwargs) > self.remaining

    def reset(self) -> None:
        self.used = 0


def chars_for_tokens(n_tokens: int, chars_per_token: float = _DEFAULT_CHARS_PER_TOKEN) -> int:
    """Inverse: approximate character count for a given token count."""
    return round(n_tokens * chars_per_token)


__all__ = ["estimate", "estimate_messages", "TokenBudget", "chars_for_tokens"]
