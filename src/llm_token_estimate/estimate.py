"""Heuristic LLM token-count estimator.

Default backend is a character-based heuristic (chars/4 baseline) with
per-provider multipliers. Optional `tiktoken` backend gives exact OpenAI
counts if the user has installed it via the `[tiktoken]` extra.

See README for the full design rationale. Short version: BPE tokenizers
spend about 4 characters per token on plain English, slightly more on
code/JSON-heavy text, and small per-provider deltas exist. We model that
as a ratio (chars per token) plus a small per-provider multiplier.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

# ---- public types ----


class Provider(str, Enum):
    """LLM provider hint used to pick a heuristic multiplier and overhead.

    The string value is the lowercase provider name so callers can also
    pass the string (e.g. `provider="anthropic"`) if they prefer.
    """

    GENERIC = "generic"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    GEMINI = "gemini"
    BEDROCK = "bedrock"


# ---- public API ----


def estimate_tokens(
    text: str,
    provider: Provider | str = Provider.GENERIC,
    method: str = "heuristic",
    model: str | None = None,
) -> int:
    """Estimate token count for `text`.

    Args:
        text: input string. Empty string returns 0.
        provider: which provider's BPE the estimate should approximate.
            Accepts a `Provider` enum or a lowercase string.
        method: "heuristic" (default, zero deps) or "tiktoken" (requires
            the `[tiktoken]` extra; raises `ImportError` if not installed).
        model: optional model id. Used by `method="tiktoken"` to pick the
            right encoding, and by `Provider.BEDROCK` to dispatch between
            the Anthropic and OpenAI sub-heuristics.

    Returns:
        Estimated token count. Always >= 0; non-empty inputs return >= 1.
    """
    if not text:
        return 0
    if method == "tiktoken":
        return _tiktoken_count(text, model=model)
    if method != "heuristic":
        raise ValueError(f"unknown method {method!r}, expected 'heuristic' or 'tiktoken'")
    return _heuristic_count(text, provider=_coerce_provider(provider), model=model)


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    provider: Provider | str = Provider.GENERIC,
    method: str = "heuristic",
    model: str | None = None,
) -> int:
    """Estimate total tokens for a structured messages list.

    Sums per-message token counts and adds a small per-message overhead
    for role tagging. The overhead approximates the wrapper tokens that
    real provider tokenizers add for `role: user`-style framing.

    Each message must have a `content` field (string). Other fields are
    ignored for the count except `role`, which is included in the text
    flowed into the heuristic.
    """
    if not messages:
        return 0
    prov = _coerce_provider(provider)
    overhead_per_message = _per_message_overhead(prov)
    total = 0
    for msg in messages:
        # role + content both contribute, mirroring how tokenizers see the
        # actual wire payload. content is required; role defaults to "user".
        content = msg.get("content", "")
        role = msg.get("role", "user")
        if not isinstance(content, str):
            # Defensive: callers sometimes pass list-of-parts. Stringify so
            # we never crash on count, even if the estimate is rougher.
            content = str(content)
        # Estimate the role + content together. Adding the role into the
        # text is a closer approximation than treating role as zero-cost.
        body = f"{role}: {content}" if role else content
        total += estimate_tokens(body, provider=prov, method=method, model=model)
        total += overhead_per_message
    return total


def estimate_chars_to_tokens_ratio(text: str) -> float:
    """Return the chars-per-token ratio the heuristic would pick for `text`.

    Useful for tuning, sanity checks, and explaining the estimate to a
    user ("we counted 3.5 chars per token because this looks like code").
    Returns 4.0 for the English baseline, 3.5 when `text` is detected as
    code-ish or symbol-heavy.
    """
    if not text:
        return 4.0
    return _ratio_for(text)


# ---- internals ----


def _coerce_provider(provider: Provider | str) -> Provider:
    """Accept either the enum or a string and fall back to GENERIC on unknown."""
    if isinstance(provider, Provider):
        return provider
    if not isinstance(provider, str):
        return Provider.GENERIC
    try:
        return Provider(provider.lower())
    except ValueError:
        # Unknown provider name -> behave like GENERIC. This matches the
        # principle of least surprise for casual callers.
        return Provider.GENERIC


def _heuristic_count(text: str, provider: Provider, model: str | None) -> int:
    ratio = _ratio_for(text)
    multiplier = _provider_multiplier(provider, model=model)
    # tokens = chars / ratio * multiplier, rounded up, never zero for non-empty.
    raw = len(text) / ratio * multiplier
    return max(1, math.ceil(raw))


def _ratio_for(text: str) -> float:
    """Decide chars-per-token ratio based on a code-ish detector.

    The detector trips when:
      * more than 30% of characters are non-ASCII (CJK, emoji-heavy text
        tends to use more tokens per character so the ratio drops), or
      * the input has a high density of `{};:()`, signalling source code
        or JSON payloads.
    """
    if not text:
        return 4.0
    n = len(text)
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii / n > 0.30:
        return 3.5
    symbols = sum(1 for c in text if c in "{};:()")
    # 1 symbol per 20 chars is roughly the threshold where source code
    # starts to dominate. Tuned empirically against a few sample files.
    if symbols / n > 0.05:
        return 3.5
    return 4.0


def _provider_multiplier(provider: Provider, model: str | None) -> float:
    """Per-provider tweak applied on top of the char/ratio base.

    Numbers picked from looking at sample-prompt token counts across each
    provider's official tokenizer. They are deliberately small; the goal
    is "in the right ballpark", not "exact".
    """
    if provider is Provider.ANTHROPIC:
        return 1.05
    if provider is Provider.OPENAI:
        return 1.0
    if provider is Provider.GEMINI:
        return 1.0
    if provider is Provider.BEDROCK:
        # Bedrock is a passthrough to many vendors. Route by model id.
        if model and model.lower().startswith("anthropic."):
            return 1.05
        # Llama, Mistral, Cohere, Titan, AI21 all sit close to OpenAI's
        # cl100k for English. Use the OpenAI base.
        return 1.0
    # GENERIC and anything else.
    return 1.0


def _per_message_overhead(provider: Provider) -> int:
    """Tokens added per message for role tagging / wire framing.

    Anthropic: ~3 tokens per message (role tag + delimiter).
    OpenAI: ~4 tokens per message (the famous `<|im_start|>role\\n...`
    framing for chat completions).
    Gemini / Bedrock / Generic: ~3 as a safe middle.
    """
    if provider is Provider.OPENAI:
        return 4
    if provider is Provider.ANTHROPIC:
        return 3
    return 3


def _tiktoken_count(text: str, model: str | None) -> int:
    try:
        import tiktoken  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError(
            "tiktoken is required for method='tiktoken'. "
            "Install it with: pip install 'llm-token-estimate[tiktoken]'"
        ) from e
    # Pick an encoding. If a model id is given, prefer `encoding_for_model`;
    # fall back to cl100k_base, which is what GPT-4 / GPT-3.5-turbo use.
    enc = None
    if model:
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            enc = None
    if enc is None:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))
