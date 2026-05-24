"""Tests for llm-token-estimate.

These cover the heuristic backend deterministically and exercise the
tiktoken backend conditionally (skipped if tiktoken is not installed).
"""

from __future__ import annotations

import math
from unittest import mock

import pytest

from llm_token_estimate import (
    Provider,
    estimate_chars_to_tokens_ratio,
    estimate_messages_tokens,
    estimate_tokens,
)

# ---------- empty / boundary ----------


def test_empty_string_returns_zero():
    assert estimate_tokens("") == 0


def test_empty_string_works_for_every_provider():
    for prov in Provider:
        assert estimate_tokens("", provider=prov) == 0


def test_single_char_returns_at_least_one():
    # ceil(1/4) = 1, not zero. We never report 0 for non-empty input.
    assert estimate_tokens("a") == 1


def test_empty_messages_returns_zero():
    assert estimate_messages_tokens([]) == 0


# ---------- GENERIC matches char/4 ----------


def test_generic_matches_chars_over_four():
    text = "x" * 40  # 40 / 4 = 10 exactly
    assert estimate_tokens(text, provider=Provider.GENERIC) == 10


def test_generic_rounds_up():
    # 41 chars / 4 = 10.25 -> ceil -> 11
    assert estimate_tokens("x" * 41, provider=Provider.GENERIC) == 11


# ---------- per-provider determinism + multipliers ----------


def test_anthropic_returns_higher_than_openai_for_english():
    # Anthropic multiplier is 1.05, OpenAI is 1.0, so for the same English
    # text Anthropic should land >= OpenAI.
    text = "the quick brown fox jumps over the lazy dog " * 10
    a = estimate_tokens(text, provider=Provider.ANTHROPIC)
    o = estimate_tokens(text, provider=Provider.OPENAI)
    assert a >= o


def test_openai_matches_generic_for_english():
    text = "hello world this is a plain English sentence"
    assert estimate_tokens(text, provider=Provider.OPENAI) == estimate_tokens(
        text, provider=Provider.GENERIC
    )


def test_gemini_matches_generic_for_english():
    text = "hello world this is a plain English sentence"
    assert estimate_tokens(text, provider=Provider.GEMINI) == estimate_tokens(
        text, provider=Provider.GENERIC
    )


def test_each_provider_is_deterministic():
    text = "this is a stable input string for repeatability checks"
    for prov in Provider:
        a = estimate_tokens(text, provider=prov)
        b = estimate_tokens(text, provider=prov)
        assert a == b
        assert a > 0


def test_unknown_provider_string_falls_back_to_generic():
    text = "hello world"
    fallback = estimate_tokens(text, provider="not-a-real-provider")
    expected = estimate_tokens(text, provider=Provider.GENERIC)
    assert fallback == expected


def test_provider_accepts_string_value():
    # Provider enum values are lowercase strings, so passing the string
    # form should match passing the enum.
    text = "hello there friend"
    a = estimate_tokens(text, provider="anthropic")
    b = estimate_tokens(text, provider=Provider.ANTHROPIC)
    assert a == b


# ---------- code detection ----------


def test_code_input_uses_smaller_ratio():
    code = "def hello(): return {'a': 1, 'b': 2}; print(hello())"
    english = "this is a sentence without much punctuation at all today"
    # Code should report a 3.5 ratio; English should report 4.0.
    assert estimate_chars_to_tokens_ratio(code) == 3.5
    assert estimate_chars_to_tokens_ratio(english) == 4.0


def test_code_produces_more_tokens_than_english_of_same_length():
    code = "{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}{}"  # 20 chars, symbol-heavy
    english = "x" * 20
    c = estimate_tokens(code, provider=Provider.GENERIC)
    e = estimate_tokens(english, provider=Provider.GENERIC)
    # 20 / 3.5 = ~5.7 -> 6; 20 / 4 = 5 -> 5
    assert c > e


def test_non_ascii_heavy_input_uses_smaller_ratio():
    # All non-ASCII content -> code-ish ratio.
    cjk = "你好世界" * 10  # nihao shijie
    assert estimate_chars_to_tokens_ratio(cjk) == 3.5


def test_ratio_for_empty_returns_baseline():
    assert estimate_chars_to_tokens_ratio("") == 4.0


# ---------- messages overhead ----------


def test_messages_total_is_at_least_sum_of_per_message():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    total = estimate_messages_tokens(messages, provider=Provider.GENERIC)
    # Per-message rendering includes the role prefix, so we cannot compare
    # against bare-content estimates. But the total must be > the bare sum.
    bare_sum = sum(estimate_tokens(m["content"], provider=Provider.GENERIC) for m in messages)
    assert total > bare_sum


def test_messages_overhead_anthropic_uses_three_per_message():
    msg = {"role": "user", "content": "hi"}
    one = estimate_messages_tokens([msg], provider=Provider.ANTHROPIC)
    two = estimate_messages_tokens([msg, msg], provider=Provider.ANTHROPIC)
    # Doubling messages adds exactly per-message body + overhead (3).
    delta = two - one
    body = estimate_tokens("user: hi", provider=Provider.ANTHROPIC)
    assert delta == body + 3


def test_messages_overhead_openai_uses_four_per_message():
    msg = {"role": "user", "content": "hi"}
    one = estimate_messages_tokens([msg], provider=Provider.OPENAI)
    two = estimate_messages_tokens([msg, msg], provider=Provider.OPENAI)
    delta = two - one
    body = estimate_tokens("user: hi", provider=Provider.OPENAI)
    assert delta == body + 4


def test_messages_handles_non_string_content_gracefully():
    # Some callers pass content as a list of parts. We should not crash.
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    n = estimate_messages_tokens(messages, provider=Provider.GENERIC)
    assert n > 0


def test_messages_handles_missing_role():
    messages = [{"content": "hello"}]
    n = estimate_messages_tokens(messages, provider=Provider.GENERIC)
    # No crash, default role "user" assumed.
    assert n > 0


# ---------- Bedrock model routing ----------


def test_bedrock_claude_model_uses_anthropic_multiplier():
    text = "the quick brown fox jumps over the lazy dog"
    bedrock_claude = estimate_tokens(
        text,
        provider=Provider.BEDROCK,
        model="anthropic.claude-3-5-sonnet-20240620-v1:0",
    )
    anthropic = estimate_tokens(text, provider=Provider.ANTHROPIC)
    assert bedrock_claude == anthropic


def test_bedrock_non_claude_model_uses_openai_baseline():
    text = "the quick brown fox jumps over the lazy dog"
    bedrock_llama = estimate_tokens(
        text,
        provider=Provider.BEDROCK,
        model="meta.llama3-70b-instruct-v1:0",
    )
    openai = estimate_tokens(text, provider=Provider.OPENAI)
    assert bedrock_llama == openai


# ---------- method validation ----------


def test_unknown_method_raises_value_error():
    with pytest.raises(ValueError, match="unknown method"):
        estimate_tokens("hello", method="nonsense")


# ---------- tiktoken backend ----------


def _has_tiktoken() -> bool:
    try:
        import tiktoken  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _has_tiktoken(), reason="tiktoken not installed")
def test_tiktoken_backend_returns_real_count():
    # Real tiktoken counts should be small positive integers for short text.
    n = estimate_tokens("hello world", method="tiktoken", model="gpt-4")
    assert n > 0
    assert n < 10


@pytest.mark.skipif(not _has_tiktoken(), reason="tiktoken not installed")
def test_tiktoken_backend_falls_back_to_cl100k_for_unknown_model():
    # Unknown model id should not crash; we fall back to cl100k_base.
    n = estimate_tokens("hello", method="tiktoken", model="gpt-5.4")
    assert n > 0


def test_tiktoken_missing_raises_informative_import_error():
    # Force the import to fail even if tiktoken is installed locally.
    with (
        mock.patch.dict("sys.modules", {"tiktoken": None}),
        pytest.raises(ImportError, match="tiktoken"),
    ):
        estimate_tokens("hello", method="tiktoken", model="gpt-4")


# ---------- ratio sanity ----------


def test_ratio_round_trips_for_english():
    # For 100-char English input, expected ~25 tokens at 4 chars/token.
    text = "a " * 50  # 100 chars exactly
    n = estimate_tokens(text, provider=Provider.GENERIC)
    # ceil(100/4) = 25
    assert n == 25
    assert estimate_chars_to_tokens_ratio(text) == 4.0


def test_ratio_round_trips_for_code():
    # 70 chars of code-ish input -> ceil(70/3.5) = 20
    text = "def f(x): return x;" * 4  # length 76
    expected = math.ceil(len(text) / 3.5)
    assert estimate_tokens(text, provider=Provider.GENERIC) == expected
