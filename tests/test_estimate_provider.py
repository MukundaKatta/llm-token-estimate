"""Unit tests for the provider-aware estimation API (estimate.py).

Run with the standard library only:

    python3 -m unittest discover -s tests
"""

import unittest

from llm_token_estimate import (
    Provider,
    estimate_tokens_for_provider,
    estimate_messages_tokens_for_provider,
    estimate_chars_to_tokens_ratio,
)
from llm_token_estimate import estimate as estimate_mod


class ProviderEnumTests(unittest.TestCase):
    def test_is_str_enum(self):
        # Provider subclasses str, so the value compares equal to the string.
        self.assertEqual(Provider.ANTHROPIC, "anthropic")

    def test_known_members(self):
        names = {p.value for p in Provider}
        self.assertEqual(
            names,
            {"generic", "anthropic", "openai", "gemini", "bedrock"},
        )


class EstimateTokensForProviderTests(unittest.TestCase):
    def test_empty_is_zero(self):
        self.assertEqual(estimate_tokens_for_provider(""), 0)

    def test_nonempty_at_least_one(self):
        self.assertGreaterEqual(estimate_tokens_for_provider("a"), 1)

    def test_accepts_string_provider(self):
        self.assertEqual(
            estimate_tokens_for_provider("hello world", "anthropic"),
            estimate_tokens_for_provider("hello world", Provider.ANTHROPIC),
        )

    def test_unknown_provider_falls_back_to_generic(self):
        self.assertEqual(
            estimate_tokens_for_provider("hello world", "not-a-real-provider"),
            estimate_tokens_for_provider("hello world", Provider.GENERIC),
        )

    def test_anthropic_multiplier_at_least_generic(self):
        text = "the quick brown fox jumps over the lazy dog " * 5
        self.assertGreaterEqual(
            estimate_tokens_for_provider(text, Provider.ANTHROPIC),
            estimate_tokens_for_provider(text, Provider.GENERIC),
        )

    def test_grows_with_length(self):
        short = estimate_tokens_for_provider("hi")
        long = estimate_tokens_for_provider("hi " * 100)
        self.assertGreater(long, short)

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            estimate_tokens_for_provider("hello", method="bogus")

    def test_tiktoken_method_without_dep_raises_importerror(self):
        # tiktoken is not installed in this environment.
        try:
            import tiktoken  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError):
                estimate_tokens_for_provider("hello", method="tiktoken")
        else:
            self.skipTest("tiktoken is installed; skipping ImportError check")

    def test_bedrock_routes_anthropic_model(self):
        text = "the quick brown fox jumps over the lazy dog " * 5
        anthropic_via_bedrock = estimate_tokens_for_provider(
            text, Provider.BEDROCK, model="anthropic.claude-3-sonnet"
        )
        generic_via_bedrock = estimate_tokens_for_provider(
            text, Provider.BEDROCK, model="meta.llama3"
        )
        self.assertGreaterEqual(anthropic_via_bedrock, generic_via_bedrock)


class RatioTests(unittest.TestCase):
    def test_empty_default(self):
        self.assertEqual(estimate_chars_to_tokens_ratio(""), 4.0)

    def test_plain_english_baseline(self):
        self.assertEqual(
            estimate_chars_to_tokens_ratio("the quick brown fox jumps over"),
            4.0,
        )

    def test_code_is_lower_ratio(self):
        code = "def f(x): return {a: b for a in x};"
        self.assertEqual(estimate_chars_to_tokens_ratio(code), 3.5)

    def test_cjk_is_lower_ratio(self):
        self.assertEqual(estimate_chars_to_tokens_ratio("你好世界这是一个测试"), 3.5)


class MessagesForProviderTests(unittest.TestCase):
    def test_empty_is_zero(self):
        self.assertEqual(estimate_messages_tokens_for_provider([]), 0)

    def test_single_message_positive(self):
        msgs = [{"role": "user", "content": "hello there"}]
        self.assertGreater(estimate_messages_tokens_for_provider(msgs), 0)

    def test_overhead_added_per_message(self):
        one = [{"role": "user", "content": "hello"}]
        two = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hello"},
        ]
        # Two identical-bodied messages cost strictly more than one.
        self.assertGreater(
            estimate_messages_tokens_for_provider(two),
            estimate_messages_tokens_for_provider(one),
        )

    def test_openai_overhead_higher_than_anthropic(self):
        msgs = [{"role": "user", "content": "x"}]
        openai = estimate_messages_tokens_for_provider(msgs, Provider.OPENAI)
        anthropic = estimate_messages_tokens_for_provider(msgs, Provider.ANTHROPIC)
        self.assertGreaterEqual(openai, anthropic)

    def test_non_string_content_does_not_crash(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        # Should stringify defensively rather than raise.
        self.assertGreater(estimate_messages_tokens_for_provider(msgs), 0)


class InternalCoercionTests(unittest.TestCase):
    def test_coerce_non_string_non_enum(self):
        # Defensive path: passing something that is neither str nor Provider.
        self.assertIs(estimate_mod._coerce_provider(123), Provider.GENERIC)


if __name__ == "__main__":
    unittest.main()
