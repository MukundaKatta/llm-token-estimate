"""Unit tests for the core char-heuristic API.

Run with the standard library only:

    python3 -m unittest discover -s tests
"""

import unittest

from llm_token_estimate import (
    TokenEstimate,
    count_tokens,
    estimate_tokens,
    count_message_tokens,
    estimate_message_tokens,
    fits_in_context,
    messages_fit_in_context,
    split_text,
)


class CountTokensTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(count_tokens(""), 0)

    def test_four_chars(self):
        self.assertEqual(count_tokens("test"), 1)

    def test_five_chars(self):
        # "hello" = 5 chars -> ceil(5/4) = 2
        self.assertEqual(count_tokens("hello"), 2)

    def test_eight_chars(self):
        self.assertEqual(count_tokens("abcdefgh"), 2)

    def test_nine_chars(self):
        self.assertEqual(count_tokens("abcdefghi"), 3)

    def test_long_divisible(self):
        self.assertEqual(count_tokens("a" * 400), 100)

    def test_long_not_divisible(self):
        self.assertEqual(count_tokens("a" * 401), 101)

    def test_model_param_ignored(self):
        self.assertEqual(
            count_tokens("hello", model="claude-sonnet-4-5"),
            count_tokens("hello"),
        )

    def test_returns_int(self):
        self.assertIsInstance(count_tokens("some text here"), int)

    def test_minimum_one_for_nonempty(self):
        self.assertEqual(count_tokens("x"), 1)

    def test_readme_example(self):
        # README advertises count_tokens("hello world") == 3
        self.assertEqual(count_tokens("hello world"), 3)


class EstimateTokensTests(unittest.TestCase):
    def test_returns_token_estimate(self):
        self.assertIsInstance(estimate_tokens("hello world"), TokenEstimate)

    def test_estimated_matches_count(self):
        text = "some longer text here for testing"
        self.assertEqual(estimate_tokens(text).estimated, count_tokens(text))

    def test_empty(self):
        self.assertEqual(estimate_tokens("").estimated, 0)

    def test_model_stored(self):
        self.assertEqual(
            estimate_tokens("hi", model="claude-sonnet-4-5").model,
            "claude-sonnet-4-5",
        )

    def test_no_model(self):
        self.assertIsNone(estimate_tokens("hi").model)

    def test_method(self):
        self.assertEqual(estimate_tokens("hi").method, "char_heuristic")

    def test_components(self):
        self.assertIn("text", estimate_tokens("test").components)

    def test_int_conversion(self):
        r = estimate_tokens("hello world")
        self.assertEqual(int(r), r.estimated)

    def test_fits_in(self):
        r = estimate_tokens("hi")  # 1 token
        self.assertTrue(r.fits_in(100))
        self.assertFalse(r.fits_in(0))

    def test_fits_in_with_overhead(self):
        r = estimate_tokens("hi")  # 1 token
        self.assertFalse(r.fits_in(50, overhead=50))

    def test_repr(self):
        rep = repr(TokenEstimate(estimated=10, model="claude"))
        self.assertIn("10", rep)
        self.assertIn("claude", rep)


class CountMessageTokensTests(unittest.TestCase):
    def test_empty_list(self):
        self.assertGreaterEqual(count_message_tokens([]), 1)

    def test_single_user(self):
        messages = [{"role": "user", "content": "hello"}]
        self.assertGreater(count_message_tokens(messages), count_tokens("hello"))

    def test_grows_with_content(self):
        short = [{"role": "user", "content": "hi"}]
        long = [{"role": "user", "content": "hi " * 100}]
        self.assertGreater(count_message_tokens(long), count_message_tokens(short))

    def test_with_system(self):
        msgs = [{"role": "user", "content": "hello"}]
        without = count_message_tokens(msgs)
        with_sys = count_message_tokens(msgs, system="You are a helper.")
        self.assertGreater(with_sys, without)

    def test_multi_turn(self):
        msgs = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response"},
            {"role": "user", "content": "follow up"},
        ]
        self.assertGreater(count_message_tokens(msgs), 0)

    def test_content_blocks(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"}]}]
        self.assertGreater(count_message_tokens(msgs), 0)

    def test_tool_use_block(self):
        msgs = [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "x", "name": "search", "input": {"query": "cats"}},
                ],
            }
        ]
        self.assertGreater(count_message_tokens(msgs), 0)

    def test_tool_result_block(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "x", "content": "found 10 results"},
                ],
            }
        ]
        self.assertGreater(count_message_tokens(msgs), 0)

    def test_thinking_block(self):
        msgs = [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "let me reason about this"}],
            }
        ]
        self.assertGreater(count_message_tokens(msgs), 0)

    def test_returns_int(self):
        self.assertIsInstance(count_message_tokens([]), int)


class EstimateMessageTokensTests(unittest.TestCase):
    def test_returns_token_estimate(self):
        r = estimate_message_tokens([{"role": "user", "content": "hi"}])
        self.assertIsInstance(r, TokenEstimate)

    def test_matches_count(self):
        msgs = [{"role": "user", "content": "hello"}]
        self.assertEqual(
            estimate_message_tokens(msgs).estimated,
            count_message_tokens(msgs),
        )

    def test_has_components(self):
        msgs = [{"role": "user", "content": "hello"}]
        self.assertGreater(len(estimate_message_tokens(msgs).components), 0)

    def test_system_component(self):
        msgs = [{"role": "user", "content": "hello"}]
        r = estimate_message_tokens(msgs, system="be helpful")
        self.assertIn("system", r.components)


class FitsInContextTests(unittest.TestCase):
    def test_short_text(self):
        self.assertTrue(fits_in_context("hello", 100))

    def test_too_long(self):
        self.assertFalse(fits_in_context("a" * 4000, 500))

    def test_exact(self):
        # "aaaa" -> 1 token
        self.assertTrue(fits_in_context("aaaa", 1))

    def test_with_overhead(self):
        self.assertFalse(fits_in_context("aaaa", 1, overhead=1))

    def test_empty_text(self):
        self.assertTrue(fits_in_context("", 0))

    def test_model_param(self):
        self.assertTrue(fits_in_context("hello", 100, model="claude-sonnet-4-5"))


class MessagesFitInContextTests(unittest.TestCase):
    def test_small(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertTrue(messages_fit_in_context(msgs, 1000))

    def test_too_large(self):
        msgs = [{"role": "user", "content": "a" * 400000}]
        self.assertFalse(messages_fit_in_context(msgs, 1000))

    def test_with_system(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertTrue(messages_fit_in_context(msgs, 1000, system="You are a helper."))

    def test_overhead(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertFalse(messages_fit_in_context(msgs, 5, overhead=100))


class SplitTextTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(split_text("", 100), [])

    def test_short_fits_in_one(self):
        result = split_text("hello world", 100)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], "hello world")

    def test_splits_long_text(self):
        chunks = split_text("a" * 400, 25)
        self.assertGreater(len(chunks), 1)

    def test_chunks_not_exceed_token_count(self):
        chunks = split_text("a" * 800, 50)
        for chunk in chunks:
            self.assertLessEqual(count_tokens(chunk), 50)

    def test_overlap(self):
        text = "a" * 400
        no_overlap = split_text(text, 50)
        overlap = split_text(text, 50, overlap_tokens=10)
        self.assertGreaterEqual(len(overlap), len(no_overlap))

    def test_invalid_max_tokens(self):
        with self.assertRaises(ValueError):
            split_text("hello", 0)

    def test_overlap_too_large(self):
        with self.assertRaises(ValueError):
            split_text("hello", 10, overlap_tokens=10)

    def test_reassembled_contains_all_content(self):
        text = "word " * 200
        chunks = split_text(text, 20)
        joined = "".join(chunks)
        self.assertGreaterEqual(len(joined), len(text))


if __name__ == "__main__":
    unittest.main()
