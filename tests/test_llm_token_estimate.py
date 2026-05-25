"""Tests for llm-token-estimate."""
import pytest
from llm_token_estimate import estimate, estimate_messages, TokenBudget, chars_for_tokens


def test_estimate_basic():
    text = "Hello, world!"
    tokens = estimate(text)
    assert isinstance(tokens, int)
    assert tokens >= 1


def test_estimate_empty():
    assert estimate("") == 0


def test_estimate_longer_more_tokens():
    short = estimate("Hi")
    long = estimate("This is a much longer sentence with many more words and characters in it.")
    assert long > short


def test_estimate_custom_ratio():
    text = "Hello world"
    t1 = estimate(text, chars_per_token=2.0)
    t2 = estimate(text, chars_per_token=4.0)
    assert t1 >= t2  # smaller ratio → more tokens


def test_estimate_no_auto_detect():
    text = "Hello"
    tokens = estimate(text, auto_detect=False)
    assert tokens >= 1


def test_estimate_messages_basic():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    total = estimate_messages(messages)
    assert total > 0


def test_estimate_messages_overhead():
    messages = [{"role": "user", "content": "Hi"}]
    no_overhead = estimate_messages(messages, overhead_per_message=0)
    with_overhead = estimate_messages(messages, overhead_per_message=4)
    assert with_overhead > no_overhead


def test_estimate_messages_empty():
    assert estimate_messages([]) == 0


def test_estimate_messages_multipart():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello there"}]}
    ]
    total = estimate_messages(messages)
    assert total > 0


def test_token_budget_add():
    budget = TokenBudget(max_tokens=100)
    used = budget.add("Hello world this is a test sentence for token counting.")
    assert used > 0
    assert budget.used == used


def test_token_budget_remaining():
    budget = TokenBudget(max_tokens=100)
    budget.add("hello")
    assert budget.remaining < 100
    assert budget.remaining >= 0


def test_token_budget_would_exceed():
    budget = TokenBudget(max_tokens=5)
    budget.used = 4
    assert budget.would_exceed("a" * 100) is True
    assert budget.would_exceed("x") is False


def test_token_budget_fraction_used():
    budget = TokenBudget(max_tokens=100)
    budget.used = 50
    assert budget.fraction_used == pytest.approx(0.5)


def test_token_budget_reset():
    budget = TokenBudget(max_tokens=100)
    budget.used = 50
    budget.reset()
    assert budget.used == 0


def test_chars_for_tokens():
    chars = chars_for_tokens(10)
    assert chars == 40  # 10 * 4.0


def test_chars_for_tokens_custom_ratio():
    chars = chars_for_tokens(10, chars_per_token=3.0)
    assert chars == 30


def test_estimate_min_one_for_nonempty():
    # Even a single character should estimate at least 1 token
    assert estimate("x") >= 1
