import pytest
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


# ---------------------------------------------------------------------------
# count_tokens
# ---------------------------------------------------------------------------

def test_count_tokens_empty():
    assert count_tokens("") == 0

def test_count_tokens_short():
    # "hello" = 5 chars → ceil(5/4) = 2
    assert count_tokens("hello") == 2

def test_count_tokens_four_chars():
    assert count_tokens("test") == 1

def test_count_tokens_five_chars():
    assert count_tokens("hello") == 2

def test_count_tokens_eight_chars():
    assert count_tokens("abcdefgh") == 2

def test_count_tokens_nine_chars():
    assert count_tokens("abcdefghi") == 3

def test_count_tokens_long():
    text = "a" * 400
    assert count_tokens(text) == 100

def test_count_tokens_long_not_divisible():
    text = "a" * 401
    assert count_tokens(text) == 101

def test_count_tokens_model_param_ignored():
    # model param is reserved but doesn't change result
    assert count_tokens("hello", model="claude-sonnet-4-5") == count_tokens("hello")

def test_count_tokens_returns_int():
    result = count_tokens("some text here")
    assert isinstance(result, int)

def test_count_tokens_minimum_one_for_nonempty():
    # Single char → 1 token minimum
    assert count_tokens("x") == 1


# ---------------------------------------------------------------------------
# estimate_tokens
# ---------------------------------------------------------------------------

def test_estimate_tokens_returns_token_estimate():
    r = estimate_tokens("hello world")
    assert isinstance(r, TokenEstimate)

def test_estimate_tokens_estimated_matches_count():
    text = "some longer text here for testing"
    assert estimate_tokens(text).estimated == count_tokens(text)

def test_estimate_tokens_empty():
    r = estimate_tokens("")
    assert r.estimated == 0

def test_estimate_tokens_model_stored():
    r = estimate_tokens("hi", model="claude-sonnet-4-5")
    assert r.model == "claude-sonnet-4-5"

def test_estimate_tokens_no_model():
    r = estimate_tokens("hi")
    assert r.model is None

def test_estimate_tokens_method():
    r = estimate_tokens("hi")
    assert r.method == "char_heuristic"

def test_estimate_tokens_components():
    r = estimate_tokens("test")
    assert "text" in r.components

def test_token_estimate_int_conversion():
    r = estimate_tokens("hello world")
    assert int(r) == r.estimated

def test_token_estimate_fits_in():
    r = estimate_tokens("hi")  # 1 token
    assert r.fits_in(100)
    assert not r.fits_in(0)

def test_token_estimate_fits_in_with_overhead():
    r = estimate_tokens("hi")  # 1 token
    assert not r.fits_in(50, overhead=50)

def test_token_estimate_repr():
    r = TokenEstimate(estimated=10, model="claude")
    rep = repr(r)
    assert "10" in rep
    assert "claude" in rep


# ---------------------------------------------------------------------------
# count_message_tokens
# ---------------------------------------------------------------------------

def test_count_message_tokens_empty_list():
    # Just reply priming
    n = count_message_tokens([])
    assert n >= 1

def test_count_message_tokens_single_user():
    messages = [{"role": "user", "content": "hello"}]
    n = count_message_tokens(messages)
    assert n > count_tokens("hello")  # overhead adds more

def test_count_message_tokens_grows_with_content():
    short = [{"role": "user", "content": "hi"}]
    long = [{"role": "user", "content": "hi " * 100}]
    assert count_message_tokens(long) > count_message_tokens(short)

def test_count_message_tokens_with_system():
    msgs = [{"role": "user", "content": "hello"}]
    without = count_message_tokens(msgs)
    with_sys = count_message_tokens(msgs, system="You are a helper.")
    assert with_sys > without

def test_count_message_tokens_multi_turn():
    msgs = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "response"},
        {"role": "user", "content": "follow up"},
    ]
    n = count_message_tokens(msgs)
    assert n > 0

def test_count_message_tokens_content_blocks():
    msgs = [
        {"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
        ]}
    ]
    n = count_message_tokens(msgs)
    assert n > 0

def test_count_message_tokens_tool_use_block():
    msgs = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "x", "name": "search", "input": {"query": "cats"}},
        ]}
    ]
    n = count_message_tokens(msgs)
    assert n > 0

def test_count_message_tokens_tool_result_block():
    msgs = [
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "x", "content": "found 10 results"},
        ]}
    ]
    n = count_message_tokens(msgs)
    assert n > 0

def test_count_message_tokens_returns_int():
    assert isinstance(count_message_tokens([]), int)


# ---------------------------------------------------------------------------
# estimate_message_tokens
# ---------------------------------------------------------------------------

def test_estimate_message_tokens_returns_token_estimate():
    r = estimate_message_tokens([{"role": "user", "content": "hi"}])
    assert isinstance(r, TokenEstimate)

def test_estimate_message_tokens_matches_count():
    msgs = [{"role": "user", "content": "hello"}]
    assert estimate_message_tokens(msgs).estimated == count_message_tokens(msgs)

def test_estimate_message_tokens_has_components():
    msgs = [{"role": "user", "content": "hello"}]
    r = estimate_message_tokens(msgs)
    assert len(r.components) > 0

def test_estimate_message_tokens_system_component():
    msgs = [{"role": "user", "content": "hello"}]
    r = estimate_message_tokens(msgs, system="be helpful")
    assert "system" in r.components


# ---------------------------------------------------------------------------
# fits_in_context
# ---------------------------------------------------------------------------

def test_fits_in_context_short_text():
    assert fits_in_context("hello", 100)

def test_fits_in_context_too_long():
    text = "a" * 4000  # ~1000 tokens
    assert not fits_in_context(text, 500)

def test_fits_in_context_exact():
    # "aaaa" → 1 token
    assert fits_in_context("aaaa", 1)

def test_fits_in_context_with_overhead():
    # "aaaa" → 1 token, overhead 1 → needs 2, max 1 → False
    assert not fits_in_context("aaaa", 1, overhead=1)

def test_fits_in_context_empty_text():
    assert fits_in_context("", 0)

def test_fits_in_context_model_param():
    assert fits_in_context("hello", 100, model="claude-sonnet-4-5")


# ---------------------------------------------------------------------------
# messages_fit_in_context
# ---------------------------------------------------------------------------

def test_messages_fit_in_context_small():
    msgs = [{"role": "user", "content": "hi"}]
    assert messages_fit_in_context(msgs, 1000)

def test_messages_fit_in_context_too_large():
    msgs = [{"role": "user", "content": "a" * 400000}]
    assert not messages_fit_in_context(msgs, 1000)

def test_messages_fit_in_context_with_system():
    msgs = [{"role": "user", "content": "hi"}]
    assert messages_fit_in_context(msgs, 1000, system="You are a helper.")

def test_messages_fit_in_context_overhead():
    msgs = [{"role": "user", "content": "hi"}]
    assert not messages_fit_in_context(msgs, 5, overhead=100)


# ---------------------------------------------------------------------------
# split_text
# ---------------------------------------------------------------------------

def test_split_text_empty():
    assert split_text("", 100) == []

def test_split_text_short_fits_in_one():
    result = split_text("hello world", 100)
    assert len(result) == 1
    assert result[0] == "hello world"

def test_split_text_splits_long_text():
    text = "a" * 400  # 100 tokens worth
    chunks = split_text(text, 25)  # 25 tokens each
    assert len(chunks) > 1

def test_split_text_chunks_not_exceed_token_count():
    text = "a" * 800
    chunks = split_text(text, 50)
    for chunk in chunks:
        assert count_tokens(chunk) <= 50

def test_split_text_overlap():
    text = "a" * 400
    chunks_no_overlap = split_text(text, 50)
    chunks_overlap = split_text(text, 50, overlap_tokens=10)
    assert len(chunks_overlap) >= len(chunks_no_overlap)

def test_split_text_invalid_max_tokens():
    with pytest.raises(ValueError):
        split_text("hello", 0)

def test_split_text_overlap_too_large():
    with pytest.raises(ValueError):
        split_text("hello", 10, overlap_tokens=10)

def test_split_text_reassembled_contains_all_content():
    text = "word " * 200
    chunks = split_text(text, 20)
    joined = "".join(chunks)
    # All characters present (may have overlap duplication)
    assert len(joined) >= len(text)
