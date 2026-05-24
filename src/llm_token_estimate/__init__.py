"""llm-token-estimate - fast heuristic LLM token-count estimator.

Default backend is a zero-dependency character-based heuristic with
per-provider tweaks. Optional `tiktoken` backend gives exact OpenAI
counts if the user installs the `[tiktoken]` extra.

    from llm_token_estimate import estimate_tokens, Provider

    n = estimate_tokens("hello world")
    n = estimate_tokens("hello", provider=Provider.ANTHROPIC)
    n = estimate_tokens("hello", method="tiktoken", model="gpt-5.4")

For structured messages lists, use `estimate_messages_tokens`, which
adds a small per-message overhead for role tagging:

    from llm_token_estimate import estimate_messages_tokens

    n = estimate_messages_tokens([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ], provider=Provider.ANTHROPIC)

This is an estimate. For billing-accurate counts, use the provider's
own tokenizer or response usage metadata.
"""

from llm_token_estimate.estimate import (
    Provider,
    estimate_chars_to_tokens_ratio,
    estimate_messages_tokens,
    estimate_tokens,
)

__version__ = "0.1.0"

__all__ = [
    "Provider",
    "__version__",
    "estimate_chars_to_tokens_ratio",
    "estimate_messages_tokens",
    "estimate_tokens",
]
