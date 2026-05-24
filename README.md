# llm-token-estimate

[![PyPI](https://img.shields.io/pypi/v/llm-token-estimate.svg)](https://pypi.org/project/llm-token-estimate/)
[![Python](https://img.shields.io/pypi/pyversions/llm-token-estimate.svg)](https://pypi.org/project/llm-token-estimate/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Fast heuristic token count estimator for LLM prompts.**

When you need to know "roughly how many tokens is this prompt" without paying
for a tiktoken install or a network call, this library gives you a fast
character-based estimate with per-provider tweaks. Optional `tiktoken` backend
if you want exact OpenAI counts and have it installed.

Zero required runtime dependencies.

## Install

```bash
pip install llm-token-estimate
```

Optional tiktoken backend:

```bash
pip install "llm-token-estimate[tiktoken]"
```

## Use

```python
from llm_token_estimate import estimate_tokens, Provider

# Default heuristic, char/4 baseline
n = estimate_tokens("hello world this is a test")
# n is an approximate int
```

Per-provider tweaks (Anthropic BPE tends to give slightly more tokens for
English, Gemini and OpenAI sit near char/4):

```python
n = estimate_tokens("def hello(): return 42", provider=Provider.ANTHROPIC)
n = estimate_tokens("hello", provider=Provider.OPENAI)
n = estimate_tokens("hello", provider=Provider.GEMINI)
```

Bedrock takes a `model` hint so Anthropic-on-Bedrock and Llama-on-Bedrock both
land on a sane estimate:

```python
n = estimate_tokens(
    "hello",
    provider=Provider.BEDROCK,
    model="anthropic.claude-3-5-sonnet-20240620-v1:0",
)
```

Exact counts via `tiktoken` (only if installed, raises `ImportError` otherwise):

```python
n = estimate_tokens("hello", method="tiktoken", model="gpt-5.4")
```

Structured messages list (sums per-message and adds a small per-message
overhead for role tagging):

```python
from llm_token_estimate import estimate_messages_tokens, Provider

n = estimate_messages_tokens(
    [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ],
    provider=Provider.ANTHROPIC,
)
```

Tuning knob, returns the chars-per-token ratio that the heuristic used:

```python
from llm_token_estimate import estimate_chars_to_tokens_ratio

ratio = estimate_chars_to_tokens_ratio("def hello(): return 42")
# 3.5 for code-ish input, 4.0 for plain English
```

## Notes

This is an **estimate**. For billing-accurate counts, use `tiktoken` directly
(OpenAI), call the provider SDK's token-count endpoint, or count tokens from
the response usage metadata. The heuristic is good enough for prompt sizing,
truncation thresholds, cost previews, and "do I fit in the context window"
checks. It is not good enough for billing reconciliation.

The "code-ish" detector flips to a chars/3.5 ratio when the input has many
braces, parens, semicolons, or colons. That covers source code and JSON
payloads, where BPE tokenizers spend more tokens per character.

## Siblings

This sits next to a small family of zero-dep agent helpers:

- [`agentfit`](https://pypi.org/project/agentfit/) - truncate messages to a
  token cap (now you can give it a free token count)
- [`llm-cost-cap`](https://pypi.org/project/llm-cost-cap/) - cost preview
  before the call (now it can preview tokens without `tiktoken`)
- [`llm-prompt-compress`](https://pypi.org/project/llm-prompt-compress/) -
  rewrite prompts smaller (now it can verify the saving)

## License

MIT
