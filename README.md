# llm-token-estimate

Fast, **zero-dependency** heuristic token-count estimation for LLM context
windows. No `tiktoken`, no model downloads, no network calls — just a
character-based heuristic that is accurate enough to answer the question you
usually actually have: *"will this fit in the context window?"*

When you need exact OpenAI counts, an optional `tiktoken` backend is available
via the `[tiktoken]` extra.

## Why

Real tokenizers (BPE) are great but heavy: `tiktoken` pulls in a binary and a
vocabulary file, and provider tokenizers may require a network round-trip. For
a lot of agent/RAG plumbing you don't need the exact count — you need a cheap,
deterministic estimate to decide whether to truncate, chunk, or which model to
route to. BPE tokenizers spend roughly **4 characters per token** on English
prose (a little less on code/JSON or CJK text), and that is what this library
models.

The estimate is an approximation. Treat it as a guardrail, not as billing.

## Install

```bash
pip install llm-token-estimate

# optional: exact OpenAI counts via tiktoken
pip install "llm-token-estimate[tiktoken]"
```

## Quick start

```python
from llm_token_estimate import (
    count_tokens,
    count_message_tokens,
    fits_in_context,
)

count_tokens("hello world")          # 3

messages = [
    {"role": "user", "content": "Summarize this document."},
    {"role": "assistant", "content": "Sure — here is a summary..."},
]
count_message_tokens(messages, system="You are concise.")   # total incl. overhead

fits_in_context("a very long document...", max_tokens=200_000)   # True / False
```

### Chunking a document before embedding

```python
from llm_token_estimate import split_text

chunks = split_text(long_document, max_tokens=512, overlap_tokens=64)
for chunk in chunks:
    embed(chunk)   # each chunk is estimated to fit within 512 tokens
```

### Provider-aware estimates

```python
from llm_token_estimate import (
    Provider,
    estimate_tokens_for_provider,
    estimate_messages_tokens_for_provider,
)

estimate_tokens_for_provider("def f(): return {}", Provider.OPENAI)
estimate_tokens_for_provider("Bonjour le monde", "anthropic")  # string works too

# exact OpenAI counts (requires the [tiktoken] extra)
estimate_tokens_for_provider("hello", method="tiktoken", model="gpt-4o")
```

## API

### Core (char/4 heuristic)

| Function | Returns | Description |
| --- | --- | --- |
| `count_tokens(text, *, model=None)` | `int` | Estimated tokens for a string. |
| `estimate_tokens(text, *, model=None)` | `TokenEstimate` | Same, wrapped with metadata + component breakdown. |
| `count_message_tokens(messages, *, model=None, system=None)` | `int` | Total tokens for a chat message list, including per-message and reply-priming overhead. |
| `estimate_message_tokens(messages, *, model=None, system=None)` | `TokenEstimate` | Same, with a per-message component breakdown. |
| `fits_in_context(text, max_tokens, *, overhead=0, model=None)` | `bool` | Whether `text` (plus reserved `overhead`) fits in `max_tokens`. |
| `messages_fit_in_context(messages, max_tokens, *, system=None, overhead=0, model=None)` | `bool` | Whether a message list fits. |
| `split_text(text, max_tokens, *, overlap_tokens=0)` | `list[str]` | Split text into chunks that each fit within `max_tokens`, with optional overlap. |

`count_message_tokens` understands both plain-string content and
Anthropic/OpenAI **content-block lists** (`text`, `tool_use`, `tool_result`,
`thinking`).

### `TokenEstimate`

A dataclass returned by the `estimate_*` functions:

```python
TokenEstimate(estimated=42, model="claude-sonnet-4-5", method="char_heuristic",
              components={"text": 42})

est = estimate_tokens("hello world")
int(est)            # 3
est.estimated       # 3
est.fits_in(100)    # True
est.components      # {"text": 3}
```

### Provider-aware (`estimate.py`)

| Symbol | Description |
| --- | --- |
| `Provider` | Enum: `GENERIC`, `ANTHROPIC`, `OPENAI`, `GEMINI`, `BEDROCK`. Subclasses `str`, so a lowercase string works too. |
| `estimate_tokens_for_provider(text, provider=Provider.GENERIC, method="heuristic", model=None)` | Estimate with a code/CJK-aware ratio and a small per-provider multiplier. `method="tiktoken"` gives exact counts (requires the `[tiktoken]` extra). |
| `estimate_messages_tokens_for_provider(messages, provider=..., method=..., model=None)` | Sum of per-message estimates plus per-provider role-framing overhead. |
| `estimate_chars_to_tokens_ratio(text)` | The chars-per-token ratio the heuristic would pick (4.0 for English, 3.5 for code/symbol/CJK-heavy text). |

## How accurate is it?

The heuristic targets *ballpark* accuracy. For typical English prose it lands
within roughly ±10–15% of a real BPE tokenizer. Code, JSON, and CJK text are
detected and given a lower chars-per-token ratio. If you need exact numbers
(e.g. for cost accounting), use `method="tiktoken"` for OpenAI models or the
provider's own tokenizer.

## Development

The library and tests use **only the Python standard library**.

```bash
python -m unittest discover -s tests -v
python -m py_compile $(git ls-files '*.py')
```

CI runs the same on Python 3.10–3.13 (see `.github/workflows/ci.yml`).

## License

MIT — see [LICENSE](LICENSE).
