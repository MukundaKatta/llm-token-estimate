# llm-token-estimate

Fast heuristic token count estimation. No tiktoken. No dependencies.

```python
from llm_token_estimate import count_tokens, count_message_tokens, fits_in_context

count_tokens("hello world")          # 3
count_message_tokens(messages)       # total with overhead
fits_in_context(text, 200_000)       # True / False
```

## Install

```bash
pip install llm-token-estimate
```
