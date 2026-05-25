# llm-token-estimate

Fast heuristic token counter — no model files or API calls required.

```python
from llm_token_estimate import estimate, estimate_messages, TokenBudget

n = estimate("Hello, world!")                   # ~3
n = estimate_messages(messages)                 # with overhead per message

# budget tracking
budget = TokenBudget(max_tokens=4096)
budget.add("Some system prompt...")
if budget.would_exceed(user_message):
    trim_context()
print(budget.remaining)
```

Auto-detects code and CJK content for better accuracy. Zero dependencies.
