"""llm-token-estimate — fast, dependency-free LLM token count estimation.

Two complementary APIs are exported:

* The :mod:`~llm_token_estimate.core` API (``count_tokens``,
  ``count_message_tokens``, ``fits_in_context``, ``split_text`` …) — a simple
  ``chars / 4`` heuristic that is fast and good enough for context-limit
  checks.
* The provider-aware API from :mod:`~llm_token_estimate.estimate`
  (:class:`Provider`, :func:`estimate_tokens_for_provider`,
  :func:`estimate_messages_tokens_for_provider`,
  :func:`estimate_chars_to_tokens_ratio`) — adjusts the ratio for code/CJK
  text and applies small per-provider multipliers, with an optional exact
  ``tiktoken`` backend.

Nothing here makes a network call or requires a third-party package (the
``tiktoken`` backend is opt-in via the ``[tiktoken]`` extra).
"""

from .core import (
    TokenEstimate,
    count_tokens,
    estimate_tokens,
    count_message_tokens,
    estimate_message_tokens,
    fits_in_context,
    messages_fit_in_context,
    split_text,
)
from .estimate import (
    Provider,
    estimate_chars_to_tokens_ratio,
)
from .estimate import estimate_tokens as estimate_tokens_for_provider
from .estimate import (
    estimate_messages_tokens as estimate_messages_tokens_for_provider,
)

__version__ = "0.1.0"

__all__ = [
    "TokenEstimate",
    "count_tokens",
    "estimate_tokens",
    "count_message_tokens",
    "estimate_message_tokens",
    "fits_in_context",
    "messages_fit_in_context",
    "split_text",
    # Provider-aware API (from estimate.py)
    "Provider",
    "estimate_tokens_for_provider",
    "estimate_messages_tokens_for_provider",
    "estimate_chars_to_tokens_ratio",
    "__version__",
]
