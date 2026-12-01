"""Tenacity retry policy for LLM API calls."""

from __future__ import annotations

import logging

from openai import APIError, RateLimitError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from weakagent.utils.exceptions import TokenLimitExceeded
from weakagent.utils.logger import get_logger

try:
    from openai import APIConnectionError, APITimeoutError
except ImportError:  # pragma: no cover - older SDK stubs
    APIConnectionError = APITimeoutError = ()  # type: ignore[misc, assignment]

logger = get_logger(__name__)

# Provider occasionally returns an empty stream/completion; retry these only.
_EMPTY_LLM_RESPONSE_MARKERS = (
    "Empty response from streaming LLM",
    "Empty or invalid response from LLM",
    "Empty response from streaming tool LLM",
)


def should_retry_llm_call(exc: BaseException) -> bool:
    """Return True only for transient failures (429, 5xx, connection/timeout, empty LLM).

    Client errors such as 400 Bad Request are not retried — the request will not
    succeed on repeat without changing inputs.
    """
    if isinstance(exc, TokenLimitExceeded):
        return False
    if isinstance(exc, ValueError):
        msg = str(exc)
        return any(marker in msg for marker in _EMPTY_LLM_RESPONSE_MARKERS)
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIError):
        code = getattr(exc, "status_code", None)
        if code == 429:
            return True
        if code is not None and code >= 500:
            return True
        return False
    if APIConnectionError and isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    return False


# Keep retries short: transient blips get one quick retry, then fail fast so the
# agent can terminate instead of hanging on a dead API.
LLM_API_RETRY = retry(
    wait=wait_random_exponential(min=1, max=8),
    stop=stop_after_attempt(2),
    retry=retry_if_exception(should_retry_llm_call),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
