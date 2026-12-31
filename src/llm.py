"""Gemini LLM factory, retry/backoff helper, and token usage extractor."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_google_api_key, get_model_name, get_thinking_level

T = TypeVar("T")

_RATE_LIMIT_MARKERS = (
    "429",
    "resource_exhausted",
    "resourceexhausted",
    "rate limit",
    "quota",
    "too many requests",
    "503",
    "unavailable",
)


def is_retryable_error(exc: BaseException) -> bool:
    """Return True for transient rate-limit/503 errors worth retrying.

    Hard zero-quota errors (quota_limit_value == '0') will never succeed on retry.
    """
    message = str(exc).lower()
    if "'quota_limit_value': '0'" in message or '"quota_limit_value": "0"' in message:
        return False
    class_name = exc.__class__.__name__.lower()
    return any(marker in message or marker in class_name for marker in _RATE_LIMIT_MARKERS)


def invoke_with_retry(fn: Callable[[], T], max_attempts: int = 5) -> T:
    """Call an LLM operation with exponential backoff on rate-limit errors."""

    @retry(
        retry=retry_if_exception(is_retryable_error),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(max_attempts),
        reraise=True,
    )
    def _run() -> T:
        return fn()

    return _run()


def get_llm(model_name: str | None = None, thinking_level: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a ChatGoogleGenerativeAI client using MODEL_NAME and THINKING_LEVEL from .env.

    Note: gemini-4-hydrogen ignores temperature/top_p/top_k and uses thinking_config instead.
    """
    level = (thinking_level or get_thinking_level()).upper()
    return ChatGoogleGenerativeAI(
        model=model_name or get_model_name(),
        google_api_key=get_google_api_key(),
        thinking_config={"thinking_level": level},
    )


def extract_token_usage(message: Any) -> dict[str, int]:
    """Safely extract input/output/total token counts from a LangChain AIMessage."""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (input_tokens + output_tokens))
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def merge_token_usage(current: dict[str, int] | None, added: dict[str, int]) -> dict[str, int]:
    """Sum two token-usage dicts."""
    base = current or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    return {
        "input_tokens": base.get("input_tokens", 0) + added.get("input_tokens", 0),
        "output_tokens": base.get("output_tokens", 0) + added.get("output_tokens", 0),
        "total_tokens": base.get("total_tokens", 0) + added.get("total_tokens", 0),
    }
