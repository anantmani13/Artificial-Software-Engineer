"""Gemini LLM factory with automatic model fallback, retry/backoff, and token tracking."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import (
    get_fallback_models,
    get_google_api_key,
    get_groq_api_key,
    get_groq_model,
    get_model_name,
    get_thinking_level,
)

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
    "timeout",
    "timed out",
    "deadline",
)

_EXHAUSTED_MARKERS = (
    "'quota_limit_value': '0'",
    '"quota_limit_value": "0"',
    "generaterequestsperday",
    "per day limit",
    "requests per day",
    "daily limit",
    "not_found",
    "404 not_found",
    "no longer available",
)

# Remember models that hit daily/zero quota during this process so we skip them immediately.
_EXHAUSTED_MODELS: set[str] = set()


def is_quota_exhausted_error(exc: BaseException) -> bool:
    """Return True when a model hit a daily or zero quota limit (retrying same model won't help)."""
    message = str(exc).lower()
    return any(marker in message for marker in _EXHAUSTED_MARKERS)


def is_retryable_error(exc: BaseException) -> bool:
    """Return True for transient rate-limit/503 errors worth retrying on the same model."""
    if is_quota_exhausted_error(exc):
        return False
    message = str(exc).lower()
    class_name = exc.__class__.__name__.lower()
    return any(marker in message or marker in class_name for marker in _RATE_LIMIT_MARKERS)


def invoke_with_retry(fn: Callable[[], T], max_attempts: int = 4) -> T:
    """Call an LLM operation with exponential backoff on transient rate-limit errors."""

    @retry(
        retry=retry_if_exception(is_retryable_error),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(max_attempts),
        reraise=True,
    )
    def _run() -> T:
        return fn()

    return _run()


def _create_chat_model(model_name: str, thinking_level: str) -> ChatGoogleGenerativeAI:
    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": get_google_api_key(),
        "timeout": 40,
        "max_retries": 1,
    }
    if "gemini-4" in model_name.lower():
        kwargs["thinking_config"] = {"thinking_level": thinking_level}
    return ChatGoogleGenerativeAI(**kwargs)


def _model_candidates(primary: str) -> list[str]:
    ordered = [primary] + get_fallback_models()
    seen: set[str] = set()
    unique: list[str] = []
    for name in ordered:
        if name and name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


class FallbackGeminiLLM:
    """Transparent proxy that falls back across Gemini models on quota exhaustion."""

    def __init__(
        self,
        models: list[str],
        thinking_level: str,
        factory: Callable[[str, str], Any] | None = None,
    ) -> None:
        self.models = models
        self.thinking_level = thinking_level
        self._factory = factory or _create_chat_model

    def _run_with_fallback(self, call: Callable[[Any], Any]) -> Any:
        available = [m for m in self.models if m not in _EXHAUSTED_MODELS]
        if not available:
            # All cached models were exhausted; clear cache once so callers can retry later.
            _EXHAUSTED_MODELS.clear()
            available = list(self.models)

        last_exc: BaseException | None = None
        for idx, model_name in enumerate(available):
            try:
                client = self._factory(model_name, self.thinking_level)
                return call(client)
            except Exception as exc:
                last_exc = exc
                if is_quota_exhausted_error(exc) or (
                    is_retryable_error(exc) and idx < len(available) - 1
                ):
                    _EXHAUSTED_MODELS.add(model_name)
                    if idx < len(available) - 1:
                        next_model = available[idx + 1]
                        print(f"  [llm] '{model_name}' quota/rate-limited; switching to '{next_model}'", flush=True)
                        continue
                raise

        if get_groq_api_key():
            try:
                print(f"  [llm] All Gemini models unavailable; falling back to Groq '{get_groq_model()}'", flush=True)
                return call(_create_groq_model(get_groq_model(), ""))
            except Exception as groq_exc:
                last_exc = groq_exc

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No LLM models configured.")

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self._run_with_fallback(lambda client: client.invoke(*args, **kwargs))

    def with_structured_output(self, *so_args: Any, **so_kwargs: Any) -> _StructuredFallbackProxy:
        return _StructuredFallbackProxy(self, so_args, so_kwargs)


class _StructuredFallbackProxy:
    def __init__(
        self,
        parent: FallbackGeminiLLM,
        so_args: tuple[Any, ...],
        so_kwargs: dict[str, Any],
    ) -> None:
        self._parent = parent
        self._so_args = so_args
        self._so_kwargs = so_kwargs

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self._parent._run_with_fallback(
            lambda client: client.with_structured_output(*self._so_args, **self._so_kwargs).invoke(
                *args, **kwargs
            )
        )


def get_llm(model_name: str | None = None, thinking_level: str | None = None) -> FallbackGeminiLLM:
    """Create a Gemini client with automatic fallback across FALLBACK_MODELS."""
    primary = model_name or get_model_name()
    level = (thinking_level or get_thinking_level()).upper()
    return FallbackGeminiLLM(models=_model_candidates(primary), thinking_level=level)


def _create_groq_model(model_name: str, _thinking_level: str) -> Any:
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model_name,
        api_key=get_groq_api_key(),
        timeout=30,
        max_retries=1,
    )


def get_fast_llm() -> Any:
    """Hybrid fast client: Groq (0.9s) when configured, with automatic fallback to Gemini 4."""
    if get_groq_api_key():
        try:
            import langchain_groq  # noqa: F401

            return _HybridFastLLM(groq_model=get_groq_model())
        except ImportError:
            pass
    return get_llm()


class _HybridFastLLM:
    """Tries Groq first for speed, falls back transparently to Gemini 4 on any error."""

    def __init__(self, groq_model: str) -> None:
        self.groq_model = groq_model

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return _create_groq_model(self.groq_model, "").invoke(*args, **kwargs)
        except Exception as exc:
            print(f"  [llm] Groq '{self.groq_model}' failed ({exc.__class__.__name__}); falling back to Gemini", flush=True)
            return get_llm().invoke(*args, **kwargs)

    def with_structured_output(self, *so_args: Any, **so_kwargs: Any) -> _HybridStructuredProxy:
        return _HybridStructuredProxy(self.groq_model, so_args, so_kwargs)


class _HybridStructuredProxy:
    def __init__(self, groq_model: str, so_args: tuple[Any, ...], so_kwargs: dict[str, Any]) -> None:
        self.groq_model = groq_model
        self._so_args = so_args
        self._so_kwargs = so_kwargs

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        try:
            client = _create_groq_model(self.groq_model, "")
            return client.with_structured_output(*self._so_args, **self._so_kwargs).invoke(
                *args, **kwargs
            )
        except Exception as exc:
            print(f"  [llm] Groq structured '{self.groq_model}' failed ({exc.__class__.__name__}); falling back to Gemini", flush=True)
            return get_llm().with_structured_output(*self._so_args, **self._so_kwargs).invoke(
                *args, **kwargs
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
