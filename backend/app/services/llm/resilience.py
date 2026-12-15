"""Provider-specific circuit breaker, bounded retry with jitter, and daily budget guard."""

import asyncio
import random
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import structlog
from fastapi import status
from langchain_core.messages import BaseMessage
from redis.asyncio import Redis

from app.core.config import Settings
from app.core.metrics import record_provider_call, record_provider_error
from app.core.rate_limit import check_provider_daily_budget
from app.models.conversation import LLMProviderId
from app.models.message import TokenUsage
from app.services.llm.base import LLMProvider, LLMStreamChunk
from app.services.llm.errors import NormalizedLLMError, normalize_provider_exception

logger = structlog.get_logger("app.services.llm.resilience")

_NON_RETRYABLE_CODES = frozenset(
    {
        "PROVIDER_AUTHENTICATION_FAILED",
        "PROVIDER_NOT_CONFIGURED",
        "GENERATION_CANCELLED",
        "DAILY_QUOTA_EXCEEDED",
        "PROVIDER_MALFORMED_RESPONSE",
        "MODEL_UNAVAILABLE",
    }
)
_BREAKER_FAILURE_CODES = frozenset(
    {
        "PROVIDER_RATE_LIMITED",
        "PROVIDER_TIMEOUT",
        "PROVIDER_UNAVAILABLE",
    }
)


@dataclass
class _BreakerState:
    consecutive_failures: int = 0
    open_until: float = 0.0


class ProviderCircuitBreaker:
    """In-process, provider-scoped circuit breaker (never switches providers)."""

    def __init__(self, *, threshold: int, cooldown_seconds: int) -> None:
        self._threshold = max(1, threshold)
        self._cooldown = max(1, cooldown_seconds)
        self._lock = threading.Lock()
        self._states: dict[str, _BreakerState] = {}

    def check_available(self, provider_id: str, provider_name: str) -> None:
        now = time.monotonic()
        with self._lock:
            state = self._states.get(provider_id)
            if state is not None and state.open_until > now:
                remaining = max(1, int(state.open_until - now))
                raise NormalizedLLMError(
                    code="PROVIDER_UNAVAILABLE",
                    message=(
                        f"{provider_name} is temporarily cooling down after repeated errors. "
                        f"Try again in {remaining}s or switch models."
                    ),
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    retry_after_seconds=remaining,
                    retryable=False,
                )

    def record_success(self, provider_id: str) -> None:
        with self._lock:
            self._states[provider_id] = _BreakerState()

    def record_failure(self, provider_id: str, error: NormalizedLLMError) -> None:
        if error.code not in _BREAKER_FAILURE_CODES:
            return
        now = time.monotonic()
        with self._lock:
            state = self._states.setdefault(provider_id, _BreakerState())
            state.consecutive_failures += 1
            if state.consecutive_failures >= self._threshold:
                cooldown = (
                    min(max(self._cooldown, error.retry_after_seconds or self._cooldown), 300)
                    if error.retry_after_seconds
                    else self._cooldown
                )
                state.open_until = now + cooldown
                logger.warning(
                    "provider_circuit_opened",
                    provider=provider_id,
                    consecutive_failures=state.consecutive_failures,
                    cooldown_seconds=cooldown,
                    error_code=error.code,
                )

    def reset(self) -> None:
        with self._lock:
            self._states.clear()


_GLOBAL_BREAKER = ProviderCircuitBreaker(threshold=5, cooldown_seconds=30)


def reset_provider_circuit_breakers() -> None:
    """Reset all provider circuit breakers (intended for test isolation)."""
    _GLOBAL_BREAKER.reset()


def _error_result_label(code: str) -> str:
    if code == "PROVIDER_RATE_LIMITED":
        return "rate_limited"
    if code == "PROVIDER_TIMEOUT":
        return "timeout"
    if code == "PROVIDER_AUTHENTICATION_FAILED":
        return "auth_failed"
    if code == "PROVIDER_MALFORMED_RESPONSE":
        return "malformed"
    if code == "GENERATION_CANCELLED":
        return "cancelled"
    if code == "DAILY_QUOTA_EXCEEDED":
        return "budget_exceeded"
    return "unavailable"


def _compute_backoff_delay(
    *,
    attempt: int,
    base_delay: float,
    max_delay: float,
    retry_after_seconds: int | None,
) -> float | None:
    """Return bounded delay in seconds, or None if Retry-After exceeds max_delay."""
    if retry_after_seconds is not None:
        if retry_after_seconds > max_delay:
            return None
        return float(retry_after_seconds)
    exp = float(min(max_delay, base_delay * (2 ** (attempt - 1))))
    return float(min(max_delay, exp * random.uniform(0.75, 1.25)))


class ResilientLLMProvider(LLMProvider):
    """Wraps a concrete LLMProvider with budget, circuit breaker, bounded retry, and metrics."""

    def __init__(
        self,
        *,
        inner: LLMProvider,
        settings: Settings,
        redis: Redis | None = None,
        breaker: ProviderCircuitBreaker | None = None,
    ) -> None:
        self._inner = inner
        self._settings = settings
        self._redis = redis
        self._breaker = breaker or _GLOBAL_BREAKER

    @property
    def provider_id(self) -> LLMProviderId:
        return self._inner.provider_id

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def display_name(self) -> str:
        return self._inner.display_name

    @property
    def is_configured(self) -> bool:
        return self._inner.is_configured

    async def _enforce_pre_call_guards(self, operation: str) -> None:
        self._breaker.check_available(self.provider_id, self.provider_name)
        if self._settings.RATE_LIMIT_ENABLED:
            budget_res = await check_provider_daily_budget(
                redis=self._redis,
                provider=self.provider_id,
                settings=self._settings,
            )
            if not budget_res.allowed:
                record_provider_call(self.provider_id, operation, "budget_exceeded")
                record_provider_error(self.provider_id, "DAILY_QUOTA_EXCEEDED")
                raise NormalizedLLMError(
                    code="DAILY_QUOTA_EXCEEDED",
                    message=(
                        f"Daily demo budget for {self.provider_name} has been reached. "
                        "Please try again tomorrow or switch models."
                    ),
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    retry_after_seconds=budget_res.retry_after_seconds,
                    retryable=False,
                )

    async def complete_chat(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int | None = None,
    ) -> tuple[str, TokenUsage | None]:
        await self._enforce_pre_call_guards("complete")
        max_attempts = self._settings.LLM_RETRY_MAX_ATTEMPTS
        last_err: NormalizedLLMError | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                result = await self._inner.complete_chat(messages, max_tokens=max_tokens)
                self._breaker.record_success(self.provider_id)
                record_provider_call(self.provider_id, "complete", "ok")
                return result
            except asyncio.CancelledError:
                record_provider_call(self.provider_id, "complete", "cancelled")
                raise
            except Exception as exc:
                err = normalize_provider_exception(exc, provider_name=self.provider_name)
                last_err = err
                self._breaker.record_failure(self.provider_id, err)
                record_provider_call(self.provider_id, "complete", _error_result_label(err.code))
                record_provider_error(self.provider_id, err.code)
                if err.code in _NON_RETRYABLE_CODES or attempt >= max_attempts:
                    raise err from exc
                delay = _compute_backoff_delay(
                    attempt=attempt,
                    base_delay=self._settings.LLM_RETRY_BASE_DELAY_SECONDS,
                    max_delay=self._settings.LLM_RETRY_MAX_DELAY_SECONDS,
                    retry_after_seconds=err.retry_after_seconds,
                )
                if delay is None:
                    raise err from exc
                logger.warning(
                    "llm_retry_scheduled",
                    provider=self.provider_id,
                    operation="complete",
                    attempt=attempt,
                    delay_seconds=round(delay, 2),
                    error_code=err.code,
                )
                await asyncio.sleep(delay)
        assert last_err is not None
        raise last_err

    async def stream_chat(
        self,
        messages: list[BaseMessage],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        await self._enforce_pre_call_guards("generate")
        max_attempts = self._settings.LLM_RETRY_MAX_ATTEMPTS
        for attempt in range(1, max_attempts + 1):
            emitted_any = False
            try:
                async for chunk in self._inner.stream_chat(messages, cancel_event=cancel_event):
                    if chunk.text_delta:
                        emitted_any = True
                    yield chunk
                self._breaker.record_success(self.provider_id)
                record_provider_call(self.provider_id, "generate", "ok")
                return
            except asyncio.CancelledError:
                record_provider_call(self.provider_id, "generate", "cancelled")
                raise
            except Exception as exc:
                err = normalize_provider_exception(exc, provider_name=self.provider_name)
                self._breaker.record_failure(self.provider_id, err)
                record_provider_call(self.provider_id, "generate", _error_result_label(err.code))
                record_provider_error(self.provider_id, err.code)
                if emitted_any or err.code in _NON_RETRYABLE_CODES or attempt >= max_attempts:
                    raise err from exc
                delay = _compute_backoff_delay(
                    attempt=attempt,
                    base_delay=self._settings.LLM_RETRY_BASE_DELAY_SECONDS,
                    max_delay=self._settings.LLM_RETRY_MAX_DELAY_SECONDS,
                    retry_after_seconds=err.retry_after_seconds,
                )
                if delay is None:
                    raise err from exc
                logger.warning(
                    "llm_retry_scheduled",
                    provider=self.provider_id,
                    operation="generate",
                    attempt=attempt,
                    delay_seconds=round(delay, 2),
                    error_code=err.code,
                )
                await asyncio.sleep(delay)
