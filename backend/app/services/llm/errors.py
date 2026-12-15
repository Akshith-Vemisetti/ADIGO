"""Safe provider error classification and normalization."""

import asyncio
import re

from fastapi import status

from app.core.logging import redact_sensitive_text

_RETRY_AFTER_PATTERN = re.compile(r"retry[- ]after[:=\s]+(\d+)", re.IGNORECASE)


class NormalizedLLMError(Exception):
    """Sanitized provider/runtime failure mapped to an approved ADIGO error code."""

    def __init__(
        self,
        *,
        code: str,
        message: str,
        status_code: int = status.HTTP_502_BAD_GATEWAY,
        retry_after_seconds: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.retryable = retryable


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        resp_status = getattr(response, "status_code", None)
        if isinstance(resp_status, int) and 100 <= resp_status <= 599:
            return resp_status
    return None


def _extract_retry_after(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None and hasattr(headers, "get"):
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                seconds = int(float(str(raw).strip()))
                if 0 < seconds <= 300:
                    return seconds
            except ValueError:
                pass
    match = _RETRY_AFTER_PATTERN.search(str(exc))
    if match:
        seconds = int(match.group(1))
        if 0 < seconds <= 300:
            return seconds
    return None


def normalize_provider_exception(
    exc: Exception,
    *,
    provider_name: str,
    secret_values: tuple[str, ...] = (),
) -> NormalizedLLMError:
    """Convert any Groq, Gemini, or transport exception into a safe NormalizedLLMError."""
    if isinstance(exc, NormalizedLLMError):
        return exc

    if isinstance(exc, asyncio.CancelledError):
        return NormalizedLLMError(
            code="GENERATION_CANCELLED",
            message="Answer generation was cancelled.",
            status_code=499,
        )

    raw_text = redact_sensitive_text(str(exc))
    for secret in secret_values:
        if secret:
            raw_text = raw_text.replace(secret, "[REDACTED]")
    lowered = raw_text.lower()
    exc_name = type(exc).__name__.lower()
    http_status = _extract_status_code(exc)

    if (
        isinstance(exc, (TimeoutError, asyncio.TimeoutError))
        or "timeout" in exc_name
        or http_status == 504
    ):
        return NormalizedLLMError(
            code="PROVIDER_TIMEOUT",
            message=(f"{provider_name} took too long to respond. Please retry or switch models."),
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            retryable=True,
        )

    if http_status in (401, 403) or "authentication" in exc_name or "api key not valid" in lowered:
        return NormalizedLLMError(
            code="PROVIDER_AUTHENTICATION_FAILED",
            message=(
                f"{provider_name} authentication failed. Please check the server configuration "
                "or switch to another configured model."
            ),
            status_code=status.HTTP_502_BAD_GATEWAY,
        )

    if (
        http_status == 429
        or "ratelimit" in exc_name
        or "rate limit" in lowered
        or "resource_exhausted" in lowered
        or "quota" in lowered
    ):
        retry_after = _extract_retry_after(exc)
        wait_hint = (
            f" Try again in about {retry_after}s or switch to the other model."
            if retry_after
            else " Please wait briefly or switch to the other model."
        )
        return NormalizedLLMError(
            code="PROVIDER_RATE_LIMITED",
            message=f"{provider_name} rate limit reached.{wait_hint}",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            retry_after_seconds=retry_after,
            retryable=False,
        )

    if http_status == 404 or "notfound" in exc_name or "model_not_found" in lowered:
        return NormalizedLLMError(
            code="MODEL_UNAVAILABLE",
            message=f"The selected {provider_name} model is currently unavailable.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    if (
        (http_status is not None and http_status >= 500)
        or "connection" in exc_name
        or "unavailable" in lowered
        or "serviceunavailable" in exc_name
    ):
        return NormalizedLLMError(
            code="PROVIDER_UNAVAILABLE",
            message=(f"{provider_name} is temporarily unavailable. Please retry or switch models."),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            retryable=True,
        )

    if "jsondecodeerror" in exc_name or "validationerror" in exc_name or "malformed" in lowered:
        return NormalizedLLMError(
            code="PROVIDER_MALFORMED_RESPONSE",
            message=f"{provider_name} returned a malformed response. Please retry.",
            status_code=status.HTTP_502_BAD_GATEWAY,
            retryable=False,
        )

    return NormalizedLLMError(
        code="GENERATION_FAILED",
        message=f"{provider_name} failed to generate a response. Please retry or switch models.",
        status_code=status.HTTP_502_BAD_GATEWAY,
    )
