"""Redis-backed rate limiting, daily provider budgets, and duplicate-submit protection."""

import hashlib
import inspect
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import cast

import structlog
from fastapi import Request, status
from redis.asyncio import Redis

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.metrics import record_rate_limit

logger = structlog.get_logger("app.core.rate_limit")

_LOCAL_LOCK = threading.Lock()
_LOCAL_COUNTERS: OrderedDict[str, tuple[int, float]] = OrderedDict()
_MAX_LOCAL_KEYS = 4096


def reset_local_rate_limits() -> None:
    """Clear in-memory fallback rate-limit counters (intended for test isolation)."""
    with _LOCAL_LOCK:
        _LOCAL_COUNTERS.clear()


def _sha256_prefix(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def extract_client_ip(request: Request, settings: Settings) -> str:
    """Extract client IP safely, respecting X-Forwarded-For only when proxy headers enabled."""
    if settings.PROXY_HEADERS_ENABLED:
        forwarded = request.headers.get("x-forwarded-for", "").strip()
        if forwarded:
            first = forwarded.split(",")[0].strip()
            if first:
                return first[:64]
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            return real_ip[:64]
    client = request.client
    return (client.host if client and client.host else "unknown")[:64]


def _get_redis_from_request(request: Request) -> Redis | None:
    redis_manager = getattr(request.app.state, "redis", None)
    if redis_manager is None:
        return None
    try:
        client = redis_manager.get_client()
        if inspect.iscoroutine(client):
            client.close()
            return None
        return cast(Redis | None, client)
    except RuntimeError:
        return None


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Result of a rate-limit or quota check."""

    allowed: bool
    retry_after_seconds: int
    current_count: int
    limit: int


def _local_fallback_increment(
    key: str, *, limit: int, window_seconds: int, amount: int = 1
) -> RateLimitResult:
    now = time.monotonic()
    with _LOCAL_LOCK:
        # Evict expired or oldest keys to keep memory strictly bounded.
        while len(_LOCAL_COUNTERS) >= _MAX_LOCAL_KEYS:
            _LOCAL_COUNTERS.popitem(last=False)
        existing = _LOCAL_COUNTERS.get(key)
        if existing is None or existing[1] <= now:
            new_count = amount
            expires_at = now + window_seconds
        else:
            new_count = existing[0] + amount
            expires_at = existing[1]
            _LOCAL_COUNTERS.move_to_end(key)
        _LOCAL_COUNTERS[key] = (new_count, expires_at)
        retry_after = max(1, int(expires_at - now))
    return RateLimitResult(
        allowed=new_count <= limit,
        retry_after_seconds=retry_after,
        current_count=new_count,
        limit=limit,
    )


async def check_rate_limit(
    *,
    redis: Redis | None,
    scope: str,
    identifier: str,
    limit: int,
    window_seconds: int,
    amount: int = 1,
    fail_open: bool = True,
) -> RateLimitResult:
    """Increment a bounded hashed Redis counter and enforce limit."""
    if limit <= 0:
        record_rate_limit(scope, "denied")
        return RateLimitResult(False, window_seconds, 1, limit)

    bucket = int(time.time() // window_seconds)
    key = f"adigo:rl:{scope}:{_sha256_prefix(identifier)}:{bucket}"

    if redis is None:
        if not fail_open:
            res = _local_fallback_increment(
                key, limit=limit, window_seconds=window_seconds, amount=amount
            )
            record_rate_limit(scope, "allowed" if res.allowed else "denied")
            return res
        record_rate_limit(scope, "fail_open")
        return RateLimitResult(True, 0, 0, limit)

    try:
        count = int(await redis.incr(key)) if amount == 1 else int(await redis.incrby(key, amount))
        if count == amount:
            await redis.expire(key, window_seconds + 1)
        ttl = int(await redis.ttl(key))
        retry_after = max(1, ttl if ttl > 0 else window_seconds)
        allowed = count <= limit
        record_rate_limit(scope, "allowed" if allowed else "denied")
        return RateLimitResult(allowed, retry_after, count, limit)
    except Exception as exc:
        logger.warning("rate_limit_redis_failed", scope=scope, exc_type=type(exc).__name__)
        if not fail_open:
            res = _local_fallback_increment(
                key, limit=limit, window_seconds=window_seconds, amount=amount
            )
            record_rate_limit(scope, "allowed" if res.allowed else "denied")
            return res
        record_rate_limit(scope, "fail_open")
        return RateLimitResult(True, 0, 0, limit)


async def enforce_auth_rate_limit(request: Request, settings: Settings, *, action: str) -> None:
    """Protect auth endpoints against brute-force and abuse; fails safely if Redis is down."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    ip = extract_client_ip(request, settings)
    res = await check_rate_limit(
        redis=_get_redis_from_request(request),
        scope=f"auth_{action}",
        identifier=ip,
        limit=settings.RATE_LIMIT_AUTH_IP_PER_MINUTE,
        window_seconds=60,
        fail_open=False,
    )
    if not res.allowed:
        raise AppError(
            code="RATE_LIMITED",
            message="Too many authentication attempts. Please wait before trying again.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(res.retry_after_seconds)},
        )


async def enforce_chat_rate_limits(request: Request, *, user_id: str, settings: Settings) -> None:
    """Enforce per-IP, per-user minute, and per-user daily chat limits."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    redis = _get_redis_from_request(request)
    ip = extract_client_ip(request, settings)
    ip_res = await check_rate_limit(
        redis=redis,
        scope="api_ip",
        identifier=ip,
        limit=settings.RATE_LIMIT_API_IP_PER_MINUTE,
        window_seconds=60,
        fail_open=settings.RATE_LIMIT_FAIL_OPEN_NON_AUTH,
    )
    if not ip_res.allowed:
        raise AppError(
            code="RATE_LIMITED",
            message="Too many requests from this network. Please slow down.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(ip_res.retry_after_seconds)},
        )

    min_res = await check_rate_limit(
        redis=redis,
        scope="chat_user_min",
        identifier=user_id,
        limit=settings.RATE_LIMIT_CHAT_USER_PER_MINUTE,
        window_seconds=60,
        fail_open=settings.RATE_LIMIT_FAIL_OPEN_NON_AUTH,
    )
    if not min_res.allowed:
        raise AppError(
            code="RATE_LIMITED",
            message="Chat rate limit reached. Please wait a moment before sending another message.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(min_res.retry_after_seconds)},
        )

    day_res = await check_rate_limit(
        redis=redis,
        scope="chat_user_day",
        identifier=user_id,
        limit=settings.RATE_LIMIT_CHAT_USER_PER_DAY,
        window_seconds=86400,
        fail_open=settings.RATE_LIMIT_FAIL_OPEN_NON_AUTH,
    )
    if not day_res.allowed:
        raise AppError(
            code="DAILY_QUOTA_EXCEEDED",
            message="Daily chat message quota reached. Please try again tomorrow.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(day_res.retry_after_seconds)},
        )


async def enforce_upload_rate_limits(
    request: Request, *, user_id: str, total_bytes: int, settings: Settings
) -> None:
    """Enforce per-user hourly upload count and daily upload byte limits."""
    if not settings.RATE_LIMIT_ENABLED:
        return
    redis = _get_redis_from_request(request)
    count_res = await check_rate_limit(
        redis=redis,
        scope="upload_user_hr",
        identifier=user_id,
        limit=settings.RATE_LIMIT_UPLOAD_USER_PER_HOUR,
        window_seconds=3600,
        fail_open=settings.RATE_LIMIT_FAIL_OPEN_NON_AUTH,
    )
    if not count_res.allowed:
        raise AppError(
            code="RATE_LIMITED",
            message="Hourly upload limit reached. Please wait before uploading more files.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(count_res.retry_after_seconds)},
        )

    if total_bytes > 0:
        bytes_res = await check_rate_limit(
            redis=redis,
            scope="upload_bytes_day",
            identifier=user_id,
            limit=settings.RATE_LIMIT_UPLOAD_BYTES_USER_PER_DAY,
            window_seconds=86400,
            amount=total_bytes,
            fail_open=settings.RATE_LIMIT_FAIL_OPEN_NON_AUTH,
        )
        if not bytes_res.allowed:
            raise AppError(
                code="DAILY_QUOTA_EXCEEDED",
                message="Daily upload size quota reached. Please try again tomorrow.",
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(bytes_res.retry_after_seconds)},
            )


async def check_provider_daily_budget(
    *, redis: Redis | None, provider: str, settings: Settings
) -> RateLimitResult:
    """Check and increment global daily call budget for Groq or Gemini without switching."""
    budget = (
        settings.GROQ_DAILY_CALL_BUDGET if provider == "groq" else settings.GEMINI_DAILY_CALL_BUDGET
    )
    return await check_rate_limit(
        redis=redis,
        scope=f"provider_day_{provider}",
        identifier=provider,
        limit=budget,
        window_seconds=86400,
        fail_open=True,
    )


async def acquire_duplicate_submit_lock(
    *,
    redis: Redis | None,
    user_id: str,
    conversation_id: str,
    fingerprint: str,
    ttl_seconds: int,
) -> bool:
    """Prevent rapid duplicate message submissions; returns True if lock acquired."""
    if redis is None:
        return True
    key = f"adigo:dup:{_sha256_prefix(f'{user_id}:{conversation_id}:{fingerprint}', 32)}"
    try:
        acquired = await redis.set(key, "1", ex=ttl_seconds, nx=True)
        return bool(acquired)
    except Exception as exc:
        logger.warning("duplicate_lock_redis_failed", exc_type=type(exc).__name__)
        return True
