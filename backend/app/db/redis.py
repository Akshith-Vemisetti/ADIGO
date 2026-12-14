"""Asynchronous Redis connection manager."""

import structlog
from redis.asyncio import Redis

logger = structlog.get_logger("app.db.redis")


class RedisManager:
    """Manages a single shared async Redis client."""

    def __init__(self, url: str, timeout_seconds: float = 3.0) -> None:
        self._url = url
        self._timeout = timeout_seconds
        self._client: Redis | None = None

    async def connect(self) -> None:
        """Initialize the shared async Redis client."""
        if self._client is not None:
            return
        self._client = Redis.from_url(
            self._url,
            socket_connect_timeout=self._timeout,
            socket_timeout=self._timeout,
            decode_responses=True,
        )
        logger.info("redis_client_initialized")

    async def ping(self) -> bool:
        """Verify Redis connectivity via PING."""
        if self._client is None:
            return False
        try:
            return bool(await self._client.ping())
        except Exception as exc:
            logger.warning("redis_health_check_failed", exc_type=type(exc).__name__)
            return False

    def get_client(self) -> Redis:
        """Return the active async Redis client."""
        if self._client is None:
            raise RuntimeError("Redis client has not been initialized.")
        return self._client

    async def close(self) -> None:
        """Close the shared async Redis client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            logger.info("redis_client_closed")
