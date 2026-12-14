"""Asynchronous Qdrant vector database connection manager."""

import structlog
from qdrant_client import AsyncQdrantClient

logger = structlog.get_logger("app.db.qdrant")


class QdrantManager:
    """Manages a single shared AsyncQdrantClient instance."""

    def __init__(
        self,
        url: str,
        api_key: str | None = None,
        timeout_seconds: float = 3.0,
    ) -> None:
        self._url = url
        self._api_key = api_key
        self._timeout = max(1, int(timeout_seconds))
        self._client: AsyncQdrantClient | None = None

    async def connect(self) -> None:
        """Initialize the shared AsyncQdrantClient."""
        if self._client is not None:
            return
        self._client = AsyncQdrantClient(
            url=self._url,
            api_key=self._api_key,
            timeout=self._timeout,
            check_compatibility=False,
        )
        logger.info("qdrant_client_initialized")

    async def ping(self) -> bool:
        """Verify Qdrant connectivity via collection listing."""
        if self._client is None:
            return False
        try:
            await self._client.get_collections()
            return True
        except Exception as exc:
            logger.warning("qdrant_health_check_failed", exc_type=type(exc).__name__)
            return False

    def get_client(self) -> AsyncQdrantClient:
        """Return the active AsyncQdrantClient."""
        if self._client is None:
            raise RuntimeError("Qdrant client has not been initialized.")
        return self._client

    async def close(self) -> None:
        """Close the shared AsyncQdrantClient."""
        if self._client is not None:
            await self._client.close()
            self._client = None
            logger.info("qdrant_client_closed")
