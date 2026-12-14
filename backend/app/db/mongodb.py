"""Asynchronous MongoDB connection manager using PyMongo's AsyncMongoClient."""

from typing import Any

import structlog
from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.db.indexes import ensure_mongodb_indexes

logger = structlog.get_logger("app.db.mongodb")


class MongoDBManager:
    """Manages a single shared AsyncMongoClient and database handle."""

    def __init__(self, url: str, database_name: str, timeout_seconds: float = 3.0) -> None:
        self._url = url
        self._database_name = database_name
        self._timeout_ms = int(timeout_seconds * 1000)
        self._client: AsyncMongoClient[dict[str, Any]] | None = None
        self._database: AsyncDatabase[dict[str, Any]] | None = None

    async def connect(self) -> None:
        """Initialize the shared UTC-aware AsyncMongoClient."""
        if self._client is not None:
            return
        self._client = AsyncMongoClient(
            self._url,
            serverSelectionTimeoutMS=self._timeout_ms,
            connectTimeoutMS=self._timeout_ms,
            tz_aware=True,
        )
        self._database = self._client[self._database_name]
        logger.info("mongodb_client_initialized", database=self._database_name)

    async def ping(self) -> bool:
        """Verify MongoDB connectivity via the admin ping command."""
        if self._client is None:
            return False
        try:
            await self._client.admin.command("ping")
            return True
        except Exception as exc:
            logger.warning("mongodb_health_check_failed", exc_type=type(exc).__name__)
            return False

    async def ensure_indexes(self) -> None:
        """Create required MongoDB indexes idempotently."""
        await ensure_mongodb_indexes(self.get_database())

    def get_database(self) -> AsyncDatabase[dict[str, Any]]:
        """Return the configured ADIGO MongoDB database."""
        if self._database is None:
            raise RuntimeError("MongoDB client has not been initialized.")
        return self._database

    async def close(self) -> None:
        """Close the shared AsyncMongoClient."""
        if self._client is not None:
            await self._client.close()
            self._client = None
            self._database = None
            logger.info("mongodb_client_closed")
