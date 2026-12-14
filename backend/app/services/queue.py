"""ARQ Redis background job queue wrapper."""

from typing import Protocol

import structlog
from arq import create_pool
from arq.connections import ArqRedis, RedisSettings

logger = structlog.get_logger("app.services.queue")


class IngestionQueue(Protocol):
    """Abstraction for enqueuing asynchronous document-ingestion jobs."""

    async def enqueue_ingestion(self, *, document_id: str, job_id: str) -> None:
        """Enqueue a document-ingestion job."""


class ArqIngestionQueue:
    """Manages an ARQ Redis pool for enqueuing ingestion jobs."""

    def __init__(self, redis_url: str) -> None:
        self._redis_settings = RedisSettings.from_dsn(redis_url)
        self._pool: ArqRedis | None = None

    async def connect(self) -> None:
        """Initialize the ARQ Redis connection pool if possible."""
        if self._pool is not None:
            return
        try:
            self._pool = await create_pool(self._redis_settings)
            logger.info("arq_queue_pool_initialized")
        except Exception as exc:
            logger.warning("arq_queue_pool_init_deferred", exc_type=type(exc).__name__)

    async def enqueue_ingestion(self, *, document_id: str, job_id: str) -> None:
        """Enqueue process_document_ingestion on the ARQ Redis queue."""
        if self._pool is None:
            self._pool = await create_pool(self._redis_settings)
        job = await self._pool.enqueue_job(
            "process_document_ingestion",
            document_id=document_id,
            job_id=job_id,
            _job_id=job_id,
        )
        if job is None:
            raise RuntimeError("ARQ returned None when enqueuing ingestion job.")
        logger.info("ingestion_job_enqueued", document_id=document_id, job_id=job_id)

    async def close(self) -> None:
        """Close the ARQ Redis pool."""
        if self._pool is not None:
            await self._pool.aclose()
            self._pool = None
            logger.info("arq_queue_pool_closed")
