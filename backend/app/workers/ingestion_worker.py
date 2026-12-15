"""ARQ background worker for asynchronous document ingestion."""

import os
import socket
from typing import Any

import structlog
from arq import Retry
from arq.connections import RedisSettings

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.metrics import record_ingestion_job, set_worker_jobs_active
from app.db.mongodb import MongoDBManager
from app.db.qdrant import QdrantManager
from app.db.redis import RedisManager
from app.repositories.documents import DocumentRepository
from app.repositories.ingestion_jobs import IngestionJobRepository
from app.services.embeddings.fastembed_provider import FastEmbedProvider
from app.services.ingestion.pipeline import (
    DocumentIngestionPipeline,
    RetryableIngestionError,
)
from app.services.rag.retrieval_cache import RetrievalCache
from app.services.storage.local import LocalStorageBackend
from app.services.vector_store.qdrant_store import QdrantVectorStore

logger = structlog.get_logger("app.workers.ingestion")


async def startup(ctx: dict[str, Any]) -> None:
    """Initialize shared worker clients, storage, and local FastEmbed models."""
    settings = get_settings()
    configure_logging(settings)

    mongodb = MongoDBManager(
        url=settings.MONGODB_URL or "",
        database_name=settings.MONGODB_DATABASE or "adigo",
        timeout_seconds=settings.HEALTH_CHECK_TIMEOUT_SECONDS,
    )
    qdrant = QdrantManager(
        url=settings.QDRANT_URL or "",
        api_key=(
            settings.QDRANT_API_KEY.get_secret_value()
            if settings.QDRANT_API_KEY is not None
            else None
        ),
        timeout_seconds=max(10.0, settings.HEALTH_CHECK_TIMEOUT_SECONDS),
    )

    redis_mgr = RedisManager(
        url=settings.REDIS_URL or "",
        timeout_seconds=settings.HEALTH_CHECK_TIMEOUT_SECONDS,
    )
    await mongodb.connect()
    await qdrant.connect()
    await redis_mgr.connect()
    if await mongodb.ping():
        await mongodb.ensure_indexes()

    storage = LocalStorageBackend(settings.STORAGE_LOCAL_ROOT)
    embedder = FastEmbedProvider(
        dense_model_name=settings.DENSE_EMBEDDING_MODEL,
        dense_dimensions=settings.DENSE_EMBEDDING_DIMENSIONS,
        sparse_model_name=settings.SPARSE_EMBEDDING_MODEL,
        cache_dir=settings.FASTEMBED_CACHE_PATH,
    )
    vector_store = QdrantVectorStore(
        client=qdrant.get_client(),
        collection_name=settings.QDRANT_COLLECTION_NAME,
        dense_dimensions=settings.DENSE_EMBEDDING_DIMENSIONS,
    )
    if await qdrant.ping():
        await vector_store.ensure_collection()

    ctx["settings"] = settings
    ctx["mongodb"] = mongodb
    ctx["qdrant"] = qdrant
    ctx["redis"] = redis_mgr
    ctx["storage"] = storage
    ctx["embedder"] = embedder
    ctx["vector_store"] = vector_store
    ctx["active_jobs"] = 0
    ctx["worker_id"] = f"{socket.gethostname()}-{os.getpid()}"
    logger.info("arq_ingestion_worker_started", worker_id=ctx["worker_id"])


async def shutdown(ctx: dict[str, Any]) -> None:
    """Cleanly close worker database and vector-store connections."""
    qdrant: QdrantManager | None = ctx.get("qdrant")
    mongodb: MongoDBManager | None = ctx.get("mongodb")
    redis_mgr: RedisManager | None = ctx.get("redis")
    if redis_mgr is not None:
        await redis_mgr.close()
    if qdrant is not None:
        await qdrant.close()
    if mongodb is not None:
        await mongodb.close()
    logger.info("arq_ingestion_worker_stopped")


async def process_document_ingestion(ctx: dict[str, Any], *, document_id: str, job_id: str) -> None:
    """ARQ task entrypoint that runs DocumentIngestionPipeline for a single document."""
    settings: Settings = ctx["settings"]
    mongodb: MongoDBManager = ctx["mongodb"]
    database = mongodb.get_database()

    pipeline = DocumentIngestionPipeline(
        document_repo=DocumentRepository(database),
        job_repo=IngestionJobRepository(database),
        storage=ctx["storage"],
        embedder=ctx["embedder"],
        vector_store=ctx["vector_store"],
        settings=settings,
    )
    attempt = int(ctx.get("job_try", 1))
    worker_id = str(ctx.get("worker_id", "arq-worker"))

    ctx["active_jobs"] = int(ctx.get("active_jobs", 0)) + 1
    set_worker_jobs_active(ctx["active_jobs"])
    try:
        doc_repo = DocumentRepository(database)
        await pipeline.process(
            document_id=document_id,
            job_id=job_id,
            attempt=attempt,
            worker_id=worker_id,
        )
        record_ingestion_job("completed")
        doc = await doc_repo.get_by_id(document_id)
        if doc is not None:
            redis_mgr: RedisManager | None = ctx.get("redis")
            redis_client = redis_mgr.get_client() if redis_mgr is not None else None
            await RetrievalCache(redis=redis_client, settings=settings).invalidate_collection(
                user_id=doc.user_id, collection_id=doc.collection_id
            )
    except RetryableIngestionError as exc:
        defer_seconds = min(60, 5 * attempt)
        logger.warning(
            "arq_retrying_ingestion",
            document_id=document_id,
            job_id=job_id,
            attempt=attempt,
            defer_seconds=defer_seconds,
            error_code=exc.code,
        )
        raise Retry(defer=defer_seconds) from exc
    except Exception:
        record_ingestion_job("failed")
        raise
    finally:
        ctx["active_jobs"] = max(0, int(ctx.get("active_jobs", 1)) - 1)
        set_worker_jobs_active(ctx["active_jobs"])


_settings = get_settings()


class WorkerSettings:
    """ARQ worker configuration loaded via `arq app.workers.ingestion_worker.WorkerSettings`."""

    functions = [process_document_ingestion]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(_settings.REDIS_URL or "redis://localhost:6379/0")
    max_jobs = 4
    job_timeout = _settings.INGESTION_JOB_TIMEOUT_SECONDS
    max_tries = _settings.INGESTION_MAX_ATTEMPTS
