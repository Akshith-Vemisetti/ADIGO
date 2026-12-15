"""FastAPI application factory and lifespan management."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.db.mongodb import MongoDBManager
from app.db.qdrant import QdrantManager
from app.db.redis import RedisManager
from app.services.embeddings.fastembed_provider import FastEmbedProvider
from app.services.queue import ArqIngestionQueue
from app.services.reranking.fastembed_reranker import FastEmbedReranker
from app.services.storage.local import LocalStorageBackend


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = settings_override or get_settings()
    configure_logging(settings)
    logger = structlog.get_logger("app.lifecycle")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("application_starting", version="0.1.0", environment=settings.APP_ENV)

        if not settings.has_any_llm_provider:
            if settings.APP_ENV in {"staging", "production"}:
                logger.error(
                    "startup_failed_no_llm_provider",
                    detail="At least one approved LLM provider key must be configured.",
                )
                raise RuntimeError(
                    "At least one approved LLM provider key (GROQ_API_KEY or GEMINI_API_KEY) "
                    "must be configured for non-dev environments."
                )
            logger.warning(
                "no_llm_provider_configured",
                detail="Set GROQ_API_KEY or GEMINI_API_KEY to enable grounded chat.",
            )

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
            timeout_seconds=settings.HEALTH_CHECK_TIMEOUT_SECONDS,
        )
        redis = RedisManager(
            url=settings.REDIS_URL or "",
            timeout_seconds=settings.HEALTH_CHECK_TIMEOUT_SECONDS,
        )
        storage = LocalStorageBackend(settings.STORAGE_LOCAL_ROOT)
        ingestion_queue = ArqIngestionQueue(settings.REDIS_URL or "redis://localhost:6379/0")
        embedding_provider = FastEmbedProvider(
            dense_model_name=settings.DENSE_EMBEDDING_MODEL,
            dense_dimensions=settings.DENSE_EMBEDDING_DIMENSIONS,
            sparse_model_name=settings.SPARSE_EMBEDDING_MODEL,
            cache_dir=settings.FASTEMBED_CACHE_PATH,
        )
        reranker = FastEmbedReranker(
            model_name=settings.RERANKER_MODEL,
            cache_dir=settings.FASTEMBED_CACHE_PATH,
        )

        app.state.settings = settings
        app.state.mongodb = mongodb
        app.state.qdrant = qdrant
        app.state.redis = redis
        app.state.storage = storage
        app.state.ingestion_queue = ingestion_queue
        app.state.embedding_provider = embedding_provider
        app.state.reranker = reranker

        await mongodb.connect()
        await qdrant.connect()
        await redis.connect()

        mongo_ok, qdrant_ok, redis_ok = await asyncio.gather(
            mongodb.ping(),
            qdrant.ping(),
            redis.ping(),
        )

        if mongo_ok:
            await mongodb.ensure_indexes()
        if redis_ok:
            await ingestion_queue.connect()

        if mongo_ok and qdrant_ok and redis_ok:
            logger.info(
                "application_started",
                readiness="ready",
                groq_configured=settings.is_provider_configured("groq"),
                gemini_configured=settings.is_provider_configured("gemini"),
            )
        else:
            logger.warning(
                "application_started_degraded",
                mongodb="connected" if mongo_ok else "unavailable",
                qdrant="connected" if qdrant_ok else "unavailable",
                redis="connected" if redis_ok else "unavailable",
            )

        try:
            yield
        finally:
            logger.info("application_shutting_down")
            await ingestion_queue.close()
            await redis.close()
            await qdrant.close()
            await mongodb.close()
            logger.info("application_stopped")

    docs_url = "/docs" if settings.is_development or settings.DEBUG else None
    redoc_url = "/redoc" if settings.is_development or settings.DEBUG else None
    openapi_url = "/openapi.json" if settings.is_development or settings.DEBUG else None

    app = FastAPI(
        title=settings.service_display_name,
        version="0.1.0",
        description="ADIGO — Advanced Multi-Document RAG Research Assistant",
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.storage = LocalStorageBackend(settings.STORAGE_LOCAL_ROOT)
    app.state.ingestion_queue = ArqIngestionQueue(settings.REDIS_URL or "redis://localhost:6379/0")
    app.state.embedding_provider = FastEmbedProvider(
        dense_model_name=settings.DENSE_EMBEDDING_MODEL,
        dense_dimensions=settings.DENSE_EMBEDDING_DIMENSIONS,
        sparse_model_name=settings.SPARSE_EMBEDDING_MODEL,
        cache_dir=settings.FASTEMBED_CACHE_PATH,
    )
    app.state.reranker = FastEmbedReranker(
        model_name=settings.RERANKER_MODEL,
        cache_dir=settings.FASTEMBED_CACHE_PATH,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(
        RequestContextMiddleware,
        environment=settings.APP_ENV,
        service_name=settings.service_display_name,
    )

    register_exception_handlers(app, debug=bool(settings.DEBUG))
    app.include_router(api_router, prefix=settings.API_V1_PREFIX)

    return app


app = create_app()
