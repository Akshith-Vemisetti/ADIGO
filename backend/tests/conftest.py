"""Shared pytest fixtures for ADIGO backend tests."""

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.core.rate_limit import reset_local_rate_limits
from app.main import create_app
from app.services.embeddings.base import SparseVectorData
from app.services.ingestion.chunker import OfflineFallbackTokenCounter
from app.services.llm.resilience import reset_provider_circuit_breakers
from app.services.storage.local import LocalStorageBackend
from tests.fakes import InMemoryDatabase


@pytest.fixture(autouse=True)
def _reset_in_memory_guards() -> Iterator[None]:
    """Ensure in-memory rate limits and circuit breakers do not leak across tests."""
    reset_local_rate_limits()
    reset_provider_circuit_breakers()
    yield
    reset_local_rate_limits()
    reset_provider_circuit_breakers()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Create deterministic Settings for unit/integration tests."""
    return Settings(
        APP_NAME="ADIGO",
        APP_ENV="test",
        CORRECTIVE_RAG_ENABLED=False,  # Phase 1-5 regression fixtures
        DEBUG=False,
        LOG_LEVEL="WARNING",
        LOG_FORMAT="json",
        MONGODB_URL="mongodb://localhost:27017",
        MONGODB_DATABASE="adigo_test",
        QDRANT_URL="http://localhost:6333",
        REDIS_URL="redis://localhost:6379/0",
        CORS_ORIGINS=["http://localhost:5173"],
        JWT_SECRET_KEY="test-only-jwt-secret-with-more-than-32-bytes-length",
        COOKIE_SECURE=False,
        COOKIE_SAMESITE="lax",
        STORAGE_LOCAL_ROOT=str(tmp_path / "uploads"),
        GROQ_API_KEY="unit-test-only-groq-placeholder",
        GEMINI_API_KEY="unit-test-only-gemini-placeholder",
    )


@pytest.fixture
def memory_db() -> InMemoryDatabase:
    """Isolated per-test in-memory MongoDB database fake."""
    return InMemoryDatabase()


@pytest.fixture
def mock_qdrant_client() -> AsyncMock:
    """Mocked AsyncQdrantClient for unit/API tests."""
    client = AsyncMock()
    client.collection_exists = AsyncMock(return_value=True)
    client.create_collection = AsyncMock(return_value=True)
    client.get_collection = AsyncMock(return_value=MagicMock(payload_schema={}))
    client.create_payload_index = AsyncMock(return_value=True)
    client.upsert = AsyncMock(return_value=None)
    client.delete = AsyncMock(return_value=None)
    client.query_points = AsyncMock(return_value=MagicMock(points=[]))
    return client


@pytest.fixture
def mock_ingestion_queue() -> AsyncMock:
    """Mocked ARQ ingestion queue capturing enqueued jobs."""
    queue = AsyncMock()
    queue.enqueue_ingestion = AsyncMock(return_value=None)
    queue.close = AsyncMock(return_value=None)
    return queue


@pytest.fixture
def app_instance(
    test_settings: Settings,
    memory_db: InMemoryDatabase,
    mock_qdrant_client: AsyncMock,
    mock_ingestion_queue: AsyncMock,
) -> FastAPI:
    """Create a FastAPI app with mocked external clients and isolated storage/DB."""
    app = create_app(settings_override=test_settings)

    mock_mongo = MagicMock()
    mock_mongo.ping = AsyncMock(return_value=True)
    mock_mongo.ensure_indexes = AsyncMock(return_value=None)
    mock_mongo.get_database = MagicMock(return_value=memory_db)
    app.state.mongodb = mock_mongo

    mock_qdrant = MagicMock()
    mock_qdrant.ping = AsyncMock(return_value=True)
    mock_qdrant.get_client = MagicMock(return_value=mock_qdrant_client)
    app.state.qdrant = mock_qdrant

    mock_redis = AsyncMock()
    mock_redis.ping = AsyncMock(return_value=True)
    app.state.redis = mock_redis

    app.state.storage = LocalStorageBackend(test_settings.STORAGE_LOCAL_ROOT)
    app.state.ingestion_queue = mock_ingestion_queue

    mock_embedder = MagicMock()
    mock_embedder.embed_query = AsyncMock(return_value=[0.01] * 384)
    mock_embedder.embed_sparse_query = AsyncMock(
        return_value=SparseVectorData(indices=[1, 2], values=[1.0, 0.5])
    )
    mock_embedder.get_token_counter = MagicMock(return_value=OfflineFallbackTokenCounter())
    app.state.embedding_provider = mock_embedder

    async def _passthrough_rerank(
        *, query: str, candidates: list[object], top_n: int, batch_size: int = 8
    ) -> list[object]:
        del query, batch_size
        return list(candidates)[:top_n]

    mock_reranker = MagicMock()
    mock_reranker.provider_name = "fastembed"
    mock_reranker.model_name = "Xenova/ms-marco-MiniLM-L-6-v2"
    mock_reranker.rerank = AsyncMock(side_effect=_passthrough_rerank)
    app.state.reranker = mock_reranker

    return app


@pytest.fixture
async def client(app_instance: FastAPI) -> AsyncIterator[AsyncClient]:
    """Async HTTP client bound directly to the FastAPI ASGI app."""
    transport = ASGITransport(app=app_instance, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
