"""Authentication, service, and repository dependency providers."""

import inspect
from typing import Any

from fastapi import Depends, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.security import decode_jwt_token
from app.db.mongodb import MongoDBManager
from app.db.qdrant import QdrantManager
from app.models.user import UserDocument
from app.repositories.collections import CollectionRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository
from app.repositories.ingestion_jobs import IngestionJobRepository
from app.repositories.messages import MessageRepository
from app.repositories.refresh_sessions import RefreshSessionRepository
from app.repositories.users import UserRepository
from app.services.auth import AuthService
from app.services.chat import ChatService
from app.services.collections import CollectionService
from app.services.conversations import ConversationService
from app.services.documents import DocumentService
from app.services.embeddings.base import EmbeddingProvider
from app.services.llm.factory import LLMProviderFactory
from app.services.queue import IngestionQueue
from app.services.rag.hybrid_retriever import HybridRetriever
from app.services.rag.pipeline import AdaptiveRetrievalPipeline
from app.services.rag.query_planner import QueryPlanner
from app.services.rag.retrieval_cache import RetrievalCache
from app.services.rag.retriever import DenseRetriever
from app.services.reranking.base import RerankerProvider
from app.services.storage.base import StorageBackend
from app.services.vector_store.qdrant_store import QdrantVectorStore

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    """Return application Settings stored on FastAPI app.state."""
    return request.app.state.settings  # type: ignore[no-any-return]


def get_database(request: Request) -> AsyncDatabase[dict[str, Any]]:
    """Return the active async MongoDB database handle."""
    mongodb: MongoDBManager = request.app.state.mongodb
    return mongodb.get_database()


def get_storage_backend(request: Request) -> StorageBackend:
    """Return the configured StorageBackend stored on FastAPI app.state."""
    return request.app.state.storage  # type: ignore[no-any-return]


def get_ingestion_queue(request: Request) -> IngestionQueue:
    """Return the configured IngestionQueue stored on FastAPI app.state."""
    return request.app.state.ingestion_queue  # type: ignore[no-any-return]


def get_embedding_provider(request: Request) -> EmbeddingProvider:
    """Return the shared EmbeddingProvider stored on FastAPI app.state."""
    return request.app.state.embedding_provider  # type: ignore[no-any-return]


def get_reranker_provider(request: Request) -> RerankerProvider | None:
    """Return the shared RerankerProvider stored on FastAPI app.state."""
    return getattr(request.app.state, "reranker", None)


def get_vector_store(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> QdrantVectorStore:
    """Return a QdrantVectorStore bound to the shared AsyncQdrantClient."""
    qdrant: QdrantManager = request.app.state.qdrant
    return QdrantVectorStore(
        client=qdrant.get_client(),
        collection_name=settings.QDRANT_COLLECTION_NAME,
        dense_dimensions=settings.DENSE_EMBEDDING_DIMENSIONS,
    )


def get_user_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> UserRepository:
    """Provide a UserRepository bound to the active database."""
    return UserRepository(database)


def get_refresh_session_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> RefreshSessionRepository:
    """Provide a RefreshSessionRepository bound to the active database."""
    return RefreshSessionRepository(database)


def get_collection_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> CollectionRepository:
    """Provide a CollectionRepository bound to the active database."""
    return CollectionRepository(database)


def get_document_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> DocumentRepository:
    """Provide a DocumentRepository bound to the active database."""
    return DocumentRepository(database)


def get_ingestion_job_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> IngestionJobRepository:
    """Provide an IngestionJobRepository bound to the active database."""
    return IngestionJobRepository(database)


def get_conversation_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> ConversationRepository:
    """Provide a ConversationRepository bound to the active database."""
    return ConversationRepository(database)


def get_message_repository(
    database: AsyncDatabase[dict[str, Any]] = Depends(get_database),
) -> MessageRepository:
    """Provide a MessageRepository bound to the active database."""
    return MessageRepository(database)


def get_auth_service(
    user_repo: UserRepository = Depends(get_user_repository),
    session_repo: RefreshSessionRepository = Depends(get_refresh_session_repository),
    settings: Settings = Depends(get_app_settings),
) -> AuthService:
    """Provide AuthService instance."""
    return AuthService(user_repo=user_repo, session_repo=session_repo, settings=settings)


def get_retrieval_cache(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> RetrievalCache:
    """Provide RetrievalCache backed by the shared Redis client when connected."""
    redis_manager = getattr(request.app.state, "redis", None)
    redis_client = None
    if redis_manager is not None:
        try:
            candidate = redis_manager.get_client()
            if inspect.iscoroutine(candidate):
                candidate.close()
            else:
                redis_client = candidate
        except RuntimeError:
            redis_client = None
    return RetrievalCache(redis=redis_client, settings=settings)


def get_collection_service(
    collection_repo: CollectionRepository = Depends(get_collection_repository),
    document_repo: DocumentRepository = Depends(get_document_repository),
    job_repo: IngestionJobRepository = Depends(get_ingestion_job_repository),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
    message_repo: MessageRepository = Depends(get_message_repository),
    storage: StorageBackend = Depends(get_storage_backend),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    retrieval_cache: RetrievalCache = Depends(get_retrieval_cache),
) -> CollectionService:
    """Provide CollectionService with full Phase 3 & Phase 4 cleanup dependencies."""
    return CollectionService(
        collection_repo=collection_repo,
        document_repo=document_repo,
        job_repo=job_repo,
        conversation_repo=conversation_repo,
        message_repo=message_repo,
        storage=storage,
        vector_store=vector_store,
        retrieval_cache=retrieval_cache,
    )


def get_document_service(
    collection_repo: CollectionRepository = Depends(get_collection_repository),
    document_repo: DocumentRepository = Depends(get_document_repository),
    job_repo: IngestionJobRepository = Depends(get_ingestion_job_repository),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
    message_repo: MessageRepository = Depends(get_message_repository),
    storage: StorageBackend = Depends(get_storage_backend),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    queue: IngestionQueue = Depends(get_ingestion_queue),
    settings: Settings = Depends(get_app_settings),
    retrieval_cache: RetrievalCache = Depends(get_retrieval_cache),
) -> DocumentService:
    """Provide DocumentService instance."""
    return DocumentService(
        collection_repo=collection_repo,
        document_repo=document_repo,
        job_repo=job_repo,
        conversation_repo=conversation_repo,
        message_repo=message_repo,
        storage=storage,
        vector_store=vector_store,
        queue=queue,
        settings=settings,
        retrieval_cache=retrieval_cache,
    )


def get_conversation_service(
    collection_repo: CollectionRepository = Depends(get_collection_repository),
    document_repo: DocumentRepository = Depends(get_document_repository),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
    message_repo: MessageRepository = Depends(get_message_repository),
    settings: Settings = Depends(get_app_settings),
) -> ConversationService:
    """Provide ConversationService instance."""
    return ConversationService(
        collection_repo=collection_repo,
        document_repo=document_repo,
        conversation_repo=conversation_repo,
        message_repo=message_repo,
        settings=settings,
    )


def get_chat_service(
    request: Request,
    document_repo: DocumentRepository = Depends(get_document_repository),
    conversation_repo: ConversationRepository = Depends(get_conversation_repository),
    message_repo: MessageRepository = Depends(get_message_repository),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    reranker: RerankerProvider | None = Depends(get_reranker_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    settings: Settings = Depends(get_app_settings),
    retrieval_cache: RetrievalCache = Depends(get_retrieval_cache),
) -> ChatService:
    """Provide ChatService wired with Phase 5 adaptive retrieval & local reranker."""
    retriever = DenseRetriever(
        document_repo=document_repo,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        settings=settings,
    )
    hybrid_retriever = HybridRetriever(
        document_repo=document_repo,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        settings=settings,
        cache=retrieval_cache,
    )
    adaptive_pipeline = AdaptiveRetrievalPipeline(
        query_planner=QueryPlanner(settings),
        hybrid_retriever=hybrid_retriever,
        embedding_provider=embedding_provider,
        reranker=reranker,
        settings=settings,
    )
    redis_manager = getattr(request.app.state, "redis", None)
    redis_client = None
    if redis_manager is not None:
        try:
            candidate = redis_manager.get_client()
            if inspect.iscoroutine(candidate):
                candidate.close()
            else:
                redis_client = candidate
        except RuntimeError:
            redis_client = None
    llm_factory = LLMProviderFactory(settings, redis=redis_client)
    return ChatService(
        conversation_repo=conversation_repo,
        message_repo=message_repo,
        retriever=retriever,
        embedding_provider=embedding_provider,
        llm_factory=llm_factory,
        settings=settings,
        adaptive_pipeline=adaptive_pipeline,
        reranker=reranker,
    )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_app_settings),
    user_repo: UserRepository = Depends(get_user_repository),
) -> UserDocument:
    """Validate Bearer access JWT and return the active authenticated user."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AppError(
            code="INVALID_ACCESS_TOKEN",
            message="Authentication credentials were not provided.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_payload = decode_jwt_token(credentials.credentials, "access", settings)
    user = await user_repo.get_by_id(token_payload.sub)
    if user is None:
        raise AppError(
            code="INVALID_ACCESS_TOKEN",
            message="Authenticated user was not found.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise AppError(
            code="INACTIVE_USER",
            message="This account is inactive.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
