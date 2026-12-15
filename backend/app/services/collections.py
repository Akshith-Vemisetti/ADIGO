"""Knowledge collection management service with strict user ownership."""

import math
from typing import Any

import structlog
from fastapi import status

from app.core.exceptions import AppError
from app.repositories.collections import CollectionRepository, SortField
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository
from app.repositories.ingestion_jobs import IngestionJobRepository
from app.repositories.messages import MessageRepository
from app.schemas.collection import (
    CollectionListResponse,
    CollectionResponse,
    CreateCollectionRequest,
    UpdateCollectionRequest,
)
from app.schemas.common import PaginationMeta
from app.services.rag.retrieval_cache import RetrievalCache
from app.services.storage.base import StorageBackend
from app.services.vector_store.qdrant_store import QdrantVectorStore

logger = structlog.get_logger("app.services.collections")


class CollectionService:
    """Handles user-scoped knowledge collection CRUD and cascading cleanup."""

    def __init__(
        self,
        collection_repo: CollectionRepository,
        *,
        document_repo: DocumentRepository | None = None,
        job_repo: IngestionJobRepository | None = None,
        conversation_repo: ConversationRepository | None = None,
        message_repo: MessageRepository | None = None,
        storage: StorageBackend | None = None,
        vector_store: QdrantVectorStore | None = None,
        retrieval_cache: RetrievalCache | None = None,
    ) -> None:
        self._collections = collection_repo
        self._documents = document_repo
        self._jobs = job_repo
        self._conversations = conversation_repo
        self._messages = message_repo
        self._storage = storage
        self._vector_store = vector_store
        self._retrieval_cache = retrieval_cache

    async def create_collection(
        self, *, user_id: str, payload: CreateCollectionRequest
    ) -> CollectionResponse:
        """Create a new knowledge collection owned by user_id."""
        collection = await self._collections.create(
            user_id=user_id,
            name=payload.name,
            description=payload.description,
        )
        logger.info("collection_created", user_id=user_id, collection_id=collection.id)
        return CollectionResponse.model_validate(collection)

    async def list_collections(
        self,
        *,
        user_id: str,
        page: int,
        page_size: int,
        search: str | None = None,
        sort_by: SortField = "updated_at",
    ) -> CollectionListResponse:
        """List paginated collections belonging to user_id."""
        items, total = await self._collections.list_by_user(
            user_id=user_id,
            page=page,
            page_size=page_size,
            search=search,
            sort_by=sort_by,
        )
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return CollectionListResponse(
            items=[CollectionResponse.model_validate(item) for item in items],
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total=total,
                total_pages=total_pages,
                has_next=page < total_pages,
                has_prev=page > 1 and total_pages > 0,
            ),
        )

    async def get_collection(self, *, collection_id: str, user_id: str) -> CollectionResponse:
        """Retrieve a user-owned collection or raise 404 without leaking existence."""
        collection = await self._collections.get_by_id_for_user(
            collection_id=collection_id,
            user_id=user_id,
        )
        if collection is None:
            raise AppError(
                code="COLLECTION_NOT_FOUND",
                message="Knowledge collection not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return CollectionResponse.model_validate(collection)

    async def update_collection(
        self,
        *,
        collection_id: str,
        user_id: str,
        payload: UpdateCollectionRequest,
    ) -> CollectionResponse:
        """Update name/description on a collection owned by user_id."""
        updates: dict[str, Any] = {}
        if "name" in payload.model_fields_set and payload.name is not None:
            updates["name"] = payload.name
        if "description" in payload.model_fields_set:
            updates["description"] = payload.description

        updated = await self._collections.update_for_user(
            collection_id=collection_id,
            user_id=user_id,
            updates=updates,
        )
        if updated is None:
            raise AppError(
                code="COLLECTION_NOT_FOUND",
                message="Knowledge collection not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        logger.info("collection_updated", user_id=user_id, collection_id=collection_id)
        return CollectionResponse.model_validate(updated)

    async def delete_collection(self, *, collection_id: str, user_id: str) -> None:
        """Delete a user-owned collection along with its vectors, files, jobs, and documents."""
        existing = await self._collections.get_by_id_for_user(
            collection_id=collection_id,
            user_id=user_id,
        )
        if existing is None:
            raise AppError(
                code="COLLECTION_NOT_FOUND",
                message="Knowledge collection not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        if self._vector_store is not None:
            try:
                await self._vector_store.delete_by_collection(
                    user_id=user_id,
                    collection_id=collection_id,
                )
            except Exception as exc:
                raise AppError(
                    code="VECTOR_CLEANUP_FAILED",
                    message="Failed to clean up collection vectors in Qdrant. Please retry.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

        if self._retrieval_cache is not None:
            await self._retrieval_cache.invalidate_collection(
                user_id=user_id, collection_id=collection_id
            )
        if self._documents is not None:
            docs = await self._documents.list_all_in_collection_for_user(
                user_id=user_id,
                collection_id=collection_id,
            )
            if self._storage is not None:
                for doc in docs:
                    await self._storage.delete(doc.storage_key)
            if self._jobs is not None:
                await self._jobs.delete_by_collection(
                    collection_id=collection_id,
                    user_id=user_id,
                )
            await self._documents.delete_all_in_collection(
                user_id=user_id,
                collection_id=collection_id,
            )

        if self._conversations is not None:
            if self._messages is not None:
                conversation_ids = await self._conversations.list_ids_by_collection(
                    user_id=user_id,
                    collection_id=collection_id,
                )
                await self._messages.delete_by_conversation_ids(
                    conversation_ids=conversation_ids,
                    user_id=user_id,
                )
            await self._conversations.delete_by_collection(
                user_id=user_id,
                collection_id=collection_id,
            )

        deleted = await self._collections.delete_for_user(
            collection_id=collection_id,
            user_id=user_id,
        )
        if not deleted:
            raise AppError(
                code="COLLECTION_NOT_FOUND",
                message="Knowledge collection not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        logger.info("collection_deleted", user_id=user_id, collection_id=collection_id)

    async def recalculate_document_count(self, *, collection_id: str, user_id: str) -> int:
        """Reconcile stored collection.document_count against active document records."""
        if self._documents is None:
            return 0
        actual_count = await self._documents.count_non_deleted_in_collection(
            user_id=user_id,
            collection_id=collection_id,
        )
        await self._collections.set_document_count(
            collection_id=collection_id,
            user_id=user_id,
            count=actual_count,
        )
        return actual_count
