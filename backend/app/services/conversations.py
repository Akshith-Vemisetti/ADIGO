"""Collection-scoped chat conversation CRUD service with strict tenant isolation."""

import math
from typing import Any

import structlog
from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.conversation import ConversationDocument
from app.repositories.collections import CollectionRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository
from app.repositories.messages import MessageRepository
from app.schemas.common import PaginationMeta
from app.schemas.conversation import (
    ConversationListResponse,
    ConversationResponse,
    CreateConversationRequest,
    UpdateConversationRequest,
)
from app.schemas.message import MessageListResponse, MessageResponse
from app.services.llm.registry import validate_model_selection

logger = structlog.get_logger("app.services.conversations")

DEFAULT_CONVERSATION_TITLE = "New Chat"


class ConversationService:
    """Manages conversations, model selection, document filters, and cleanup."""

    def __init__(
        self,
        *,
        collection_repo: CollectionRepository,
        document_repo: DocumentRepository,
        conversation_repo: ConversationRepository,
        message_repo: MessageRepository,
        settings: Settings,
    ) -> None:
        self._collections = collection_repo
        self._documents = document_repo
        self._conversations = conversation_repo
        self._messages = message_repo
        self._settings = settings

    async def _require_owned_collection(self, *, collection_id: str, user_id: str) -> None:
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

    async def _require_owned_conversation(
        self, *, conversation_id: str, user_id: str
    ) -> ConversationDocument:
        conversation = await self._conversations.get_by_id_for_user(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        if conversation is None:
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message="Conversation not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return conversation

    async def _validate_selected_documents(
        self,
        *,
        user_id: str,
        collection_id: str,
        document_ids: list[str],
    ) -> list[str]:
        """Ensure every selected document ID belongs to user/collection and has completed status."""
        if not document_ids:
            return []
        completed_docs = await self._documents.list_completed_in_collection_for_user(
            user_id=user_id,
            collection_id=collection_id,
            document_ids=document_ids,
        )
        completed_by_id = {doc.id for doc in completed_docs}
        if len(completed_by_id) != len(document_ids):
            raise AppError(
                code="INVALID_DOCUMENT_FILTER",
                message=(
                    "Selected documents must belong to this collection and "
                    "have completed ingestion."
                ),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )
        return list(document_ids)

    async def create_conversation(
        self,
        *,
        collection_id: str,
        user_id: str,
        payload: CreateConversationRequest,
    ) -> ConversationResponse:
        """Create a conversation inside a user-owned collection."""
        await self._require_owned_collection(collection_id=collection_id, user_id=user_id)
        model_spec = validate_model_selection(
            settings=self._settings,
            provider=payload.provider,
            model=payload.model,
        )
        selected_docs = await self._validate_selected_documents(
            user_id=user_id,
            collection_id=collection_id,
            document_ids=payload.selected_document_ids,
        )
        conversation = await self._conversations.create(
            user_id=user_id,
            collection_id=collection_id,
            title=payload.title or DEFAULT_CONVERSATION_TITLE,
            provider=model_spec.provider,
            model=model_spec.model,
            selected_document_ids=selected_docs,
        )
        logger.info(
            "conversation_created",
            user_id=user_id,
            collection_id=collection_id,
            conversation_id=conversation.id,
            provider=conversation.provider,
            model=conversation.model,
        )
        return ConversationResponse.model_validate(conversation)

    async def list_collection_conversations(
        self,
        *,
        collection_id: str,
        user_id: str,
        page: int,
        page_size: int,
    ) -> ConversationListResponse:
        """List paginated conversations in a user-owned collection."""
        await self._require_owned_collection(collection_id=collection_id, user_id=user_id)
        items, total = await self._conversations.list_by_collection(
            user_id=user_id,
            collection_id=collection_id,
            page=page,
            page_size=page_size,
        )
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return ConversationListResponse(
            items=[ConversationResponse.model_validate(item) for item in items],
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total=total,
                total_pages=total_pages,
                has_next=page < total_pages,
                has_prev=page > 1 and total_pages > 0,
            ),
        )

    async def list_recent_conversations(
        self,
        *,
        user_id: str,
        page: int,
        page_size: int,
    ) -> ConversationListResponse:
        """List recent conversations across all collections owned by user_id."""
        items, total = await self._conversations.list_recent_by_user(
            user_id=user_id,
            page=page,
            page_size=page_size,
        )
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return ConversationListResponse(
            items=[ConversationResponse.model_validate(item) for item in items],
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total=total,
                total_pages=total_pages,
                has_next=page < total_pages,
                has_prev=page > 1 and total_pages > 0,
            ),
        )

    async def get_conversation(self, *, conversation_id: str, user_id: str) -> ConversationResponse:
        """Retrieve a user-owned conversation or raise 404."""
        conversation = await self._require_owned_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        return ConversationResponse.model_validate(conversation)

    async def update_conversation(
        self,
        *,
        conversation_id: str,
        user_id: str,
        payload: UpdateConversationRequest,
    ) -> ConversationResponse:
        """Update conversation title, provider/model (future messages), or document filter."""
        existing = await self._require_owned_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        updates: dict[str, Any] = {}
        if "title" in payload.model_fields_set and payload.title is not None:
            updates["title"] = payload.title

        if "provider" in payload.model_fields_set and "model" in payload.model_fields_set:
            model_spec = validate_model_selection(
                settings=self._settings,
                provider=payload.provider,
                model=payload.model,
            )
            updates["provider"] = model_spec.provider
            updates["model"] = model_spec.model

        if "selected_document_ids" in payload.model_fields_set:
            doc_ids = payload.selected_document_ids or []
            updates["selected_document_ids"] = await self._validate_selected_documents(
                user_id=user_id,
                collection_id=existing.collection_id,
                document_ids=doc_ids,
            )

        updated = await self._conversations.update_for_user(
            conversation_id=conversation_id,
            user_id=user_id,
            updates=updates,
        )
        if updated is None:
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message="Conversation not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        logger.info(
            "conversation_updated",
            user_id=user_id,
            collection_id=updated.collection_id,
            conversation_id=updated.id,
            provider=updated.provider,
            model=updated.model,
            updated_fields=sorted(updates.keys()),
        )
        return ConversationResponse.model_validate(updated)

    async def delete_conversation(self, *, conversation_id: str, user_id: str) -> None:
        """Delete a user-owned conversation and its messages without touching documents/vectors."""
        existing = await self._require_owned_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        await self._messages.delete_by_conversation(
            conversation_id=existing.id,
            user_id=user_id,
        )
        await self._conversations.delete_for_user(
            conversation_id=existing.id,
            user_id=user_id,
        )
        logger.info(
            "conversation_deleted",
            user_id=user_id,
            collection_id=existing.collection_id,
            conversation_id=existing.id,
        )

    async def list_messages(
        self,
        *,
        conversation_id: str,
        user_id: str,
        page: int,
        page_size: int,
    ) -> MessageListResponse:
        """List paginated chronological messages for a user-owned conversation."""
        await self._require_owned_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        items, total = await self._messages.list_by_conversation(
            conversation_id=conversation_id,
            user_id=user_id,
            page=page,
            page_size=page_size,
        )
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return MessageListResponse(
            items=[MessageResponse.model_validate(item) for item in items],
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total=total,
                total_pages=total_pages,
                has_next=page < total_pages,
                has_prev=page > 1 and total_pages > 0,
            ),
        )
