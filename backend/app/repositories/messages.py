"""MongoDB repository for Phase 4 persisted chat messages and server citations."""

from datetime import UTC, datetime
from typing import Any

from pymongo import ASCENDING, DESCENDING, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.models.conversation import LLMProviderId
from app.models.message import (
    MessageDocument,
    MessageStatus,
    PersistedCitation,
    RetrievalMetadata,
    TokenUsage,
)
from app.repositories.users import parse_object_id


class DuplicateClientMessageError(Exception):
    """Raised when a user message with the same client_message_id already exists."""


class MessageRepository:
    """Data-access layer for the 'messages' collection with strict user isolation."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["messages"]

    async def get_by_client_message_id(
        self,
        *,
        conversation_id: str,
        user_id: str,
        client_message_id: str,
    ) -> MessageDocument | None:
        """Lookup a previously persisted user message by client_message_id."""
        doc = await self._collection.find_one(
            {
                "conversation_id": conversation_id,
                "user_id": user_id,
                "client_message_id": client_message_id,
            }
        )
        return MessageDocument.from_mongo(doc) if doc else None

    async def create_user_message(
        self,
        *,
        conversation_id: str,
        user_id: str,
        content: str,
        client_message_id: str | None,
    ) -> MessageDocument:
        """Insert a user message while enforcing client_message_id idempotency."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "conversation_id": conversation_id,
            "user_id": user_id,
            "role": "user",
            "content": content,
            "status": "completed",
            "provider": None,
            "model": None,
            "client_message_id": client_message_id,
            "citations": [],
            "retrieval_metadata": None,
            "token_usage": None,
            "latency_ms": None,
            "error_code": None,
            "created_at": now,
            "completed_at": now,
        }
        try:
            result = await self._collection.insert_one(payload)
        except DuplicateKeyError as exc:
            raise DuplicateClientMessageError from exc
        payload["_id"] = result.inserted_id
        return MessageDocument.from_mongo(payload)

    async def create_assistant_message(
        self,
        *,
        conversation_id: str,
        user_id: str,
        provider: LLMProviderId,
        model: str,
        initial_status: MessageStatus = "streaming",
        retrieval_metadata: RetrievalMetadata | None = None,
    ) -> MessageDocument:
        """Create an assistant message placeholder prior to streaming or generation."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "conversation_id": conversation_id,
            "user_id": user_id,
            "role": "assistant",
            "content": "",
            "status": initial_status,
            "provider": provider,
            "model": model,
            "client_message_id": None,
            "citations": [],
            "retrieval_metadata": retrieval_metadata.model_dump() if retrieval_metadata else None,
            "token_usage": None,
            "latency_ms": None,
            "error_code": None,
            "created_at": now,
            "completed_at": None,
        }
        result = await self._collection.insert_one(payload)
        payload["_id"] = result.inserted_id
        return MessageDocument.from_mongo(payload)

    async def finalize_assistant_message(
        self,
        *,
        message_id: str,
        user_id: str,
        status: MessageStatus,
        content: str,
        citations: list[PersistedCitation] | None = None,
        retrieval_metadata: RetrievalMetadata | None = None,
        token_usage: TokenUsage | None = None,
        latency_ms: float | None = None,
        error_code: str | None = None,
    ) -> MessageDocument | None:
        """Persist final canonical answer, citations, usage, latency, or failure state."""
        oid = parse_object_id(message_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        updates: dict[str, Any] = {
            "status": status,
            "content": content,
            "citations": [item.model_dump() for item in (citations or [])],
            "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
            "error_code": error_code,
            "completed_at": now,
        }
        if retrieval_metadata is not None:
            updates["retrieval_metadata"] = retrieval_metadata.model_dump()
        if token_usage is not None:
            updates["token_usage"] = token_usage.model_dump()

        doc = await self._collection.find_one_and_update(
            {"_id": oid, "user_id": user_id},
            {"$set": updates},
            return_document=ReturnDocument.AFTER,
        )
        return MessageDocument.from_mongo(doc) if doc else None

    async def list_by_conversation(
        self,
        *,
        conversation_id: str,
        user_id: str,
        page: int,
        page_size: int,
    ) -> tuple[list[MessageDocument], int]:
        """Return paginated messages in stable chronological order."""
        query: dict[str, Any] = {"conversation_id": conversation_id, "user_id": user_id}
        skip = (page - 1) * page_size
        total = await self._collection.count_documents(query)
        cursor = (
            self._collection.find(query)
            .sort([("created_at", ASCENDING), ("_id", ASCENDING)])
            .skip(skip)
            .limit(page_size)
        )
        docs = await cursor.to_list(length=page_size)
        return [MessageDocument.from_mongo(doc) for doc in docs], int(total)

    async def list_recent_completed_window(
        self,
        *,
        conversation_id: str,
        user_id: str,
        limit: int,
    ) -> list[MessageDocument]:
        """Load the most recent completed user/assistant turns ordered oldest-to-newest."""
        if limit <= 0:
            return []
        cursor = (
            self._collection.find(
                {
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "status": "completed",
                }
            )
            .sort([("created_at", DESCENDING), ("_id", DESCENDING)])
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
        docs.reverse()
        return [MessageDocument.from_mongo(doc) for doc in docs]

    async def find_following_assistant_message(
        self,
        *,
        conversation_id: str,
        user_id: str,
        after_created_at: datetime,
    ) -> MessageDocument | None:
        """Find the assistant message created immediately after a given user message."""
        cursor = (
            self._collection.find(
                {
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "role": "assistant",
                    "created_at": {"$gte": after_created_at},
                }
            )
            .sort([("created_at", ASCENDING), ("_id", ASCENDING)])
            .limit(1)
        )
        docs = await cursor.to_list(length=1)
        return MessageDocument.from_mongo(docs[0]) if docs else None

    async def mark_citations_source_deleted(self, *, user_id: str, document_id: str) -> int:
        """Mark citations pointing to a deleted document and scrub source excerpts."""
        result = await self._collection.update_many(
            {"user_id": user_id, "citations.document_id": document_id},
            {
                "$set": {
                    "citations.$[elem].source_deleted": True,
                    "citations.$[elem].excerpt": "[Source document deleted]",
                }
            },
            array_filters=[{"elem.document_id": document_id}],
        )
        return int(result.modified_count)

    async def delete_by_conversation(self, *, conversation_id: str, user_id: str) -> int:
        """Delete all messages belonging to a user's conversation."""
        result = await self._collection.delete_many(
            {"conversation_id": conversation_id, "user_id": user_id}
        )
        return int(result.deleted_count)

    async def delete_by_conversation_ids(self, *, conversation_ids: list[str], user_id: str) -> int:
        """Delete all messages across multiple conversations owned by user_id."""
        if not conversation_ids:
            return 0
        result = await self._collection.delete_many(
            {"user_id": user_id, "conversation_id": {"$in": conversation_ids}}
        )
        return int(result.deleted_count)

    async def memory_window(
        self, conversation_id: str, user_id: str, after: str | None, before: str
    ) -> list[MessageDocument]:
        bounds = {"$lt": parse_object_id(before)}
        if after:
            bounds["$gt"] = parse_object_id(after)
        cursor = (
            self._collection.find(
                {
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "status": "completed",
                    "_id": bounds,
                }
            )
            .sort("_id", ASCENDING)
            .limit(64)
        )
        return [MessageDocument.from_mongo(doc) for doc in await cursor.to_list(length=64)]
