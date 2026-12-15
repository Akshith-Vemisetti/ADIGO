"""MongoDB repository for Phase 4 collection-scoped conversations."""

from datetime import UTC, datetime
from typing import Any

from pymongo import DESCENDING, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase

from app.models.conversation import ConversationDocument, LLMProviderId
from app.repositories.users import parse_object_id


class ConversationRepository:
    """Data-access layer for the 'conversations' collection with strict user scoping."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["conversations"]

    async def create(
        self,
        *,
        user_id: str,
        collection_id: str,
        title: str,
        provider: LLMProviderId,
        model: str,
        selected_document_ids: list[str],
    ) -> ConversationDocument:
        """Create a new conversation belonging to user_id inside collection_id."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "user_id": user_id,
            "collection_id": collection_id,
            "title": title,
            "provider": provider,
            "model": model,
            "selected_document_ids": list(selected_document_ids),
            "message_count": 0,
            "last_message_at": None,
            "created_at": now,
            "updated_at": now,
        }
        result = await self._collection.insert_one(payload)
        payload["_id"] = result.inserted_id
        return ConversationDocument.from_mongo(payload)

    async def list_by_collection(
        self,
        *,
        user_id: str,
        collection_id: str,
        page: int,
        page_size: int,
    ) -> tuple[list[ConversationDocument], int]:
        """Return paginated conversations for user_id in collection_id sorted by recent activity."""
        query: dict[str, Any] = {"user_id": user_id, "collection_id": collection_id}
        skip = (page - 1) * page_size
        total = await self._collection.count_documents(query)
        cursor = (
            self._collection.find(query)
            .sort(
                [("last_message_at", DESCENDING), ("updated_at", DESCENDING), ("_id", DESCENDING)]
            )
            .skip(skip)
            .limit(page_size)
        )
        docs = await cursor.to_list(length=page_size)
        return [ConversationDocument.from_mongo(doc) for doc in docs], int(total)

    async def list_recent_by_user(
        self,
        *,
        user_id: str,
        page: int,
        page_size: int,
    ) -> tuple[list[ConversationDocument], int]:
        """Return paginated recent conversations across all collections owned by user_id."""
        query: dict[str, Any] = {"user_id": user_id}
        skip = (page - 1) * page_size
        total = await self._collection.count_documents(query)
        cursor = (
            self._collection.find(query)
            .sort(
                [("last_message_at", DESCENDING), ("updated_at", DESCENDING), ("_id", DESCENDING)]
            )
            .skip(skip)
            .limit(page_size)
        )
        docs = await cursor.to_list(length=page_size)
        return [ConversationDocument.from_mongo(doc) for doc in docs], int(total)

    async def get_by_id_for_user(
        self, *, conversation_id: str, user_id: str
    ) -> ConversationDocument | None:
        """Fetch a conversation only if it belongs to user_id."""
        oid = parse_object_id(conversation_id)
        if oid is None:
            return None
        doc = await self._collection.find_one({"_id": oid, "user_id": user_id})
        return ConversationDocument.from_mongo(doc) if doc else None

    async def update_for_user(
        self,
        *,
        conversation_id: str,
        user_id: str,
        updates: dict[str, Any],
    ) -> ConversationDocument | None:
        """Update permitted mutable fields on a user-owned conversation."""
        oid = parse_object_id(conversation_id)
        if oid is None:
            return None
        safe_updates = {**updates, "updated_at": datetime.now(UTC)}
        doc = await self._collection.find_one_and_update(
            {"_id": oid, "user_id": user_id},
            {"$set": safe_updates},
            return_document=ReturnDocument.AFTER,
        )
        return ConversationDocument.from_mongo(doc) if doc else None

    async def record_message_activity(
        self,
        *,
        conversation_id: str,
        user_id: str,
        message_delta: int,
        new_title: str | None = None,
    ) -> ConversationDocument | None:
        """Update message count, activity timestamps, and optional initial title."""
        oid = parse_object_id(conversation_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        set_fields: dict[str, Any] = {"last_message_at": now, "updated_at": now}
        if new_title is not None:
            set_fields["title"] = new_title

        update_doc: dict[str, Any] = {"$set": set_fields}
        if message_delta != 0:
            update_doc["$inc"] = {"message_count": message_delta}

        doc = await self._collection.find_one_and_update(
            {"_id": oid, "user_id": user_id},
            update_doc,
            return_document=ReturnDocument.AFTER,
        )
        return ConversationDocument.from_mongo(doc) if doc else None

    async def remove_document_from_filters(
        self,
        *,
        user_id: str,
        collection_id: str,
        document_id: str,
    ) -> None:
        """Remove a deleted document ID from conversation selected_document_ids filters."""
        await self._collection.update_many(
            {
                "user_id": user_id,
                "collection_id": collection_id,
                "selected_document_ids": document_id,
            },
            {
                "$pull": {"selected_document_ids": document_id},
                "$set": {"updated_at": datetime.now(UTC)},
            },
        )

    async def delete_for_user(self, *, conversation_id: str, user_id: str) -> bool:
        """Delete a conversation only if it belongs to user_id."""
        oid = parse_object_id(conversation_id)
        if oid is None:
            return False
        result = await self._collection.delete_one({"_id": oid, "user_id": user_id})
        return result.deleted_count > 0

    async def list_ids_by_collection(self, *, user_id: str, collection_id: str) -> list[str]:
        """Return all conversation IDs belonging to user_id in collection_id."""
        cursor = self._collection.find(
            {"user_id": user_id, "collection_id": collection_id},
            {"_id": 1},
        )
        docs = await cursor.to_list(length=None)
        return [str(doc["_id"]) for doc in docs]

    async def delete_by_collection(self, *, user_id: str, collection_id: str) -> int:
        """Delete all conversations in a collection owned by user_id."""
        result = await self._collection.delete_many(
            {"user_id": user_id, "collection_id": collection_id}
        )
        return int(result.deleted_count)

    async def advance_memory(
        self, conversation: ConversationDocument, cursor: str, summary: str
    ) -> None:
        await self._collection.update_one(
            {
                "_id": parse_object_id(conversation.id),
                "user_id": conversation.user_id,
                "collection_id": conversation.collection_id,
                "summary_cursor": conversation.summary_cursor,
            },
            {
                "$set": {
                    "memory_summary": summary,
                    "summary_cursor": cursor,
                    "summary_updated_at": datetime.now(UTC),
                },
                "$inc": {"summary_version": 1},
            },
        )
