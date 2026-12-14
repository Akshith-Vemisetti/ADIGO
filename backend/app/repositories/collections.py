"""MongoDB repository for user-owned knowledge collections."""

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pymongo import ASCENDING, DESCENDING, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase

from app.models.collection import CollectionDocument
from app.repositories.users import parse_object_id

SortField = Literal["updated_at", "created_at", "name"]


class CollectionRepository:
    """Data-access layer for the 'collections' collection with strict user scoping."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["collections"]

    async def create(
        self,
        *,
        user_id: str,
        name: str,
        description: str | None,
    ) -> CollectionDocument:
        """Create a new knowledge collection owned by user_id."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "user_id": user_id,
            "name": name,
            "description": description,
            "document_count": 0,
            "created_at": now,
            "updated_at": now,
        }
        result = await self._collection.insert_one(payload)
        payload["_id"] = result.inserted_id
        return CollectionDocument.from_mongo(payload)

    async def list_by_user(
        self,
        *,
        user_id: str,
        page: int,
        page_size: int,
        search: str | None = None,
        sort_by: SortField = "updated_at",
    ) -> tuple[list[CollectionDocument], int]:
        """Return paginated collections belonging exclusively to user_id."""
        query: dict[str, Any] = {"user_id": user_id}
        if search and search.strip():
            escaped = re.escape(search.strip())
            query["name"] = {"$regex": escaped, "$options": "i"}

        sort_direction = ASCENDING if sort_by == "name" else DESCENDING
        skip = (page - 1) * page_size

        total = await self._collection.count_documents(query)
        cursor = (
            self._collection.find(query)
            .sort([(sort_by, sort_direction), ("_id", DESCENDING)])
            .skip(skip)
            .limit(page_size)
        )
        docs = await cursor.to_list(length=page_size)
        return [CollectionDocument.from_mongo(doc) for doc in docs], int(total)

    async def get_by_id_for_user(
        self, *, collection_id: str, user_id: str
    ) -> CollectionDocument | None:
        """Fetch a single collection only if it belongs to user_id."""
        oid = parse_object_id(collection_id)
        if oid is None:
            return None
        doc = await self._collection.find_one({"_id": oid, "user_id": user_id})
        return CollectionDocument.from_mongo(doc) if doc else None

    async def update_for_user(
        self,
        *,
        collection_id: str,
        user_id: str,
        updates: dict[str, Any],
    ) -> CollectionDocument | None:
        """Update permitted fields on a collection owned by user_id."""
        oid = parse_object_id(collection_id)
        if oid is None:
            return None
        safe_updates = {**updates, "updated_at": datetime.now(UTC)}
        doc = await self._collection.find_one_and_update(
            {"_id": oid, "user_id": user_id},
            {"$set": safe_updates},
            return_document=ReturnDocument.AFTER,
        )
        return CollectionDocument.from_mongo(doc) if doc else None

    async def delete_for_user(self, *, collection_id: str, user_id: str) -> bool:
        """Delete a collection only if it belongs to user_id."""
        oid = parse_object_id(collection_id)
        if oid is None:
            return False
        result = await self._collection.delete_one({"_id": oid, "user_id": user_id})
        return result.deleted_count > 0

    async def adjust_document_count(self, *, collection_id: str, user_id: str, delta: int) -> None:
        """Atomically adjust document_count while preventing negative counts."""
        if delta == 0:
            return
        oid = parse_object_id(collection_id)
        if oid is None:
            return
        now = datetime.now(UTC)

        if delta > 0:
            await self._collection.update_one(
                {"_id": oid, "user_id": user_id},
                {"$inc": {"document_count": delta}, "$set": {"updated_at": now}},
            )
            return

        result = await self._collection.update_one(
            {"_id": oid, "user_id": user_id, "document_count": {"$gte": -delta}},
            {"$inc": {"document_count": delta}, "$set": {"updated_at": now}},
        )
        if result.matched_count == 0:
            await self._collection.update_one(
                {"_id": oid, "user_id": user_id},
                {"$set": {"document_count": 0, "updated_at": now}},
            )

    async def set_document_count(self, *, collection_id: str, user_id: str, count: int) -> None:
        """Reconcile document_count to a non-negative integer."""
        oid = parse_object_id(collection_id)
        if oid is None:
            return
        await self._collection.update_one(
            {"_id": oid, "user_id": user_id},
            {"$set": {"document_count": max(0, count), "updated_at": datetime.now(UTC)}},
        )
