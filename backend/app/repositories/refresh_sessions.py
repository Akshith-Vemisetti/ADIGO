"""MongoDB repository for refresh-token sessions."""

from datetime import UTC, datetime
from typing import Any

from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase

from app.models.refresh_session import RefreshSessionDocument


class RefreshSessionRepository:
    """Data-access layer for the 'refresh_sessions' collection."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["refresh_sessions"]

    async def create(
        self,
        *,
        user_id: str,
        token_hash: str,
        token_family: str,
        expires_at: datetime,
        user_agent: str | None = None,
    ) -> RefreshSessionDocument:
        """Persist a newly issued hashed refresh-token session."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "user_id": user_id,
            "token_hash": token_hash,
            "token_family": token_family,
            "expires_at": expires_at,
            "created_at": now,
            "last_used_at": None,
            "revoked_at": None,
            "user_agent": user_agent[:256] if user_agent else None,
        }
        result = await self._collection.insert_one(payload)
        payload["_id"] = result.inserted_id
        return RefreshSessionDocument.from_mongo(payload)

    async def get_by_token_hash(self, token_hash: str) -> RefreshSessionDocument | None:
        """Retrieve a session record by SHA-256 token hash."""
        doc = await self._collection.find_one({"token_hash": token_hash})
        return RefreshSessionDocument.from_mongo(doc) if doc else None

    async def consume_for_rotation(self, token_hash: str) -> RefreshSessionDocument | None:
        """Atomically mark an unrevoked, unexpired session as rotated/revoked."""
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {
                "token_hash": token_hash,
                "revoked_at": None,
                "expires_at": {"$gt": now},
            },
            {"$set": {"revoked_at": now, "last_used_at": now}},
            return_document=ReturnDocument.AFTER,
        )
        return RefreshSessionDocument.from_mongo(doc) if doc else None

    async def revoke_by_token_hash(self, token_hash: str) -> bool:
        """Revoke a single active refresh session if not already revoked."""
        now = datetime.now(UTC)
        result = await self._collection.update_one(
            {"token_hash": token_hash, "revoked_at": None},
            {"$set": {"revoked_at": now}},
        )
        return result.modified_count > 0

    async def revoke_family(self, token_family: str) -> int:
        """Revoke all active sessions in a token family upon reuse detection."""
        now = datetime.now(UTC)
        result = await self._collection.update_many(
            {"token_family": token_family, "revoked_at": None},
            {"$set": {"revoked_at": now}},
        )
        return int(result.modified_count)

    async def revoke_all_for_user(self, user_id: str) -> int:
        """Revoke every active refresh session belonging to a user."""
        now = datetime.now(UTC)
        result = await self._collection.update_many(
            {"user_id": user_id, "revoked_at": None},
            {"$set": {"revoked_at": now}},
        )
        return int(result.modified_count)
