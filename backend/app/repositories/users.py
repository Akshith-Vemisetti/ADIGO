"""MongoDB repository for user records."""

from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import status
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.core.exceptions import AppError
from app.models.user import UserDocument


def parse_object_id(value: str) -> ObjectId | None:
    """Safely parse a hex string into an ObjectId, returning None if invalid."""
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        return None


class UserRepository:
    """Data-access layer for the 'users' collection."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["users"]

    async def create(
        self,
        *,
        email: str,
        email_normalized: str,
        password_hash: str,
        full_name: str,
    ) -> UserDocument:
        """Insert a new user document, enforcing unique normalized email."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "email": email,
            "email_normalized": email_normalized,
            "password_hash": password_hash,
            "full_name": full_name,
            "is_active": True,
            "created_at": now,
            "updated_at": now,
        }
        try:
            result = await self._collection.insert_one(payload)
        except DuplicateKeyError as exc:
            raise AppError(
                code="EMAIL_ALREADY_REGISTERED",
                message="An account with this email is already registered.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc

        payload["_id"] = result.inserted_id
        return UserDocument.from_mongo(payload)

    async def get_by_email_normalized(self, email_normalized: str) -> UserDocument | None:
        """Find a user by normalized lowercase email."""
        doc = await self._collection.find_one({"email_normalized": email_normalized})
        return UserDocument.from_mongo(doc) if doc else None

    async def get_by_id(self, user_id: str) -> UserDocument | None:
        """Find a user by stringified ObjectId."""
        oid = parse_object_id(user_id)
        if oid is None:
            return None
        doc = await self._collection.find_one({"_id": oid})
        return UserDocument.from_mongo(doc) if doc else None

    async def update_profile(self, user_id: str, *, full_name: str) -> UserDocument | None:
        """Update permitted profile fields for a user."""
        oid = parse_object_id(user_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid},
            {"$set": {"full_name": full_name, "updated_at": now}},
            return_document=ReturnDocument.AFTER,
        )
        return UserDocument.from_mongo(doc) if doc else None

    async def update_password_hash(self, user_id: str, *, password_hash: str) -> None:
        """Persist an upgraded password hash after successful verification."""
        oid = parse_object_id(user_id)
        if oid is None:
            return
        await self._collection.update_one(
            {"_id": oid},
            {"$set": {"password_hash": password_hash, "updated_at": datetime.now(UTC)}},
        )
