"""User persistence model and UTC timestamp helpers."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class UserDocument(BaseModel):
    """Domain representation of a persisted user document in MongoDB."""

    id: str
    email: str
    email_normalized: str
    password_hash: str
    full_name: str
    is_active: bool = True
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "UserDocument":
        """Construct a UserDocument from a raw MongoDB document."""
        return cls(
            id=str(doc["_id"]),
            email=str(doc["email"]),
            email_normalized=str(doc["email_normalized"]),
            password_hash=str(doc["password_hash"]),
            full_name=str(doc["full_name"]),
            is_active=bool(doc.get("is_active", True)),
            created_at=ensure_utc(doc["created_at"]),
            updated_at=ensure_utc(doc["updated_at"]),
        )
