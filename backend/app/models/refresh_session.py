"""Refresh session persistence model."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.models.user import ensure_utc


class RefreshSessionDocument(BaseModel):
    """Domain representation of a persisted refresh-token session."""

    id: str
    user_id: str
    token_hash: str
    token_family: str
    expires_at: datetime
    created_at: datetime
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    user_agent: str | None = None

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "RefreshSessionDocument":
        """Construct a RefreshSessionDocument from a raw MongoDB document."""
        last_used = doc.get("last_used_at")
        revoked = doc.get("revoked_at")
        return cls(
            id=str(doc["_id"]),
            user_id=str(doc["user_id"]),
            token_hash=str(doc["token_hash"]),
            token_family=str(doc["token_family"]),
            expires_at=ensure_utc(doc["expires_at"]),
            created_at=ensure_utc(doc["created_at"]),
            last_used_at=ensure_utc(last_used) if isinstance(last_used, datetime) else None,
            revoked_at=ensure_utc(revoked) if isinstance(revoked, datetime) else None,
            user_agent=str(doc["user_agent"]) if doc.get("user_agent") else None,
        )
