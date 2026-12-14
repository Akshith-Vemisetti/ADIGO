"""Knowledge collection persistence model."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.models.user import ensure_utc


class CollectionDocument(BaseModel):
    """Domain representation of a user-owned knowledge collection."""

    id: str
    user_id: str
    name: str
    description: str | None = None
    document_count: int = 0
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "CollectionDocument":
        """Construct a CollectionDocument from a raw MongoDB document."""
        return cls(
            id=str(doc["_id"]),
            user_id=str(doc["user_id"]),
            name=str(doc["name"]),
            description=str(doc["description"]) if doc.get("description") is not None else None,
            document_count=int(doc.get("document_count", 0)),
            created_at=ensure_utc(doc["created_at"]),
            updated_at=ensure_utc(doc["updated_at"]),
        )
