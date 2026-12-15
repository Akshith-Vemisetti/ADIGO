"""MongoDB persistence model for Phase 4 grounded chat conversations."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.user import ensure_utc

LLMProviderId = Literal["groq", "gemini"]


class ConversationDocument(BaseModel):
    """Persisted MongoDB representation of a collection-scoped chat conversation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    user_id: str
    collection_id: str
    title: str
    provider: LLMProviderId
    model: str
    selected_document_ids: list[str] = Field(default_factory=list)
    memory_summary: str = ""
    summary_cursor: str | None = None
    summary_updated_at: datetime | None = None
    summary_version: int = 0
    message_count: int = 0
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "ConversationDocument":
        """Convert a raw MongoDB document dictionary into ConversationDocument."""
        last_msg_raw = doc.get("last_message_at")
        return cls(
            id=str(doc["_id"]),
            user_id=str(doc["user_id"]),
            collection_id=str(doc["collection_id"]),
            title=str(doc["title"]),
            provider=doc["provider"],
            model=str(doc["model"]),
            memory_summary=doc.get("memory_summary", ""),
            summary_cursor=doc.get("summary_cursor"),
            summary_updated_at=doc.get("summary_updated_at"),
            summary_version=doc.get("summary_version", 0),
            selected_document_ids=[str(item) for item in doc.get("selected_document_ids", [])],
            message_count=int(doc.get("message_count", 0)),
            last_message_at=ensure_utc(last_msg_raw) if last_msg_raw is not None else None,
            created_at=ensure_utc(doc["created_at"]),
            updated_at=ensure_utc(doc["updated_at"]),
        )
