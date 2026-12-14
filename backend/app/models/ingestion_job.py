"""Ingestion job persistence model."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

from app.models.user import ensure_utc

IngestionJobStatus = Literal["queued", "processing", "retrying", "completed", "failed"]


class IngestionJobRecord(BaseModel):
    """Domain representation of a background ingestion job in MongoDB."""

    id: str
    user_id: str
    collection_id: str
    document_id: str
    status: IngestionJobStatus = "queued"
    attempt: int = 1
    max_attempts: int = 3
    queued_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_ms: float | None = None
    worker_id: str | None = None
    error_code: str | None = None
    safe_error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "IngestionJobRecord":
        """Construct an IngestionJobRecord from a raw MongoDB document."""
        started = doc.get("started_at")
        completed = doc.get("completed_at")
        return cls(
            id=str(doc["_id"]),
            user_id=str(doc["user_id"]),
            collection_id=str(doc["collection_id"]),
            document_id=str(doc["document_id"]),
            status=doc["status"],
            attempt=int(doc.get("attempt", 1)),
            max_attempts=int(doc.get("max_attempts", 3)),
            queued_at=ensure_utc(doc["queued_at"]),
            started_at=ensure_utc(started) if isinstance(started, datetime) else None,
            completed_at=ensure_utc(completed) if isinstance(completed, datetime) else None,
            duration_ms=float(doc["duration_ms"]) if doc.get("duration_ms") is not None else None,
            worker_id=str(doc["worker_id"]) if doc.get("worker_id") is not None else None,
            error_code=str(doc["error_code"]) if doc.get("error_code") is not None else None,
            safe_error_message=(
                str(doc["safe_error_message"])
                if doc.get("safe_error_message") is not None
                else None
            ),
            created_at=ensure_utc(doc["created_at"]),
            updated_at=ensure_utc(doc["updated_at"]),
        )
