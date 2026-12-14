"""Document persistence model."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

from app.models.user import ensure_utc

DocumentStatus = Literal["uploaded", "queued", "processing", "completed", "failed", "deleting"]


class ChunkingConfigSnapshot(BaseModel):
    """Snapshot of chunking parameters used to process a document."""

    chunk_size_tokens: int
    chunk_overlap_tokens: int
    min_chunk_tokens: int
    model_max_tokens: int


class DocumentRecord(BaseModel):
    """Domain representation of a document record in MongoDB."""

    id: str
    user_id: str
    collection_id: str
    original_filename: str
    safe_storage_name: str
    storage_key: str
    file_extension: str
    mime_type: str
    file_size_bytes: int
    checksum_sha256: str
    page_count: int | None = None
    chunk_count: int = 0
    status: DocumentStatus = "uploaded"
    error_code: str | None = None
    error_message: str | None = None
    embedding_provider: str
    dense_embedding_model: str
    sparse_embedding_model: str
    embedding_dimensions: int
    chunking_config: ChunkingConfigSnapshot
    created_at: datetime
    updated_at: datetime
    processing_started_at: datetime | None = None
    processing_completed_at: datetime | None = None

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "DocumentRecord":
        """Construct a DocumentRecord from a raw MongoDB document."""
        started = doc.get("processing_started_at")
        completed = doc.get("processing_completed_at")
        return cls(
            id=str(doc["_id"]),
            user_id=str(doc["user_id"]),
            collection_id=str(doc["collection_id"]),
            original_filename=str(doc["original_filename"]),
            safe_storage_name=str(doc["safe_storage_name"]),
            storage_key=str(doc["storage_key"]),
            file_extension=str(doc["file_extension"]),
            mime_type=str(doc["mime_type"]),
            file_size_bytes=int(doc["file_size_bytes"]),
            checksum_sha256=str(doc["checksum_sha256"]),
            page_count=int(doc["page_count"]) if doc.get("page_count") is not None else None,
            chunk_count=int(doc.get("chunk_count", 0)),
            status=doc["status"],
            error_code=str(doc["error_code"]) if doc.get("error_code") is not None else None,
            error_message=(
                str(doc["error_message"]) if doc.get("error_message") is not None else None
            ),
            embedding_provider=str(doc["embedding_provider"]),
            dense_embedding_model=str(doc["dense_embedding_model"]),
            sparse_embedding_model=str(doc["sparse_embedding_model"]),
            embedding_dimensions=int(doc["embedding_dimensions"]),
            chunking_config=ChunkingConfigSnapshot.model_validate(doc["chunking_config"]),
            created_at=ensure_utc(doc["created_at"]),
            updated_at=ensure_utc(doc["updated_at"]),
            processing_started_at=(ensure_utc(started) if isinstance(started, datetime) else None),
            processing_completed_at=(
                ensure_utc(completed) if isinstance(completed, datetime) else None
            ),
        )
