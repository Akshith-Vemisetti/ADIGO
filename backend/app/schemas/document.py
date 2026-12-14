"""Document and ingestion job Pydantic response schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.document import ChunkingConfigSnapshot, DocumentStatus
from app.models.ingestion_job import IngestionJobStatus
from app.schemas.common import PaginationMeta


class DocumentResponse(BaseModel):
    """Publicly safe document metadata (never exposes internal storage paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    collection_id: str
    original_filename: str
    file_extension: str
    mime_type: str
    file_size_bytes: int
    checksum_sha256: str
    page_count: int | None
    chunk_count: int
    status: DocumentStatus
    error_code: str | None
    error_message: str | None
    embedding_provider: str
    dense_embedding_model: str
    sparse_embedding_model: str
    embedding_dimensions: int
    chunking_config: ChunkingConfigSnapshot
    created_at: datetime
    updated_at: datetime
    processing_started_at: datetime | None
    processing_completed_at: datetime | None


class RejectedUploadItem(BaseModel):
    """Per-file validation or duplicate rejection detail during upload."""

    filename: str
    code: str
    message: str
    existing_document_id: str | None = None


class DocumentUploadResponse(BaseModel):
    """Mixed-batch upload summary distinguishing accepted and rejected files."""

    accepted: list[DocumentResponse]
    rejected: list[RejectedUploadItem]


class DocumentListResponse(BaseModel):
    """Paginated list of user-owned documents inside a collection."""

    items: list[DocumentResponse]
    pagination: PaginationMeta


class IngestionJobResponse(BaseModel):
    """Safe background ingestion job status representation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    document_id: str
    status: IngestionJobStatus
    attempt: int
    max_attempts: int
    queued_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    duration_ms: float | None
    error_code: str | None
    safe_error_message: str | None


class ReprocessResponse(BaseModel):
    """Response returned when document reprocessing is queued."""

    document: DocumentResponse
    job: IngestionJobResponse
