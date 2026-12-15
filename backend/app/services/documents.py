"""Document upload, listing, reprocessing, and deletion service."""

import math
from collections.abc import AsyncIterator

import structlog
from bson import ObjectId
from fastapi import UploadFile, status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.document import ChunkingConfigSnapshot, DocumentStatus
from app.repositories.collections import CollectionRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository, DocumentSortField
from app.repositories.ingestion_jobs import IngestionJobRepository
from app.repositories.messages import MessageRepository
from app.schemas.common import PaginationMeta
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
    DocumentUploadResponse,
    IngestionJobResponse,
    RejectedUploadItem,
    ReprocessResponse,
)
from app.services.ingestion.validator import (
    FileValidationError,
    sanitize_original_filename,
    validate_stored_file_structure,
    validate_upload_metadata,
)
from app.services.queue import IngestionQueue
from app.services.rag.retrieval_cache import RetrievalCache
from app.services.storage.base import StorageBackend
from app.services.vector_store.qdrant_store import QdrantVectorStore

logger = structlog.get_logger("app.services.documents")

_STREAM_CHUNK_BYTES = 65536


async def _iter_upload_chunks(upload: UploadFile) -> AsyncIterator[bytes]:
    while True:
        chunk = await upload.read(_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        yield chunk


class DocumentService:
    """Handles secure upload validation, queueing, status queries, reprocessing, and cleanup."""

    def __init__(
        self,
        *,
        collection_repo: CollectionRepository,
        document_repo: DocumentRepository,
        job_repo: IngestionJobRepository,
        conversation_repo: ConversationRepository | None = None,
        message_repo: MessageRepository | None = None,
        storage: StorageBackend,
        vector_store: QdrantVectorStore,
        queue: IngestionQueue,
        settings: Settings,
        retrieval_cache: RetrievalCache | None = None,
    ) -> None:
        self._collections = collection_repo
        self._documents = document_repo
        self._jobs = job_repo
        self._conversations = conversation_repo
        self._messages = message_repo
        self._storage = storage
        self._vector_store = vector_store
        self._queue = queue
        self._settings = settings
        self._retrieval_cache = retrieval_cache

    def _chunking_snapshot(self) -> ChunkingConfigSnapshot:
        return ChunkingConfigSnapshot(
            chunk_size_tokens=self._settings.CHUNK_SIZE_TOKENS,
            chunk_overlap_tokens=self._settings.CHUNK_OVERLAP_TOKENS,
            min_chunk_tokens=self._settings.MIN_CHUNK_TOKENS,
            model_max_tokens=self._settings.MODEL_MAX_TOKENS,
        )

    async def upload_documents(
        self,
        *,
        collection_id: str,
        user_id: str,
        files: list[UploadFile],
    ) -> DocumentUploadResponse:
        """Validate, stream-store, deduplicate, and enqueue a batch of uploaded files."""
        collection = await self._collections.get_by_id_for_user(
            collection_id=collection_id,
            user_id=user_id,
        )
        if collection is None:
            raise AppError(
                code="COLLECTION_NOT_FOUND",
                message="Knowledge collection not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        if not files:
            raise AppError(
                code="NO_FILES_PROVIDED",
                message="At least one file must be provided.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )

        if len(files) > self._settings.MAX_UPLOAD_FILES_PER_REQUEST:
            raise AppError(
                code="TOO_MANY_FILES",
                message=(
                    f"At most {self._settings.MAX_UPLOAD_FILES_PER_REQUEST} files may be "
                    "uploaded in a single request."
                ),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )

        accepted: list[DocumentResponse] = []
        rejected: list[RejectedUploadItem] = []

        for upload in files:
            display_name = sanitize_original_filename(upload.filename)
            stored_key: str | None = None
            try:
                meta = validate_upload_metadata(
                    raw_filename=upload.filename,
                    declared_mime_type=upload.content_type,
                )
                doc_oid = ObjectId()
                doc_id = str(doc_oid)

                stored = await self._storage.save_stream(
                    user_id=user_id,
                    collection_id=collection_id,
                    document_id=doc_id,
                    extension=meta.file_extension,
                    chunks=_iter_upload_chunks(upload),
                    max_size_bytes=self._settings.max_upload_file_size_bytes,
                )
                stored_key = stored.storage_key

                with self._storage.open_file(stored.storage_key) as stream:
                    validate_stored_file_structure(
                        stream=stream,
                        extension=meta.file_extension,
                        max_docx_uncompressed_bytes=self._settings.max_docx_uncompressed_bytes,
                    )

                duplicate = await self._documents.get_by_checksum(
                    user_id=user_id,
                    collection_id=collection_id,
                    checksum_sha256=stored.checksum_sha256,
                )
                if duplicate is not None:
                    await self._storage.delete(stored.storage_key)
                    stored_key = None
                    rejected.append(
                        RejectedUploadItem(
                            filename=meta.safe_display_name,
                            code="DUPLICATE_DOCUMENT",
                            message=(
                                f"File already exists in this collection as "
                                f"'{duplicate.original_filename}'."
                            ),
                            existing_document_id=duplicate.id,
                        )
                    )
                    continue

                doc = await self._documents.create(
                    document_id=doc_oid,
                    user_id=user_id,
                    collection_id=collection_id,
                    original_filename=meta.safe_display_name,
                    safe_storage_name=stored.safe_storage_name,
                    storage_key=stored.storage_key,
                    file_extension=meta.file_extension,
                    mime_type=meta.canonical_mime_type,
                    file_size_bytes=stored.file_size_bytes,
                    checksum_sha256=stored.checksum_sha256,
                    embedding_provider=self._settings.EMBEDDING_PROVIDER,
                    dense_embedding_model=self._settings.DENSE_EMBEDDING_MODEL,
                    sparse_embedding_model=self._settings.SPARSE_EMBEDDING_MODEL,
                    embedding_dimensions=self._settings.DENSE_EMBEDDING_DIMENSIONS,
                    chunking_config=self._chunking_snapshot(),
                    initial_status="uploaded",
                )
                await self._collections.adjust_document_count(
                    collection_id=collection_id,
                    user_id=user_id,
                    delta=1,
                )

                job = await self._jobs.create(
                    user_id=user_id,
                    collection_id=collection_id,
                    document_id=doc.id,
                    max_attempts=self._settings.INGESTION_MAX_ATTEMPTS,
                )

                try:
                    queued_doc = await self._documents.mark_queued(doc.id)
                    await self._queue.enqueue_ingestion(document_id=doc.id, job_id=job.id)
                    final_doc = queued_doc or doc
                except Exception as exc:
                    logger.warning(
                        "ingestion_enqueue_failed",
                        document_id=doc.id,
                        job_id=job.id,
                        exc_type=type(exc).__name__,
                    )
                    safe_msg = (
                        "Document was saved, but background queueing failed. "
                        "Use reprocess to retry."
                    )
                    await self._jobs.mark_failed(
                        job_id=job.id,
                        duration_ms=0.0,
                        error_code="QUEUE_UNAVAILABLE",
                        safe_error_message=safe_msg,
                    )
                    failed_doc = await self._documents.mark_failed(
                        document_id=doc.id,
                        error_code="QUEUE_UNAVAILABLE",
                        error_message=safe_msg,
                    )
                    final_doc = failed_doc or doc

                accepted.append(DocumentResponse.model_validate(final_doc))
                logger.info(
                    "document_uploaded",
                    user_id=user_id,
                    collection_id=collection_id,
                    document_id=final_doc.id,
                    status=final_doc.status,
                )
            except FileValidationError as exc:
                if stored_key is not None:
                    await self._storage.delete(stored_key)
                rejected.append(
                    RejectedUploadItem(
                        filename=display_name,
                        code=exc.code,
                        message=exc.message,
                    )
                )
            except AppError as exc:
                if stored_key is not None:
                    await self._storage.delete(stored_key)
                existing_id: str | None = None
                if exc.code == "DUPLICATE_DOCUMENT":
                    rejected.append(
                        RejectedUploadItem(
                            filename=display_name,
                            code=exc.code,
                            message=exc.message,
                            existing_document_id=existing_id,
                        )
                    )
                else:
                    rejected.append(
                        RejectedUploadItem(
                            filename=display_name,
                            code=exc.code,
                            message=exc.message,
                        )
                    )
            finally:
                await upload.close()

        return DocumentUploadResponse(accepted=accepted, rejected=rejected)

    async def list_documents(
        self,
        *,
        collection_id: str,
        user_id: str,
        page: int,
        page_size: int,
        status_filter: DocumentStatus | None = None,
        sort_by: DocumentSortField = "created_at",
    ) -> DocumentListResponse:
        """List documents in a user-owned collection."""
        collection = await self._collections.get_by_id_for_user(
            collection_id=collection_id,
            user_id=user_id,
        )
        if collection is None:
            raise AppError(
                code="COLLECTION_NOT_FOUND",
                message="Knowledge collection not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        items, total = await self._documents.list_by_collection(
            user_id=user_id,
            collection_id=collection_id,
            page=page,
            page_size=page_size,
            status_filter=status_filter,
            sort_by=sort_by,
        )
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        return DocumentListResponse(
            items=[DocumentResponse.model_validate(item) for item in items],
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total=total,
                total_pages=total_pages,
                has_next=page < total_pages,
                has_prev=page > 1 and total_pages > 0,
            ),
        )

    async def get_document(self, *, document_id: str, user_id: str) -> DocumentResponse:
        """Return safe metadata for a user-owned document or 404."""
        doc = await self._documents.get_by_id_for_user(
            document_id=document_id,
            user_id=user_id,
        )
        if doc is None or doc.status == "deleting":
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message="Document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        return DocumentResponse.model_validate(doc)

    async def reprocess_document(self, *, document_id: str, user_id: str) -> ReprocessResponse:
        """Remove prior vectors, reset status, and enqueue a fresh ingestion job."""
        existing = await self._documents.get_by_id_for_user(
            document_id=document_id,
            user_id=user_id,
        )
        if existing is None or existing.status == "deleting":
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message="Document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        if existing.status in {"queued", "processing"}:
            raise AppError(
                code="DOCUMENT_ALREADY_PROCESSING",
                message="Document is already queued or being processed.",
                status_code=status.HTTP_409_CONFLICT,
            )

        if not await self._storage.exists(existing.storage_key):
            raise AppError(
                code="STORED_FILE_MISSING",
                message="Original uploaded file is no longer available for reprocessing.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        try:
            await self._vector_store.delete_by_document(
                user_id=user_id,
                document_id=existing.id,
            )
        except Exception as exc:
            raise AppError(
                code="VECTOR_CLEANUP_FAILED",
                message="Unable to clean up previous vectors before reprocessing.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

        claimed = await self._documents.try_claim_for_reprocess(
            document_id=existing.id,
            user_id=user_id,
            embedding_provider=self._settings.EMBEDDING_PROVIDER,
            dense_embedding_model=self._settings.DENSE_EMBEDDING_MODEL,
            sparse_embedding_model=self._settings.SPARSE_EMBEDDING_MODEL,
            embedding_dimensions=self._settings.DENSE_EMBEDDING_DIMENSIONS,
            chunking_config=self._chunking_snapshot(),
        )
        if claimed is None:
            raise AppError(
                code="DOCUMENT_ALREADY_PROCESSING",
                message="Document is already queued or being processed.",
                status_code=status.HTTP_409_CONFLICT,
            )

        job = await self._jobs.create(
            user_id=user_id,
            collection_id=claimed.collection_id,
            document_id=claimed.id,
            max_attempts=self._settings.INGESTION_MAX_ATTEMPTS,
        )

        try:
            await self._queue.enqueue_ingestion(document_id=claimed.id, job_id=job.id)
        except Exception as exc:
            safe_msg = "Failed to enqueue document for reprocessing."
            await self._jobs.mark_failed(
                job_id=job.id,
                duration_ms=0.0,
                error_code="QUEUE_UNAVAILABLE",
                safe_error_message=safe_msg,
            )
            await self._documents.mark_failed(
                document_id=claimed.id,
                error_code="QUEUE_UNAVAILABLE",
                error_message=safe_msg,
            )
            raise AppError(
                code="QUEUE_UNAVAILABLE",
                message=safe_msg,
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

        if self._retrieval_cache is not None:
            await self._retrieval_cache.invalidate_collection(
                user_id=user_id, collection_id=claimed.collection_id
            )
        logger.info(
            "document_reprocess_queued", user_id=user_id, document_id=claimed.id, job_id=job.id
        )
        return ReprocessResponse(
            document=DocumentResponse.model_validate(claimed),
            job=IngestionJobResponse.model_validate(job),
        )

    async def delete_document(self, *, document_id: str, user_id: str) -> None:
        """Remove Qdrant vectors, stored file, jobs, document record, and update count."""
        doc = await self._documents.get_by_id_for_user(
            document_id=document_id,
            user_id=user_id,
        )
        if doc is None:
            raise AppError(
                code="DOCUMENT_NOT_FOUND",
                message="Document not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        was_already_deleting = doc.status == "deleting"
        if not was_already_deleting:
            await self._documents.mark_deleting(document_id=doc.id, user_id=user_id)

        try:
            await self._vector_store.delete_by_document(
                user_id=user_id,
                document_id=doc.id,
            )
        except Exception as exc:
            raise AppError(
                code="VECTOR_CLEANUP_FAILED",
                message="Failed to remove document vectors from Qdrant. Please retry.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc

        await self._storage.delete(doc.storage_key)
        await self._jobs.delete_by_document(document_id=doc.id, user_id=user_id)
        if self._conversations is not None:
            await self._conversations.remove_document_from_filters(
                user_id=user_id,
                collection_id=doc.collection_id,
                document_id=doc.id,
            )
        if self._messages is not None:
            await self._messages.mark_citations_source_deleted(
                user_id=user_id,
                document_id=doc.id,
            )
        if self._retrieval_cache is not None:
            await self._retrieval_cache.invalidate_collection(
                user_id=user_id, collection_id=doc.collection_id
            )
        deleted = await self._documents.delete_for_user(document_id=doc.id, user_id=user_id)

        if deleted and not was_already_deleting:
            await self._collections.adjust_document_count(
                collection_id=doc.collection_id,
                user_id=user_id,
                delta=-1,
            )

        logger.info(
            "document_deleted",
            user_id=user_id,
            collection_id=doc.collection_id,
            document_id=doc.id,
        )
