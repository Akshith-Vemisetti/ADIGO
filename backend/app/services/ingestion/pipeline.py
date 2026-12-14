"""End-to-end document ingestion pipeline executed by background workers."""

import time

import structlog

from app.core.config import Settings
from app.repositories.documents import DocumentRepository
from app.repositories.ingestion_jobs import IngestionJobRepository
from app.services.embeddings.base import EmbeddingProvider
from app.services.ingestion.chunker import StructureAwareChunker
from app.services.ingestion.cleaner import clean_parsed_units
from app.services.ingestion.errors import IngestionError
from app.services.ingestion.parsers import get_parser_for_extension
from app.services.storage.base import StorageBackend
from app.services.vector_store.qdrant_store import QdrantVectorStore

logger = structlog.get_logger("app.services.ingestion.pipeline")


class RetryableIngestionError(Exception):
    """Raised when a transient failure should be retried by the queue worker."""

    def __init__(self, code: str, message: str, attempt: int, max_attempts: int) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.attempt = attempt
        self.max_attempts = max_attempts


class DocumentIngestionPipeline:
    """Orchestrates parsing, cleaning, chunking, embedding, and Qdrant indexing."""

    def __init__(
        self,
        *,
        document_repo: DocumentRepository,
        job_repo: IngestionJobRepository,
        storage: StorageBackend,
        embedder: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        settings: Settings,
    ) -> None:
        self._documents = document_repo
        self._jobs = job_repo
        self._storage = storage
        self._embedder = embedder
        self._vector_store = vector_store
        self._settings = settings

    async def process(
        self,
        *,
        document_id: str,
        job_id: str,
        attempt: int = 1,
        worker_id: str = "arq-worker",
    ) -> None:
        """Execute ingestion for a queued document and update MongoDB + Qdrant state."""
        start_time = time.perf_counter()
        doc = await self._documents.get_by_id(document_id)
        if doc is None or doc.status == "deleting":
            logger.info("ingestion_skipped_missing_or_deleting", document_id=document_id)
            return

        job = await self._jobs.get_by_id(job_id)
        max_attempts = (
            job.max_attempts if job is not None else self._settings.INGESTION_MAX_ATTEMPTS
        )

        await self._documents.mark_processing(document_id)
        await self._jobs.mark_processing(job_id=job_id, worker_id=worker_id, attempt=attempt)

        try:
            if not await self._storage.exists(doc.storage_key):
                raise IngestionError(
                    "STORED_FILE_MISSING",
                    "The uploaded source file could not be located for processing.",
                    retryable=False,
                )

            parser = get_parser_for_extension(doc.file_extension)
            with self._storage.open_file(doc.storage_key) as stream:
                parse_result = parser.parse(stream)

            cleaned_units = clean_parsed_units(parse_result.units)
            if not cleaned_units:
                raise IngestionError(
                    "EMPTY_DOCUMENT",
                    "No meaningful text remained after document normalization.",
                    retryable=False,
                )

            chunker = StructureAwareChunker(
                token_counter=self._embedder.get_token_counter(),
                chunk_size_tokens=doc.chunking_config.chunk_size_tokens,
                chunk_overlap_tokens=doc.chunking_config.chunk_overlap_tokens,
                min_chunk_tokens=doc.chunking_config.min_chunk_tokens,
                model_max_tokens=doc.chunking_config.model_max_tokens,
            )
            chunks = chunker.chunk_units(
                units=cleaned_units,
                document_id=doc.id,
                user_id=doc.user_id,
                collection_id=doc.collection_id,
                source_name=doc.original_filename,
                file_type=doc.file_extension.lstrip("."),
            )
            if not chunks:
                raise IngestionError(
                    "EMPTY_DOCUMENT",
                    "Document produced zero indexable text chunks.",
                    retryable=False,
                )

            dense_vectors, sparse_vectors = await self._embedder.embed_documents(
                [chunk.text for chunk in chunks]
            )

            # Guarantee clean idempotent re-indexing without partial stale vectors
            await self._vector_store.delete_by_document(
                user_id=doc.user_id,
                document_id=doc.id,
            )
            await self._vector_store.upsert_chunks(
                chunks=chunks,
                dense_vectors=dense_vectors,
                sparse_vectors=sparse_vectors,
            )

            duration_ms = (time.perf_counter() - start_time) * 1000.0
            await self._documents.mark_completed(
                document_id=doc.id,
                page_count=parse_result.page_count,
                chunk_count=len(chunks),
            )
            await self._jobs.mark_completed(job_id=job_id, duration_ms=duration_ms)
            logger.info(
                "document_ingestion_completed",
                document_id=doc.id,
                job_id=job_id,
                page_count=parse_result.page_count,
                chunk_count=len(chunks),
                duration_ms=round(duration_ms, 2),
            )
        except IngestionError as exc:
            await self._cleanup_partial_vectors(user_id=doc.user_id, document_id=doc.id)
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            if exc.retryable and attempt < max_attempts:
                await self._jobs.mark_retrying(
                    job_id=job_id,
                    next_attempt=attempt + 1,
                    error_code=exc.code,
                    safe_error_message=exc.message,
                )
                raise RetryableIngestionError(exc.code, exc.message, attempt, max_attempts) from exc

            await self._documents.mark_failed(
                document_id=doc.id,
                error_code=exc.code,
                error_message=exc.message,
            )
            await self._jobs.mark_failed(
                job_id=job_id,
                duration_ms=duration_ms,
                error_code=exc.code,
                safe_error_message=exc.message,
            )
            logger.warning(
                "document_ingestion_failed",
                document_id=doc.id,
                job_id=job_id,
                error_code=exc.code,
            )
        except Exception as exc:
            await self._cleanup_partial_vectors(user_id=doc.user_id, document_id=doc.id)
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            safe_msg = "An internal error occurred while processing the document."
            logger.exception(
                "document_ingestion_unexpected_error",
                document_id=doc.id,
                job_id=job_id,
                exc_type=type(exc).__name__,
            )
            if attempt < max_attempts:
                await self._jobs.mark_retrying(
                    job_id=job_id,
                    next_attempt=attempt + 1,
                    error_code="INGESTION_ERROR",
                    safe_error_message=safe_msg,
                )
                raise RetryableIngestionError(
                    "INGESTION_ERROR", safe_msg, attempt, max_attempts
                ) from exc

            await self._documents.mark_failed(
                document_id=doc.id,
                error_code="INGESTION_ERROR",
                error_message=safe_msg,
            )
            await self._jobs.mark_failed(
                job_id=job_id,
                duration_ms=duration_ms,
                error_code="INGESTION_ERROR",
                safe_error_message=safe_msg,
            )

    async def _cleanup_partial_vectors(self, *, user_id: str, document_id: str) -> None:
        try:
            await self._vector_store.delete_by_document(
                user_id=user_id,
                document_id=document_id,
            )
        except Exception as exc:
            logger.warning(
                "partial_vector_cleanup_failed",
                document_id=document_id,
                exc_type=type(exc).__name__,
            )
