"""MongoDB repository for uploaded document records."""

from datetime import UTC, datetime
from typing import Any, Literal

from bson import ObjectId
from fastapi import status
from pymongo import ASCENDING, DESCENDING, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.core.exceptions import AppError
from app.models.document import ChunkingConfigSnapshot, DocumentRecord, DocumentStatus
from app.repositories.users import parse_object_id

DocumentSortField = Literal["created_at", "updated_at", "original_filename"]


class DocumentRepository:
    """Data-access layer for the 'documents' collection with strict user isolation."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["documents"]

    async def get_by_checksum(
        self,
        *,
        user_id: str,
        collection_id: str,
        checksum_sha256: str,
    ) -> DocumentRecord | None:
        """Find an existing non-deleting document in the same collection with matching SHA-256."""
        doc = await self._collection.find_one(
            {
                "user_id": user_id,
                "collection_id": collection_id,
                "checksum_sha256": checksum_sha256,
                "status": {"$ne": "deleting"},
            }
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def create(
        self,
        *,
        document_id: ObjectId,
        user_id: str,
        collection_id: str,
        original_filename: str,
        safe_storage_name: str,
        storage_key: str,
        file_extension: str,
        mime_type: str,
        file_size_bytes: int,
        checksum_sha256: str,
        embedding_provider: str,
        dense_embedding_model: str,
        sparse_embedding_model: str,
        embedding_dimensions: int,
        chunking_config: ChunkingConfigSnapshot,
        initial_status: DocumentStatus = "uploaded",
    ) -> DocumentRecord:
        """Insert a document record using pre-generated ObjectId."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "_id": document_id,
            "user_id": user_id,
            "collection_id": collection_id,
            "original_filename": original_filename,
            "safe_storage_name": safe_storage_name,
            "storage_key": storage_key,
            "file_extension": file_extension,
            "mime_type": mime_type,
            "file_size_bytes": file_size_bytes,
            "checksum_sha256": checksum_sha256,
            "page_count": None,
            "chunk_count": 0,
            "status": initial_status,
            "error_code": None,
            "error_message": None,
            "embedding_provider": embedding_provider,
            "dense_embedding_model": dense_embedding_model,
            "sparse_embedding_model": sparse_embedding_model,
            "embedding_dimensions": embedding_dimensions,
            "chunking_config": chunking_config.model_dump(),
            "created_at": now,
            "updated_at": now,
            "processing_started_at": None,
            "processing_completed_at": None,
        }
        try:
            await self._collection.insert_one(payload)
        except DuplicateKeyError as exc:
            raise AppError(
                code="DUPLICATE_DOCUMENT",
                message="This document has already been uploaded to this collection.",
                status_code=status.HTTP_409_CONFLICT,
            ) from exc

        return DocumentRecord.from_mongo(payload)

    async def list_by_collection(
        self,
        *,
        user_id: str,
        collection_id: str,
        page: int,
        page_size: int,
        status_filter: DocumentStatus | None = None,
        sort_by: DocumentSortField = "created_at",
    ) -> tuple[list[DocumentRecord], int]:
        """Return paginated documents scoped strictly to user_id and collection_id."""
        query: dict[str, Any] = {
            "user_id": user_id,
            "collection_id": collection_id,
            "status": {"$ne": "deleting"},
        }
        if status_filter is not None:
            query["status"] = status_filter

        direction = ASCENDING if sort_by == "original_filename" else DESCENDING
        skip = (page - 1) * page_size

        total = await self._collection.count_documents(query)
        cursor = (
            self._collection.find(query)
            .sort([(sort_by, direction), ("_id", DESCENDING)])
            .skip(skip)
            .limit(page_size)
        )
        docs = await cursor.to_list(length=page_size)
        return [DocumentRecord.from_mongo(doc) for doc in docs], int(total)

    async def list_all_in_collection_for_user(
        self, *, user_id: str, collection_id: str
    ) -> list[DocumentRecord]:
        """Return all documents in a collection owned by user_id (used for cascade deletion)."""
        cursor = self._collection.find({"user_id": user_id, "collection_id": collection_id})
        docs = await cursor.to_list(length=None)
        return [DocumentRecord.from_mongo(doc) for doc in docs]

    async def list_completed_in_collection_for_user(
        self,
        *,
        user_id: str,
        collection_id: str,
        document_ids: list[str] | None = None,
    ) -> list[DocumentRecord]:
        """Return completed documents owned by user_id inside collection_id."""
        query: dict[str, Any] = {
            "user_id": user_id,
            "collection_id": collection_id,
            "status": "completed",
        }
        if document_ids is not None:
            oids = [parse_object_id(doc_id) for doc_id in document_ids]
            valid_oids = [oid for oid in oids if oid is not None]
            if len(valid_oids) != len(document_ids):
                return []
            query["_id"] = {"$in": valid_oids}
        cursor = self._collection.find(query)
        docs = await cursor.to_list(length=None)
        return [DocumentRecord.from_mongo(doc) for doc in docs]

    async def get_by_id_for_user(self, *, document_id: str, user_id: str) -> DocumentRecord | None:
        """Fetch a document only if it belongs to user_id."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        doc = await self._collection.find_one({"_id": oid, "user_id": user_id})
        return DocumentRecord.from_mongo(doc) if doc else None

    async def get_by_id(self, document_id: str) -> DocumentRecord | None:
        """Fetch a document by ID for internal background worker processing."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        doc = await self._collection.find_one({"_id": oid})
        return DocumentRecord.from_mongo(doc) if doc else None

    async def mark_queued(self, document_id: str) -> DocumentRecord | None:
        """Transition an uploaded document to queued status."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid},
            {"$set": {"status": "queued", "updated_at": now}},
            return_document=ReturnDocument.AFTER,
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def try_claim_for_reprocess(
        self,
        *,
        document_id: str,
        user_id: str,
        embedding_provider: str,
        dense_embedding_model: str,
        sparse_embedding_model: str,
        embedding_dimensions: int,
        chunking_config: ChunkingConfigSnapshot,
    ) -> DocumentRecord | None:
        """Atomically reset a non-busy document into queued status for reprocessing."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {
                "_id": oid,
                "user_id": user_id,
                "status": {"$in": ["completed", "failed", "uploaded"]},
            },
            {
                "$set": {
                    "status": "queued",
                    "page_count": None,
                    "chunk_count": 0,
                    "error_code": None,
                    "error_message": None,
                    "processing_started_at": None,
                    "processing_completed_at": None,
                    "embedding_provider": embedding_provider,
                    "dense_embedding_model": dense_embedding_model,
                    "sparse_embedding_model": sparse_embedding_model,
                    "embedding_dimensions": embedding_dimensions,
                    "chunking_config": chunking_config.model_dump(),
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def mark_processing(self, document_id: str) -> DocumentRecord | None:
        """Mark a document as currently processing."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid, "status": {"$ne": "deleting"}},
            {
                "$set": {
                    "status": "processing",
                    "error_code": None,
                    "error_message": None,
                    "processing_started_at": now,
                    "processing_completed_at": None,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def mark_completed(
        self,
        *,
        document_id: str,
        page_count: int | None,
        chunk_count: int,
    ) -> DocumentRecord | None:
        """Mark a document as completed with extracted page and chunk counts."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid, "status": {"$ne": "deleting"}},
            {
                "$set": {
                    "status": "completed",
                    "page_count": page_count,
                    "chunk_count": chunk_count,
                    "error_code": None,
                    "error_message": None,
                    "processing_completed_at": now,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def mark_failed(
        self,
        *,
        document_id: str,
        error_code: str,
        error_message: str,
    ) -> DocumentRecord | None:
        """Mark a document as failed with a safe user-facing error code and message."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid, "status": {"$ne": "deleting"}},
            {
                "$set": {
                    "status": "failed",
                    "chunk_count": 0,
                    "error_code": error_code,
                    "error_message": error_message,
                    "processing_completed_at": now,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def mark_deleting(self, *, document_id: str, user_id: str) -> DocumentRecord | None:
        """Transition a user-owned document into 'deleting' status."""
        oid = parse_object_id(document_id)
        if oid is None:
            return None
        doc = await self._collection.find_one_and_update(
            {"_id": oid, "user_id": user_id},
            {"$set": {"status": "deleting", "updated_at": datetime.now(UTC)}},
            return_document=ReturnDocument.AFTER,
        )
        return DocumentRecord.from_mongo(doc) if doc else None

    async def delete_for_user(self, *, document_id: str, user_id: str) -> bool:
        """Delete a document record belonging to user_id."""
        oid = parse_object_id(document_id)
        if oid is None:
            return False
        result = await self._collection.delete_one({"_id": oid, "user_id": user_id})
        return result.deleted_count > 0

    async def delete_all_in_collection(self, *, user_id: str, collection_id: str) -> int:
        """Delete all document records in a collection owned by user_id."""
        result = await self._collection.delete_many(
            {"user_id": user_id, "collection_id": collection_id}
        )
        return int(result.deleted_count)

    async def count_non_deleted_in_collection(self, *, user_id: str, collection_id: str) -> int:
        """Count non-deleting documents in a collection for reconciliation."""
        count = await self._collection.count_documents(
            {
                "user_id": user_id,
                "collection_id": collection_id,
                "status": {"$ne": "deleting"},
            }
        )
        return int(count)
