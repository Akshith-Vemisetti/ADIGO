"""MongoDB repository for background ingestion job tracking."""

from datetime import UTC, datetime
from typing import Any

from pymongo import DESCENDING, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase

from app.models.ingestion_job import IngestionJobRecord
from app.repositories.users import parse_object_id


class IngestionJobRepository:
    """Data-access layer for the 'ingestion_jobs' collection."""

    def __init__(self, database: AsyncDatabase[dict[str, Any]]) -> None:
        self._collection = database["ingestion_jobs"]

    async def create(
        self,
        *,
        user_id: str,
        collection_id: str,
        document_id: str,
        max_attempts: int = 3,
    ) -> IngestionJobRecord:
        """Create a new queued ingestion job record."""
        now = datetime.now(UTC)
        payload: dict[str, Any] = {
            "user_id": user_id,
            "collection_id": collection_id,
            "document_id": document_id,
            "status": "queued",
            "attempt": 1,
            "max_attempts": max_attempts,
            "queued_at": now,
            "started_at": None,
            "completed_at": None,
            "duration_ms": None,
            "worker_id": None,
            "error_code": None,
            "safe_error_message": None,
            "created_at": now,
            "updated_at": now,
        }
        result = await self._collection.insert_one(payload)
        payload["_id"] = result.inserted_id
        return IngestionJobRecord.from_mongo(payload)

    async def get_by_id(self, job_id: str) -> IngestionJobRecord | None:
        """Retrieve an ingestion job by ID."""
        oid = parse_object_id(job_id)
        if oid is None:
            return None
        doc = await self._collection.find_one({"_id": oid})
        return IngestionJobRecord.from_mongo(doc) if doc else None

    async def get_latest_for_document(
        self, *, document_id: str, user_id: str
    ) -> IngestionJobRecord | None:
        """Return the most recent ingestion job for a user's document."""
        cursor = (
            self._collection.find({"document_id": document_id, "user_id": user_id})
            .sort([("created_at", DESCENDING), ("_id", DESCENDING)])
            .limit(1)
        )
        docs = await cursor.to_list(length=1)
        return IngestionJobRecord.from_mongo(docs[0]) if docs else None

    async def count_for_document(self, *, document_id: str, user_id: str) -> int:
        """Return total job records created for a document."""
        return int(
            await self._collection.count_documents({"document_id": document_id, "user_id": user_id})
        )

    async def mark_processing(
        self, *, job_id: str, worker_id: str, attempt: int
    ) -> IngestionJobRecord | None:
        """Transition a job to processing status."""
        oid = parse_object_id(job_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid},
            {
                "$set": {
                    "status": "processing",
                    "attempt": attempt,
                    "worker_id": worker_id,
                    "started_at": now,
                    "error_code": None,
                    "safe_error_message": None,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return IngestionJobRecord.from_mongo(doc) if doc else None

    async def mark_retrying(
        self,
        *,
        job_id: str,
        next_attempt: int,
        error_code: str,
        safe_error_message: str,
    ) -> IngestionJobRecord | None:
        """Mark a job for retry after a transient failure."""
        oid = parse_object_id(job_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid},
            {
                "$set": {
                    "status": "retrying",
                    "attempt": next_attempt,
                    "error_code": error_code,
                    "safe_error_message": safe_error_message,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return IngestionJobRecord.from_mongo(doc) if doc else None

    async def mark_completed(self, *, job_id: str, duration_ms: float) -> IngestionJobRecord | None:
        """Mark an ingestion job as completed."""
        oid = parse_object_id(job_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid},
            {
                "$set": {
                    "status": "completed",
                    "completed_at": now,
                    "duration_ms": round(duration_ms, 2),
                    "error_code": None,
                    "safe_error_message": None,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return IngestionJobRecord.from_mongo(doc) if doc else None

    async def mark_failed(
        self,
        *,
        job_id: str,
        duration_ms: float,
        error_code: str,
        safe_error_message: str,
    ) -> IngestionJobRecord | None:
        """Mark an ingestion job as permanently failed."""
        oid = parse_object_id(job_id)
        if oid is None:
            return None
        now = datetime.now(UTC)
        doc = await self._collection.find_one_and_update(
            {"_id": oid},
            {
                "$set": {
                    "status": "failed",
                    "completed_at": now,
                    "duration_ms": round(duration_ms, 2),
                    "error_code": error_code,
                    "safe_error_message": safe_error_message,
                    "updated_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return IngestionJobRecord.from_mongo(doc) if doc else None

    async def delete_by_document(self, *, document_id: str, user_id: str) -> int:
        """Delete all ingestion jobs associated with a user's document."""
        result = await self._collection.delete_many(
            {"document_id": document_id, "user_id": user_id}
        )
        return int(result.deleted_count)

    async def delete_by_collection(self, *, collection_id: str, user_id: str) -> int:
        """Delete all ingestion jobs associated with a user's collection."""
        result = await self._collection.delete_many(
            {"collection_id": collection_id, "user_id": user_id}
        )
        return int(result.deleted_count)
