"""Idempotent MongoDB index definitions and initialization."""

from typing import Any

import structlog
from pymongo import ASCENDING, DESCENDING, IndexModel
from pymongo.asynchronous.database import AsyncDatabase

logger = structlog.get_logger("app.db.indexes")


async def ensure_mongodb_indexes(database: AsyncDatabase[dict[str, Any]]) -> None:
    """Create all Phase 2 & Phase 3 MongoDB indexes idempotently."""
    await database["users"].create_indexes(
        [
            IndexModel(
                [("email_normalized", ASCENDING)],
                unique=True,
                name="uq_users_email_normalized",
            ),
        ]
    )

    await database["refresh_sessions"].create_indexes(
        [
            IndexModel(
                [("user_id", ASCENDING)],
                name="idx_refresh_sessions_user_id",
            ),
            IndexModel(
                [("token_hash", ASCENDING)],
                unique=True,
                name="uq_refresh_sessions_token_hash",
            ),
            IndexModel(
                [("token_family", ASCENDING)],
                name="idx_refresh_sessions_token_family",
            ),
            IndexModel(
                [("expires_at", ASCENDING)],
                expireAfterSeconds=0,
                name="ttl_refresh_sessions_expires_at",
            ),
        ]
    )

    await database["collections"].create_indexes(
        [
            IndexModel(
                [("user_id", ASCENDING), ("updated_at", DESCENDING)],
                name="idx_collections_user_updated",
            ),
            IndexModel(
                [("user_id", ASCENDING), ("created_at", DESCENDING)],
                name="idx_collections_user_created",
            ),
        ]
    )

    await database["documents"].create_indexes(
        [
            IndexModel(
                [("user_id", ASCENDING), ("collection_id", ASCENDING), ("created_at", DESCENDING)],
                name="idx_documents_user_collection_created",
            ),
            IndexModel(
                [("user_id", ASCENDING), ("collection_id", ASCENDING), ("status", ASCENDING)],
                name="idx_documents_user_collection_status",
            ),
            IndexModel(
                [
                    ("user_id", ASCENDING),
                    ("collection_id", ASCENDING),
                    ("checksum_sha256", ASCENDING),
                ],
                unique=True,
                partialFilterExpression={
                    "status": {"$in": ["uploaded", "queued", "processing", "completed", "failed"]}
                },
                name="uq_documents_user_collection_checksum",
            ),
        ]
    )

    await database["ingestion_jobs"].create_indexes(
        [
            IndexModel(
                [("document_id", ASCENDING)],
                name="idx_ingestion_jobs_document_id",
            ),
            IndexModel(
                [("user_id", ASCENDING), ("status", ASCENDING)],
                name="idx_ingestion_jobs_user_status",
            ),
            IndexModel(
                [("status", ASCENDING), ("queued_at", ASCENDING)],
                name="idx_ingestion_jobs_status_queued",
            ),
        ]
    )

    await database["conversations"].create_indexes(
        [
            IndexModel(
                [("user_id", ASCENDING), ("collection_id", ASCENDING), ("updated_at", DESCENDING)],
                name="idx_conversations_user_collection_updated",
            ),
            IndexModel(
                [("user_id", ASCENDING), ("last_message_at", DESCENDING)],
                name="idx_conversations_user_last_message",
            ),
            IndexModel(
                [("user_id", ASCENDING), ("created_at", DESCENDING)],
                name="idx_conversations_user_created",
            ),
        ]
    )

    await database["messages"].create_indexes(
        [
            IndexModel(
                [("conversation_id", ASCENDING), ("created_at", ASCENDING)],
                name="idx_messages_conversation_created",
            ),
            IndexModel(
                [("user_id", ASCENDING), ("conversation_id", ASCENDING)],
                name="idx_messages_user_conversation",
            ),
            IndexModel(
                [("conversation_id", ASCENDING), ("client_message_id", ASCENDING)],
                unique=True,
                partialFilterExpression={"client_message_id": {"$type": "string"}},
                name="uq_messages_conversation_client_id",
            ),
        ]
    )

    logger.info("mongodb_indexes_ensured")
