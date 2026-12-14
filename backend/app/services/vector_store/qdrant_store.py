"""Qdrant vector store manager for Phase 3 chunk indexing and tenant-scoped cleanup."""

import structlog
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from app.services.embeddings.base import SparseVectorData
from app.services.ingestion.chunker import DocumentChunk
from app.services.ingestion.errors import IngestionError

logger = structlog.get_logger("app.services.vector_store.qdrant")

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
PAYLOAD_INDEX_FIELDS: tuple[str, ...] = ("user_id", "collection_id", "document_id", "file_type")


class QdrantVectorStore:
    """Manages the ADIGO Qdrant collection and tenant-isolated point operations."""

    def __init__(
        self,
        *,
        client: AsyncQdrantClient,
        collection_name: str = "adigo_chunks",
        dense_dimensions: int = 384,
        upsert_batch_size: int = 64,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._dense_dimensions = dense_dimensions
        self._upsert_batch_size = upsert_batch_size

    async def ensure_collection(self) -> None:
        """Ensure Qdrant collection and required keyword payload indexes exist idempotently."""
        exists = await self._client.collection_exists(self._collection_name)
        if not exists:
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self._dense_dimensions,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            logger.info(
                "qdrant_collection_created",
                collection=self._collection_name,
                dimensions=self._dense_dimensions,
            )

        info = await self._client.get_collection(self._collection_name)
        raw_schema = getattr(info, "payload_schema", None)
        existing_schema = raw_schema if isinstance(raw_schema, dict) else {}

        for field_name in PAYLOAD_INDEX_FIELDS:
            if field_name not in existing_schema:
                await self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                logger.info(
                    "qdrant_payload_index_created",
                    collection=self._collection_name,
                    field_name=field_name,
                )

    async def upsert_chunks(
        self,
        *,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVectorData],
    ) -> None:
        """Upsert chunk points with dense + sparse vectors and citation metadata."""
        if not chunks:
            return
        await self.ensure_collection()

        points: list[models.PointStruct] = []
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            payload: dict[str, object] = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "user_id": chunk.user_id,
                "collection_id": chunk.collection_id,
                "source_name": chunk.source_name,
                "file_type": chunk.file_type,
                "page_number": chunk.page_number,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "text_checksum": chunk.text_checksum,
                "token_count": chunk.token_count,
                "created_at": chunk.created_at.isoformat(),
            }
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        DENSE_VECTOR_NAME: dense,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse.indices,
                            values=sparse.values,
                        ),
                    },
                    payload=payload,
                )
            )

        try:
            for start in range(0, len(points), self._upsert_batch_size):
                batch = points[start : start + self._upsert_batch_size]
                await self._client.upsert(
                    collection_name=self._collection_name,
                    points=batch,
                    wait=True,
                )
        except Exception as exc:
            raise IngestionError(
                "VECTOR_STORE_FAILED",
                "Failed to write document vectors to Qdrant.",
                retryable=True,
            ) from exc

    async def delete_by_document(self, *, user_id: str, document_id: str) -> None:
        """Remove all Qdrant points belonging to a user's document."""
        if not await self._client.collection_exists(self._collection_name):
            return
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        ),
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    async def delete_by_collection(self, *, user_id: str, collection_id: str) -> None:
        """Remove all Qdrant points belonging to a user's collection."""
        if not await self._client.collection_exists(self._collection_name):
            return
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        ),
                        models.FieldCondition(
                            key="collection_id",
                            match=models.MatchValue(value=collection_id),
                        ),
                    ]
                )
            ),
            wait=True,
        )
