"""Qdrant vector store manager for chunk indexing, dense retrieval, and cleanup."""

from dataclasses import dataclass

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


@dataclass(frozen=True, slots=True)
class DenseSearchHit:
    """Single tenant-isolated vector search hit returned from Qdrant."""

    chunk_id: str
    document_id: str
    user_id: str
    collection_id: str
    source_name: str
    file_type: str
    page_number: int | None
    section: str | None
    chunk_index: int
    text: str
    token_count: int
    score: float
    dense_vector: list[float] | None = None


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

    @staticmethod
    def _build_tenant_filter(
        *, user_id: str, collection_id: str, allowed_document_ids: list[str]
    ) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id",
                    match=models.MatchValue(value=user_id),
                ),
                models.FieldCondition(
                    key="collection_id",
                    match=models.MatchValue(value=collection_id),
                ),
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=allowed_document_ids),
                ),
            ]
        )

    @staticmethod
    def _parse_query_points(
        points: list[models.ScoredPoint],
        *,
        user_id: str,
        collection_id: str,
        allowed_document_ids: list[str],
    ) -> list[DenseSearchHit]:
        hits: list[DenseSearchHit] = []
        allowed_set = set(allowed_document_ids)
        for point in points:
            payload = point.payload or {}
            # Defense-in-depth tenant assertion
            if (
                str(payload.get("user_id", "")) != user_id
                or str(payload.get("collection_id", "")) != collection_id
            ):
                continue
            doc_id = str(payload.get("document_id", ""))
            if doc_id not in allowed_set:
                continue

            file_type = str(payload.get("file_type", "")).lower()
            raw_page = payload.get("page_number")
            page_number = (
                int(raw_page) if file_type == "pdf" and isinstance(raw_page, (int, float)) else None
            )
            raw_section = payload.get("section")
            section = (
                str(raw_section).strip()
                if isinstance(raw_section, str) and raw_section.strip()
                else None
            )
            text = str(payload.get("text", "")).strip()
            if not text:
                continue

            dense_vec: list[float] | None = None
            raw_vec = getattr(point, "vector", None)
            if isinstance(raw_vec, dict):
                named = raw_vec.get(DENSE_VECTOR_NAME)
                if isinstance(named, list) and named:
                    dense_vec = [float(x) for x in named]
            elif isinstance(raw_vec, list) and raw_vec:
                dense_vec = [float(x) for x in raw_vec]

            hits.append(
                DenseSearchHit(
                    chunk_id=str(payload.get("chunk_id") or point.id),
                    document_id=doc_id,
                    user_id=user_id,
                    collection_id=collection_id,
                    source_name=str(payload.get("source_name", "document")),
                    file_type=file_type,
                    page_number=page_number,
                    section=section,
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=text,
                    token_count=int(payload.get("token_count", 0)),
                    score=float(point.score),
                    dense_vector=dense_vec,
                )
            )
        return hits

    async def search_dense(
        self,
        *,
        user_id: str,
        collection_id: str,
        allowed_document_ids: list[str],
        query_vector: list[float],
        limit: int,
        score_threshold: float | None = None,
        with_dense_vectors: bool = False,
    ) -> list[DenseSearchHit]:
        """Search named dense vector exclusively within authenticated user/collection/doc scope."""
        if not allowed_document_ids or limit <= 0:
            return []
        if not await self._client.collection_exists(self._collection_name):
            return []

        query_filter = self._build_tenant_filter(
            user_id=user_id,
            collection_id=collection_id,
            allowed_document_ids=allowed_document_ids,
        )
        response = await self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=[DENSE_VECTOR_NAME] if with_dense_vectors else False,
        )
        return self._parse_query_points(
            response.points,
            user_id=user_id,
            collection_id=collection_id,
            allowed_document_ids=allowed_document_ids,
        )

    async def search_sparse(
        self,
        *,
        user_id: str,
        collection_id: str,
        allowed_document_ids: list[str],
        sparse_vector: SparseVectorData,
        limit: int,
        with_dense_vectors: bool = False,
    ) -> list[DenseSearchHit]:
        """Search named sparse BM25 vector exclusively within user/collection/doc scope."""
        if not allowed_document_ids or limit <= 0 or not sparse_vector.indices:
            return []
        if not await self._client.collection_exists(self._collection_name):
            return []

        query_filter = self._build_tenant_filter(
            user_id=user_id,
            collection_id=collection_id,
            allowed_document_ids=allowed_document_ids,
        )
        response = await self._client.query_points(
            collection_name=self._collection_name,
            query=models.SparseVector(
                indices=sparse_vector.indices,
                values=sparse_vector.values,
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=[DENSE_VECTOR_NAME] if with_dense_vectors else False,
        )
        return self._parse_query_points(
            response.points,
            user_id=user_id,
            collection_id=collection_id,
            allowed_document_ids=allowed_document_ids,
        )
