"""Phase 4 basic dense retriever scoped to user, collection, and completed documents."""

from dataclasses import dataclass

from app.core.config import Settings
from app.repositories.documents import DocumentRepository
from app.services.embeddings.base import EmbeddingProvider
from app.services.vector_store.qdrant_store import DenseSearchHit, QdrantVectorStore


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Result of basic dense Qdrant retrieval."""

    hits: list[DenseSearchHit]
    searched_document_ids: list[str]
    has_completed_documents: bool


class DenseRetriever:
    """Embeds the user's current question and runs tenant-isolated dense retrieval in Qdrant."""

    def __init__(
        self,
        *,
        document_repo: DocumentRepository,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        settings: Settings,
    ) -> None:
        self._documents = document_repo
        self._embeddings = embedding_provider
        self._vector_store = vector_store
        self._settings = settings

    async def retrieve(
        self,
        *,
        user_id: str,
        collection_id: str,
        query: str,
        selected_document_ids: list[str],
    ) -> RetrievalResult:
        """Retrieve relevant chunks exclusively from completed, user-owned collection documents."""
        filter_ids = selected_document_ids if selected_document_ids else None
        completed_docs = await self._documents.list_completed_in_collection_for_user(
            user_id=user_id,
            collection_id=collection_id,
            document_ids=filter_ids,
        )
        allowed_doc_ids = [doc.id for doc in completed_docs]
        if not allowed_doc_ids:
            return RetrievalResult(
                hits=[],
                searched_document_ids=[],
                has_completed_documents=False,
            )

        query_vector = await self._embeddings.embed_query(query)
        hits = await self._vector_store.search_dense(
            user_id=user_id,
            collection_id=collection_id,
            allowed_document_ids=allowed_doc_ids,
            query_vector=query_vector,
            limit=self._settings.RETRIEVAL_TOP_K,
            score_threshold=self._settings.MIN_RETRIEVAL_SCORE,
        )
        # Filter once more defensively in Python in case mock clients ignore score_threshold
        filtered = [hit for hit in hits if hit.score >= self._settings.MIN_RETRIEVAL_SCORE]
        return RetrievalResult(
            hits=filtered,
            searched_document_ids=allowed_doc_ids,
            has_completed_documents=True,
        )
