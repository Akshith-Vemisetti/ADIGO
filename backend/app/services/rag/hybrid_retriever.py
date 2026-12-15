"""Hybrid dense + sparse BM25 Qdrant retrieval across planned queries and sub-questions."""

import asyncio
import time
from dataclasses import dataclass

from app.core.config import Settings
from app.repositories.documents import DocumentRepository
from app.services.embeddings.base import EmbeddingProvider
from app.services.rag.fusion import RankedRetrievalList
from app.services.rag.query_planner import QueryPlan
from app.services.rag.retrieval_cache import RetrievalCache
from app.services.vector_store.qdrant_store import QdrantVectorStore


@dataclass(frozen=True, slots=True)
class HybridSearchOutput:
    """Ranked dense and sparse hit lists paired with timings and validated scope."""

    ranked_lists: list[RankedRetrievalList]
    searched_document_ids: list[str]
    has_completed_documents: bool
    dense_candidate_count: int
    sparse_candidate_count: int
    dense_latency_ms: float
    sparse_latency_ms: float
    cache_hit: bool = False


class HybridRetriever:
    """Executes tenant-scoped dense + sparse Qdrant searches for planned retrieval queries."""

    def __init__(
        self,
        *,
        document_repo: DocumentRepository,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        settings: Settings,
        cache: RetrievalCache | None = None,
    ) -> None:
        self._documents = document_repo
        self._embeddings = embedding_provider
        self._vector_store = vector_store
        self._settings = settings
        self._cache = cache

    async def validate_scope(
        self,
        *,
        user_id: str,
        collection_id: str,
        selected_document_ids: list[str],
    ) -> list[str]:
        """Resolve completed documents exclusively within user_id + collection_id."""
        filter_ids = selected_document_ids if selected_document_ids else None
        completed_docs = await self._documents.list_completed_in_collection_for_user(
            user_id=user_id,
            collection_id=collection_id,
            document_ids=filter_ids,
        )
        return [doc.id for doc in completed_docs]

    async def retrieve_for_plan(
        self,
        *,
        user_id: str,
        collection_id: str,
        selected_document_ids: list[str],
        plan: QueryPlan,
    ) -> HybridSearchOutput:
        """Run dense (cosine) and sparse (BM25+IDF) searches for each approved query."""
        allowed_doc_ids = await self.validate_scope(
            user_id=user_id,
            collection_id=collection_id,
            selected_document_ids=selected_document_ids,
        )
        if not allowed_doc_ids:
            return HybridSearchOutput(
                ranked_lists=[],
                searched_document_ids=[],
                has_completed_documents=False,
                dense_candidate_count=0,
                sparse_candidate_count=0,
                dense_latency_ms=0.0,
                sparse_latency_ms=0.0,
            )

        query_specs: list[tuple[str, str, str | None]] = []
        if plan.strategy == "decompose" and plan.sub_questions:
            seen_texts: set[str] = set()
            for idx, sq in enumerate(plan.sub_questions, start=1):
                query_specs.append((f"sq-{idx}", sq, f"sq-{idx}"))
                seen_texts.add(sq.strip().lower())
            extra_idx = 1
            for q_text in plan.search_queries:
                key = q_text.strip().lower()
                if key and key not in seen_texts:
                    seen_texts.add(key)
                    query_specs.append((f"q-{extra_idx}", q_text, None))
                    extra_idx += 1
        else:
            for idx, q_text in enumerate(plan.search_queries, start=1):
                query_specs.append((f"q-{idx}", q_text, None))

        if not query_specs:
            return HybridSearchOutput(
                ranked_lists=[],
                searched_document_ids=allowed_doc_ids,
                has_completed_documents=True,
                dense_candidate_count=0,
                sparse_candidate_count=0,
                dense_latency_ms=0.0,
                sparse_latency_ms=0.0,
            )

        if self._cache is not None:
            cached = await self._cache.get(
                user_id=user_id,
                collection_id=collection_id,
                selected_document_ids=selected_document_ids,
                plan=plan,
            )
            if cached is not None:
                return HybridSearchOutput(
                    ranked_lists=cached["ranked_lists"],
                    searched_document_ids=allowed_doc_ids,
                    has_completed_documents=True,
                    dense_candidate_count=cached["dense_candidate_count"],
                    sparse_candidate_count=cached["sparse_candidate_count"],
                    dense_latency_ms=0.0,
                    sparse_latency_ms=0.0,
                    cache_hit=True,
                )

        with_dense_vectors = self._settings.FINAL_MMR_ENABLED

        async def _run_dense_all() -> tuple[list[RankedRetrievalList], int, float]:
            t0 = time.perf_counter()
            lists: list[RankedRetrievalList] = []
            total_hits = 0
            for q_id, q_text, sq_id in query_specs:
                dense_vec = await self._embeddings.embed_query(q_text)
                hits = await self._vector_store.search_dense(
                    user_id=user_id,
                    collection_id=collection_id,
                    allowed_document_ids=allowed_doc_ids,
                    query_vector=dense_vec,
                    limit=self._settings.DENSE_TOP_K,
                    score_threshold=self._settings.MIN_RETRIEVAL_SCORE,
                    with_dense_vectors=with_dense_vectors,
                )
                total_hits += len(hits)
                lists.append(
                    RankedRetrievalList(
                        query_id=q_id,
                        query_text=q_text,
                        retriever_type="dense",
                        hits=hits,
                        sub_question_id=sq_id,
                    )
                )
            return lists, total_hits, round((time.perf_counter() - t0) * 1000, 2)

        async def _run_sparse_all() -> tuple[list[RankedRetrievalList], int, float]:
            t0 = time.perf_counter()
            lists: list[RankedRetrievalList] = []
            total_hits = 0
            for q_id, q_text, sq_id in query_specs:
                sparse_vec = await self._embeddings.embed_sparse_query(q_text)
                hits = await self._vector_store.search_sparse(
                    user_id=user_id,
                    collection_id=collection_id,
                    allowed_document_ids=allowed_doc_ids,
                    sparse_vector=sparse_vec,
                    limit=self._settings.SPARSE_TOP_K,
                    with_dense_vectors=with_dense_vectors,
                )
                total_hits += len(hits)
                lists.append(
                    RankedRetrievalList(
                        query_id=q_id,
                        query_text=q_text,
                        retriever_type="sparse",
                        hits=hits,
                        sub_question_id=sq_id,
                    )
                )
            return lists, total_hits, round((time.perf_counter() - t0) * 1000, 2)

        (
            (dense_lists, dense_count, dense_ms),
            (sparse_lists, sparse_count, sparse_ms),
        ) = await asyncio.gather(_run_dense_all(), _run_sparse_all())

        ranked_lists = [*dense_lists, *sparse_lists]
        if self._cache is not None:
            await self._cache.set(
                user_id=user_id,
                collection_id=collection_id,
                selected_document_ids=selected_document_ids,
                plan=plan,
                ranked_lists=ranked_lists,
                searched_document_ids=allowed_doc_ids,
                has_completed_documents=True,
                dense_candidate_count=dense_count,
                sparse_candidate_count=sparse_count,
            )

        return HybridSearchOutput(
            ranked_lists=ranked_lists,
            searched_document_ids=allowed_doc_ids,
            has_completed_documents=True,
            dense_candidate_count=dense_count,
            sparse_candidate_count=sparse_count,
            dense_latency_ms=dense_ms,
            sparse_latency_ms=sparse_ms,
            cache_hit=False,
        )
