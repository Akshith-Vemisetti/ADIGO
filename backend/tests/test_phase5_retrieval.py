"""Comprehensive unit and integration tests for Phase 5 adaptive retrieval."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from langchain_core.messages import BaseMessage
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.models.conversation import LLMProviderId
from app.models.message import MessageDocument, TokenUsage
from app.repositories.documents import DocumentRepository
from app.repositories.messages import MessageRepository
from app.services.embeddings.base import EmbeddingProvider, SparseVectorData
from app.services.ingestion.chunker import OfflineFallbackTokenCounter
from app.services.llm.base import LLMProvider, LLMStreamChunk
from app.services.llm.errors import NormalizedLLMError
from app.services.llm.gemini_provider import GeminiProvider
from app.services.llm.groq_provider import GroqProvider
from app.services.rag.candidates import RetrievedCandidate
from app.services.rag.context_builder import build_citation_context
from app.services.rag.fusion import RankedRetrievalList, reciprocal_rank_fusion
from app.services.rag.hybrid_retriever import HybridRetriever
from app.services.rag.mmr import normalize_candidate_relevance, select_mmr
from app.services.rag.pipeline import (
    AdaptiveRetrievalPipeline,
    PipelineOutcome,
    PipelineStageEvent,
)
from app.services.rag.query_planner import QueryPlan, QueryPlanner
from app.services.reranking.base import RerankerProvider
from app.services.reranking.fastembed_reranker import LOCKED_RERANKER_MODEL, FastEmbedReranker
from app.services.vector_store.qdrant_store import DenseSearchHit, QdrantVectorStore
from tests.test_conversations_and_chat import (
    _create_collection,
    _parse_sse_frames,
    _register_and_login,
    _seed_document,
)


class _StubPlannerProvider(LLMProvider):
    """Minimal deterministic LLMProvider double for query-planner tests."""

    def __init__(self, responses: list[object], *, provider_id: LLMProviderId = "groq") -> None:
        self._responses = list(responses)
        self._provider_id: LLMProviderId = provider_id
        self.calls: list[list[BaseMessage]] = []

    @property
    def provider_id(self) -> LLMProviderId:
        return self._provider_id

    @property
    def provider_name(self) -> str:
        return "Stub"

    @property
    def model_id(self) -> str:
        return "stub-model"

    @property
    def display_name(self) -> str:
        return "Stub Model"

    @property
    def is_configured(self) -> bool:
        return True

    async def complete_chat(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int | None = None,
    ) -> tuple[str, TokenUsage | None]:
        del max_tokens
        self.calls.append(list(messages))
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return str(nxt), TokenUsage(input_tokens=15, output_tokens=20, total_tokens=35)

    async def stream_chat(
        self,
        messages: list[BaseMessage],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        del messages, cancel_event
        if False:  # pragma: no cover
            yield LLMStreamChunk(text_delta="")


def _make_hit(
    chunk_id: str,
    *,
    score: float = 0.8,
    document_id: str = "doc-1",
    user_id: str = "user-1",
    collection_id: str = "col-1",
    page_number: int | None = 1,
    section: str | None = None,
    text: str | None = None,
    dense_vector: list[float] | None = None,
) -> DenseSearchHit:
    return DenseSearchHit(
        chunk_id=chunk_id,
        document_id=document_id,
        user_id=user_id,
        collection_id=collection_id,
        source_name="paper.pdf",
        file_type="pdf",
        page_number=page_number,
        section=section,
        chunk_index=0,
        text=text or f"Evidence text for {chunk_id}",
        token_count=8,
        score=score,
        dense_vector=dense_vector,
    )


def _make_candidate(
    chunk_id: str,
    *,
    fused_score: float = 0.03,
    dense_vector: list[float] | None = None,
    sub_qs: tuple[str, ...] = (),
    reranker_score: float | None = None,
    page_number: int | None = 1,
    section: str | None = None,
    text: str | None = None,
    token_count: int = 12,
) -> RetrievedCandidate:
    return RetrievedCandidate(
        chunk_id=chunk_id,
        document_id="doc-1",
        user_id="user-1",
        collection_id="col-1",
        source_name="paper.pdf",
        file_type="pdf",
        page_number=page_number,
        section=section,
        chunk_index=0,
        text=text or f"Passage body for {chunk_id}",
        token_count=token_count,
        dense_vector=dense_vector,
        matched_sub_question_ids=sub_qs,
        fused_score=fused_score,
        reranker_score=reranker_score,
    )


class TestQueryPlanner:
    """Validate structured planning, bounds, rewriting, sanitization, and safe fallback."""

    async def test_follow_up_rewrite_and_citation_stripping(self) -> None:
        settings = Settings()
        planner = QueryPlanner(settings)
        history = [
            MessageDocument(
                id="m-1",
                conversation_id="conv-1",
                user_id="user-1",
                role="user",
                content="What limitations does the first paper mention?",
                status="completed",
                created_at=datetime.now(UTC),
            ),
            MessageDocument(
                id="m-2",
                conversation_id="conv-1",
                user_id="user-1",
                role="assistant",
                content="It notes high memory cost [1] and slow cold starts [2].",
                status="completed",
                created_at=datetime.now(UTC),
            ),
        ]
        stub = _StubPlannerProvider(
            [
                json.dumps(
                    {
                        "intent": "follow_up",
                        "standalone_query": (
                            "What solutions does the first paper suggest for high memory cost "
                            "and slow cold starts?"
                        ),
                        "strategy": "single",
                        "search_queries": [
                            "solutions for high memory cost and slow cold starts in first paper"
                        ],
                        "sub_questions": [],
                    }
                )
            ]
        )

        plan = await planner.plan(
            original_question="What solutions does it suggest?",
            recent_history=history,
            llm_provider=stub,
            request_id="req-1",
            user_id="user-1",
            conversation_id="conv-1",
        )

        assert plan.intent == "follow_up"
        assert plan.strategy == "single"
        assert plan.rewritten is True
        assert plan.used_fallback is False
        assert "first paper" in plan.standalone_query.lower()
        assert plan.search_queries == (plan.standalone_query,)
        # Ensure assistant citation markers were scrubbed from planner history
        sent_history_text = " ".join(str(getattr(m, "content", "")) for m in stub.calls[0])
        assert "[1]" not in sent_history_text
        assert "[2]" not in sent_history_text

    async def test_multi_query_and_decomposition_deduplicate_and_cap_counts(self) -> None:
        settings = Settings(
            MAX_SEARCH_QUERIES=3, MAX_SUB_QUESTIONS=2, QUERY_PLANNER_POLICY="always"
        )
        planner = QueryPlanner(settings)

        mq_stub = _StubPlannerProvider(
            [
                "```json\n"
                + json.dumps(
                    {
                        "intent": "factual",
                        "standalone_query": "How does ADIGO store embeddings?",
                        "strategy": "multi_query",
                        "search_queries": [
                            "How does ADIGO store embeddings?",
                            "  vector storage architecture Qdrant  ",
                            "vector storage architecture Qdrant",
                            "dense and sparse embedding persistence",
                            "extra query past cap",
                        ],
                        "sub_questions": [],
                        # Unauthorized filter attempts must be ignored cleanly
                        "user_id": "other-user",
                        "collection_id": "other-col",
                        "document_id": "other-doc",
                        "provider": "openai",
                    }
                )
                + "\n```"
            ]
        )
        mq_plan = await planner.plan(
            original_question="How does ADIGO store embeddings?",
            recent_history=[],
            llm_provider=mq_stub,
            request_id="req-2",
            user_id="user-1",
            conversation_id="conv-1",
        )
        assert mq_plan.strategy == "multi_query"
        assert len(mq_plan.search_queries) == 3
        assert mq_plan.search_queries[0] == "How does ADIGO store embeddings?"
        assert "extra query past cap" not in mq_plan.search_queries

        dec_stub = _StubPlannerProvider(
            [
                json.dumps(
                    {
                        "intent": "comparative",
                        "standalone_query": "Compare Groq and Gemini latency and rate limits.",
                        "strategy": "decompose",
                        "search_queries": [],
                        "sub_questions": [
                            "What are Groq latency and rate limits?",
                            "What are Gemini latency and rate limits?",
                            "What third sub-question exceeds cap?",
                        ],
                    }
                )
            ]
        )
        dec_plan = await planner.plan(
            original_question="Compare Groq and Gemini latency and rate limits.",
            recent_history=[],
            llm_provider=dec_stub,
            request_id="req-3",
            user_id="user-1",
            conversation_id="conv-1",
        )
        assert dec_plan.strategy == "decompose"
        assert len(dec_plan.sub_questions) == 2

    async def test_no_retrieval_allowed_for_greeting_but_blocked_for_document_question(
        self,
    ) -> None:
        planner = QueryPlanner(Settings(QUERY_PLANNER_POLICY="always"))

        greeting_stub = _StubPlannerProvider(
            [
                json.dumps(
                    {
                        "intent": "conversational",
                        "standalone_query": "Hello!",
                        "strategy": "no_retrieval",
                        "search_queries": [],
                        "sub_questions": [],
                    }
                )
            ]
        )
        greeting_plan = await planner.plan(
            original_question="Hello!",
            recent_history=[],
            llm_provider=greeting_stub,
            request_id="req-greet",
            user_id="user-1",
            conversation_id="conv-1",
        )
        assert greeting_plan.strategy == "no_retrieval"
        assert greeting_plan.search_queries == ()

        doc_q = (
            "Compare how the two uploaded architecture papers handle horizontal scaling "
            "and sharding."
        )
        guarded_stub = _StubPlannerProvider(
            [
                json.dumps(
                    {
                        "intent": "conversational",
                        "standalone_query": doc_q,
                        "strategy": "no_retrieval",
                        "search_queries": [],
                        "sub_questions": [],
                    }
                )
            ]
        )
        guarded_plan = await planner.plan(
            original_question=doc_q,
            recent_history=[],
            llm_provider=guarded_stub,
            request_id="req-guard",
            user_id="user-1",
            conversation_id="conv-1",
        )
        assert guarded_plan.strategy == "single"
        assert guarded_plan.intent == "factual"
        assert guarded_plan.search_queries == (doc_q,)

    async def test_invalid_json_falls_back_safely_and_auth_error_propagates(self) -> None:
        planner = QueryPlanner(Settings(QUERY_PLANNER_POLICY="always"))

        bad_json_stub = _StubPlannerProvider(["not valid json at all"])
        fallback_plan = await planner.plan(
            original_question="  What is Qdrant? ",
            recent_history=[],
            llm_provider=bad_json_stub,
            request_id="req-bad",
            user_id="user-1",
            conversation_id="conv-1",
        )
        assert fallback_plan.used_fallback is True
        assert fallback_plan.strategy == "single"
        assert fallback_plan.search_queries == ("What is Qdrant?",)

        auth_err_stub = _StubPlannerProvider(
            [
                NormalizedLLMError(
                    code="PROVIDER_AUTHENTICATION_FAILED",
                    message="Bad key",
                    status_code=502,
                )
            ]
        )
        with pytest.raises(NormalizedLLMError) as exc_info:
            await planner.plan(
                original_question="What is Qdrant?",
                recent_history=[],
                llm_provider=auth_err_stub,
                request_id="req-auth",
                user_id="user-1",
                conversation_id="conv-1",
            )
        assert exc_info.value.code == "PROVIDER_AUTHENTICATION_FAILED"


class TestHybridRetrieverAndFusionAndMMR:
    """Verify hybrid dense+sparse retrieval, RRF fusion, and MMR diversification."""

    async def test_hybrid_retriever_runs_dense_and_sparse_with_tenant_filters(
        self, app_instance: FastAPI
    ) -> None:
        settings = app_instance.state.settings
        doc_repo = DocumentRepository(app_instance.state.mongodb.get_database())

        # Seed one completed document and verify only it is allowed
        completed_doc_id = await _seed_document(
            app_instance,
            user_id="user-hyb",
            collection_id="col-hyb",
            filename="guide.pdf",
        )

        mock_embedder = SimpleNamespace(
            embed_query=AsyncMock(return_value=[0.1, 0.2, 0.3]),
            embed_sparse_query=AsyncMock(
                return_value=SparseVectorData(indices=[10, 42], values=[1.5, 2.0])
            ),
        )

        observed_usings: list[str] = []

        async def fake_query_points(**kwargs: object) -> SimpleNamespace:
            using = kwargs.get("using")
            observed_usings.append(str(using))
            # Verify filter enforces user_id and collection_id
            q_filter = kwargs["query_filter"]
            filter_keys = {
                cond.key: cond.match.value
                for cond in getattr(q_filter, "must", [])
                if hasattr(cond, "match") and hasattr(cond.match, "value")
            }
            assert filter_keys["user_id"] == "user-hyb"
            assert filter_keys["collection_id"] == "col-hyb"

            if using == "dense":
                return SimpleNamespace(
                    points=[
                        SimpleNamespace(
                            id="p1",
                            score=0.91,
                            vector={"dense": [0.9, 0.1]},
                            payload={
                                "chunk_id": "c-dense",
                                "document_id": completed_doc_id,
                                "user_id": "user-hyb",
                                "collection_id": "col-hyb",
                                "source_name": "guide.pdf",
                                "file_type": "pdf",
                                "page_number": 1,
                                "section": None,
                                "chunk_index": 0,
                                "text": "Dense semantic chunk",
                                "token_count": 4,
                            },
                        ),
                        # Attempted cross-tenant leak must be dropped by defense-in-depth
                        SimpleNamespace(
                            id="p-leak",
                            score=0.99,
                            vector={"dense": [1.0, 0.0]},
                            payload={
                                "chunk_id": "c-leak",
                                "document_id": completed_doc_id,
                                "user_id": "attacker-user",
                                "collection_id": "col-hyb",
                                "source_name": "leak.pdf",
                                "file_type": "pdf",
                                "page_number": 1,
                                "section": None,
                                "chunk_index": 0,
                                "text": "Should never leak",
                                "token_count": 4,
                            },
                        ),
                    ]
                )
            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="p2",
                        score=6.4,
                        vector={"dense": [0.2, 0.8]},
                        payload={
                            "chunk_id": "c-sparse",
                            "document_id": completed_doc_id,
                            "user_id": "user-hyb",
                            "collection_id": "col-hyb",
                            "source_name": "guide.pdf",
                            "file_type": "pdf",
                            "page_number": 3,
                            "section": "BM25",
                            "chunk_index": 1,
                            "text": "Exact identifier ERR_409_CONFLICT",
                            "token_count": 6,
                        },
                    )
                ]
            )

        mock_client = SimpleNamespace(
            collection_exists=AsyncMock(return_value=True),
            query_points=AsyncMock(side_effect=fake_query_points),
        )
        retriever = HybridRetriever(
            document_repo=doc_repo,
            embedding_provider=cast(EmbeddingProvider, mock_embedder),
            vector_store=QdrantVectorStore(client=cast(AsyncQdrantClient, mock_client)),
            settings=settings,
        )
        plan = QueryPlan(
            intent="factual",
            standalone_query="What is ERR_409_CONFLICT?",
            strategy="single",
            search_queries=("What is ERR_409_CONFLICT?",),
            sub_questions=(),
            rewritten=False,
            used_fallback=False,
            planning_latency_ms=5.0,
        )

        out = await retriever.retrieve_for_plan(
            user_id="user-hyb",
            collection_id="col-hyb",
            selected_document_ids=[],
            plan=plan,
        )
        assert set(observed_usings) == {"dense", "sparse"}
        assert out.dense_candidate_count == 1  # leaked hit dropped!
        assert out.sparse_candidate_count == 1
        all_chunk_ids = [h.chunk_id for rl in out.ranked_lists for h in rl.hits]
        assert "c-leak" not in all_chunk_ids
        assert set(all_chunk_ids) == {"c-dense", "c-sparse"}

    def test_reciprocal_rank_fusion_provenance_dedup_and_sub_question_balance(self) -> None:
        # c-both appears rank 1 in dense (sq-1) and rank 1 in sparse (sq-1) -> highest fused score
        # c-sq2 appears rank 1 in sparse (sq-2)
        list_dense_sq1 = RankedRetrievalList(
            query_id="sq-1",
            query_text="Sub-question 1",
            retriever_type="dense",
            sub_question_id="sq-1",
            hits=[
                _make_hit("c-both", score=0.88),
                _make_hit("c-both", score=0.85),  # duplicate within list ignored
                _make_hit("c-sq1-only-a", score=0.84),
                _make_hit("c-sq1-only-b", score=0.83),
                _make_hit("c-sq1-only-c", score=0.82),
            ],
        )
        list_sparse_sq1 = RankedRetrievalList(
            query_id="sq-1",
            query_text="Sub-question 1",
            retriever_type="sparse",
            sub_question_id="sq-1",
            hits=[
                _make_hit("c-both", score=7.1),
                _make_hit("c-sq1-only-a", score=6.5),
            ],
        )
        list_dense_sq2 = RankedRetrievalList(
            query_id="sq-2",
            query_text="Sub-question 2",
            retriever_type="dense",
            sub_question_id="sq-2",
            hits=[_make_hit("c-sq2-only", score=0.79)],
        )

        fused = reciprocal_rank_fusion(
            [list_dense_sq1, list_sparse_sq1, list_dense_sq2],
            rrf_k=60,
            top_k=3,
        )
        ids = [c.chunk_id for c in fused]
        assert len(fused) == 3
        assert len(set(ids)) == 3
        assert ids[0] == "c-both"
        assert "c-sq2-only" in ids  # protected against starvation by sq-1's multiple lists!
        top = fused[0]
        assert top.dense_rank == 1
        assert top.sparse_rank == 1
        assert top.retriever_types == frozenset({"dense", "sparse"})
        assert top.matched_sub_question_ids == ("sq-1",)

    def test_mmr_reduces_near_duplicate_redundancy_and_handles_disabled_and_missing_vectors(
        self,
    ) -> None:
        c_best = _make_candidate("c-best", fused_score=0.050, dense_vector=[1.0, 0.0, 0.0])
        c_dup = _make_candidate("c-dup", fused_score=0.048, dense_vector=[0.999, 0.01, 0.0])
        c_diverse = _make_candidate("c-div", fused_score=0.044, dense_vector=[0.0, 1.0, 0.0])

        diverse_selected = select_mmr(
            [c_best, c_dup, c_diverse], lambda_param=0.55, top_k=2, enabled=True
        )
        assert [c.chunk_id for c in diverse_selected] == ["c-best", "c-div"]
        assert [c.mmr_position for c in diverse_selected] == [1, 2]

        disabled_selected = select_mmr(
            [_make_candidate("a", fused_score=0.5), _make_candidate("b", fused_score=0.4)],
            top_k=2,
            enabled=False,
        )
        assert [c.chunk_id for c in disabled_selected] == ["a", "b"]

        missing_vec_selected = select_mmr(
            [
                _make_candidate("m1", fused_score=0.5, dense_vector=None),
                _make_candidate("m2", fused_score=0.4, dense_vector=None),
            ],
            lambda_param=0.7,
            top_k=2,
            enabled=True,
        )
        assert [c.chunk_id for c in missing_vec_selected] == ["m1", "m2"]


class TestFastEmbedRerankerAndDegradedMode:
    """Validate locked local reranker behavior, caching, finite checks, and safe degradation."""

    def test_rejects_non_locked_reranker_model(self) -> None:
        with pytest.raises(ValueError, match="Xenova/ms-marco-MiniLM-L-6-v2"):
            FastEmbedReranker(model_name="BAAI/bge-reranker-base")

    async def test_reranker_batches_caches_model_and_sorts_deterministically(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        init_calls = 0
        rerank_batches: list[list[str]] = []

        class FakeCrossEncoder:
            def __init__(self, *, model_name: str, cache_dir: str | None = None) -> None:
                nonlocal init_calls
                assert model_name == LOCKED_RERANKER_MODEL
                init_calls += 1

            def rerank(self, query: str, documents: list[str], batch_size: int = 8) -> list[float]:
                assert query == "How does Qdrant hybrid search work?"
                rerank_batches.append(list(documents))
                # Score third passage highest, tie between 1 and 2 broken by fused_score
                assert batch_size == 2
                return [1.25, 1.25, 8.75]

        monkeypatch.setattr(
            "app.services.reranking.fastembed_reranker.TextCrossEncoder", FakeCrossEncoder
        )

        reranker = FastEmbedReranker(model_name=LOCKED_RERANKER_MODEL, cache_dir=None)
        candidates = [
            _make_candidate("c1", fused_score=0.01, text="General background"),
            _make_candidate("c2", fused_score=0.05, text="Slightly closer background"),
            _make_candidate("c3", fused_score=0.02, text="Exact Qdrant hybrid search answer"),
        ]

        out1 = await reranker.rerank(
            query="How does Qdrant hybrid search work?",
            candidates=candidates,
            top_n=2,
            batch_size=2,
        )
        out2 = await reranker.rerank(
            query="How does Qdrant hybrid search work?",
            candidates=candidates,
            top_n=2,
            batch_size=2,
        )

        assert init_calls == 1  # singleton reused cleanly
        assert [c.chunk_id for c in out1] == ["c3", "c2"]
        assert [c.final_rank for c in out1] == [1, 2]
        assert out1[0].reranker_score == 8.75
        assert [c.chunk_id for c in out2] == ["c3", "c2"]

    async def test_reranker_rejects_non_finite_scores_and_pipeline_degrades_safely(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class BrokenCrossEncoder:
            def __init__(self, *, model_name: str, cache_dir: str | None = None) -> None:
                pass

            def rerank(self, query: str, documents: list[str], batch_size: int = 8) -> list[float]:
                del query, documents, batch_size
                return [float("nan")]

        monkeypatch.setattr(
            "app.services.reranking.fastembed_reranker.TextCrossEncoder", BrokenCrossEncoder
        )

        reranker = FastEmbedReranker(model_name=LOCKED_RERANKER_MODEL)
        with pytest.raises(ValueError, match="non-finite"):
            await reranker.rerank(
                query="test",
                candidates=[_make_candidate("c1")],
                top_n=1,
            )

        # Verify pipeline falls back cleanly to MMR order when allowed
        settings = Settings(RERANKER_ENABLED=True, RERANKER_ALLOW_DEGRADED_FALLBACK=True)
        fake_plan = QueryPlan(
            intent="factual",
            standalone_query="What is Qdrant?",
            strategy="single",
            search_queries=("What is Qdrant?",),
            sub_questions=(),
            rewritten=False,
            used_fallback=False,
            planning_latency_ms=4.0,
        )
        fake_planner = SimpleNamespace(plan=AsyncMock(return_value=fake_plan))
        fake_search_out = SimpleNamespace(
            ranked_lists=[
                RankedRetrievalList(
                    query_id="q-1",
                    query_text="What is Qdrant?",
                    retriever_type="dense",
                    hits=[_make_hit("c-mmr-1", dense_vector=[1.0, 0.0])],
                )
            ],
            searched_document_ids=["doc-1"],
            has_completed_documents=True,
            dense_candidate_count=1,
            sparse_candidate_count=0,
            dense_latency_ms=5.0,
            sparse_latency_ms=2.0,
        )
        fake_retriever = SimpleNamespace(retrieve_for_plan=AsyncMock(return_value=fake_search_out))
        fake_embedder = SimpleNamespace(get_token_counter=lambda: OfflineFallbackTokenCounter())
        failing_reranker = SimpleNamespace(
            model_name=LOCKED_RERANKER_MODEL,
            rerank=AsyncMock(side_effect=RuntimeError("CPU rerank failure")),
        )

        pipeline = AdaptiveRetrievalPipeline(
            query_planner=cast(QueryPlanner, fake_planner),
            hybrid_retriever=cast(HybridRetriever, fake_retriever),
            embedding_provider=cast(EmbeddingProvider, fake_embedder),
            reranker=cast(RerankerProvider, failing_reranker),
            settings=settings,
        )
        events = [
            ev
            async for ev in pipeline.execute(
                user_id="user-1",
                collection_id="col-1",
                conversation_id="conv-1",
                selected_document_ids=[],
                original_question="What is Qdrant?",
                recent_history=[],
                llm_provider=_StubPlannerProvider([]),
                request_id="req-deg",
            )
        ]
        outcome = events[-1]
        assert isinstance(outcome, PipelineOutcome)
        assert outcome.degraded_reranker is True
        assert outcome.retrieval_metadata.degraded_flags == ["reranker_degraded"]
        assert outcome.built_context is not None
        assert outcome.built_context.source_map[1].chunk_id == "c-mmr-1"


class TestPhase5ContextAndEndToEndChat:
    """Validate context sub-question balancing, metadata isolation, and SSE stages."""

    def test_context_builder_covers_multiple_sub_questions_within_token_budget(self) -> None:
        candidates = [
            _make_candidate(
                "sq1-a",
                sub_qs=("sq-1",),
                reranker_score=9.0,
                page_number=2,
                token_count=20,
                text="Sub-question 1 primary fact.",
            ),
            _make_candidate(
                "sq1-b",
                sub_qs=("sq-1",),
                reranker_score=8.5,
                page_number=3,
                token_count=20,
                text="Sub-question 1 secondary fact.",
            ),
            _make_candidate(
                "sq2-a",
                sub_qs=("sq-2",),
                reranker_score=7.5,
                page_number=None,
                section="Conclusion",
                token_count=20,
                text="Sub-question 2 primary fact.",
            ),
        ]
        built = build_citation_context(
            candidates,
            max_chunks=2,
            max_tokens=100,
            token_counter=OfflineFallbackTokenCounter(),
        )
        selected = [built.source_map[cid] for cid in sorted(built.source_map)]
        assert [c.chunk_id for c in selected] == ["sq1-a", "sq2-a"]
        assert selected[0].page_number == 2
        assert selected[1].page_number is None
        assert selected[1].section == "Conclusion"

    async def test_follow_up_rewrite_and_no_retrieval_preserve_user_message_and_metadata(
        self,
        client: AsyncClient,
        app_instance: FastAPI,
        mock_qdrant_client: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        app_instance.state.settings.QUERY_PLANNER_POLICY = "always"
        headers, user_id = await _register_and_login(client, email="phase5@example.com")
        col_id = await _create_collection(client, headers, "Adaptive Collection")
        doc_id = await _seed_document(app_instance, user_id=user_id, collection_id=col_id)

        mock_qdrant_client.query_points = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="c-1",
                        score=0.92,
                        vector={"dense": [0.25, 0.25, 0.25, 0.25]},
                        payload={
                            "chunk_id": "c-1",
                            "document_id": doc_id,
                            "user_id": user_id,
                            "collection_id": col_id,
                            "source_name": "architecture.pdf",
                            "file_type": "pdf",
                            "page_number": 4,
                            "section": None,
                            "chunk_index": 0,
                            "text": "The suggested solution uses bounded ARQ worker retries.",
                            "token_count": 9,
                        },
                    )
                ]
            )
        )

        # Call 1: conversational greeting -> no retrieval; Call 2: rewritten follow-up -> retrieval
        planner_outputs = [
            json.dumps(
                {
                    "intent": "conversational",
                    "standalone_query": "Hello",
                    "strategy": "no_retrieval",
                    "search_queries": [],
                    "sub_questions": [],
                }
            ),
            json.dumps(
                {
                    "intent": "follow_up",
                    "standalone_query": (
                        "What solution does architecture.pdf suggest for worker failures?"
                    ),
                    "strategy": "single",
                    "search_queries": [
                        "What solution does architecture.pdf suggest for worker failures?"
                    ],
                    "sub_questions": [],
                }
            ),
        ]

        async def fake_complete_chat(
            _self: object, _messages: object, *, max_tokens: int | None = None
        ) -> tuple[str, TokenUsage]:
            del max_tokens
            return planner_outputs.pop(0), TokenUsage(
                input_tokens=10, output_tokens=12, total_tokens=22
            )

        stream_responses = [
            "Hello! Ask me anything about your documents.",
            "It suggests bounded ARQ worker retries [1].",
        ]

        async def fake_stream_chat(
            _self: object, _messages: object, *, cancel_event: asyncio.Event | None = None
        ) -> AsyncIterator[LLMStreamChunk]:
            del cancel_event
            yield LLMStreamChunk(
                text_delta=stream_responses.pop(0),
                token_usage=TokenUsage(input_tokens=20, output_tokens=8, total_tokens=28),
            )

        monkeypatch.setattr(GroqProvider, "complete_chat", fake_complete_chat)
        monkeypatch.setattr(GroqProvider, "stream_chat", fake_stream_chat)
        monkeypatch.setattr(GeminiProvider, "complete_chat", fake_complete_chat)

        conv_id = (
            await client.post(
                f"/api/v1/collections/{col_id}/conversations",
                headers=headers,
                json={},
            )
        ).json()["id"]

        # 1. Greeting uses no_retrieval and does NOT call Qdrant
        greet_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "Hello!", "client_message_id": "p5-greet"},
        )
        assert greet_resp.status_code == 200
        assert mock_qdrant_client.query_points.call_count == 0
        greet_frames = _parse_sse_frames(greet_resp.text)
        greet_stages = [p["stage"] for name, p in greet_frames if name == "status"]
        assert greet_stages == ["understanding_question", "generating_answer"]
        assert greet_frames[-1][1]["citations"] == []

        # 2. Follow-up triggers rewriting_query + hybrid search without overwriting wording
        followup_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "What solutions does it suggest?", "client_message_id": "p5-followup"},
        )
        assert followup_resp.status_code == 200
        assert mock_qdrant_client.query_points.call_count == 2  # 1 dense + 1 sparse
        fu_frames = _parse_sse_frames(followup_resp.text)
        fu_stages = [p["stage"] for name, p in fu_frames if name == "status"]
        assert fu_stages == [
            "understanding_question",
            "rewriting_query",
            "searching_documents",
            "fusing_results",
            "diversifying_results",
            "generating_answer",
        ]

        # Normal API listing preserves original wording & hides internal retrieval diagnostics
        api_msgs = (
            await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
        ).json()["items"]
        assert api_msgs[2]["content"] == "What solutions does it suggest?"
        assert "retrieval_metadata" not in api_msgs[3]

        # Internal MongoDB document stores full Phase 5 diagnostics
        msg_repo = MessageRepository(app_instance.state.mongodb.get_database())
        stored_msgs, _ = await msg_repo.list_by_conversation(
            conversation_id=conv_id, user_id=user_id, page=1, page_size=10
        )
        meta = stored_msgs[-1].retrieval_metadata
        assert meta is not None
        assert meta.intent == "follow_up"
        assert meta.strategy == "single"
        assert (
            meta.standalone_query
            == "What solution does architecture.pdf suggest for worker failures?"
        )
        assert meta.dense_candidate_count == 1
        assert meta.sparse_candidate_count == 1
        assert meta.reranked_candidate_count == 0
        assert meta.mmr_candidate_count == 1
        assert meta.final_context_count == 1
        assert meta.total_retrieval_latency_ms is not None
        assert meta.total_retrieval_latency_ms >= 0.0


class TestCorrectedPipelineOrderAndFinalMMR:
    """Validate rerank -> final MMR ordering, score normalization, diversity, and config."""

    def test_reranker_score_normalization_handles_negatives_equals_and_rejects_invalid(
        self,
    ) -> None:
        neg = [
            _make_candidate("c1", reranker_score=-12.0),
            _make_candidate("c2", reranker_score=-5.0),
            _make_candidate("c3", reranker_score=-2.0),
        ]
        norm_neg = normalize_candidate_relevance(neg, relevance_source="reranker")
        assert norm_neg["c1"] == pytest.approx(0.0)
        assert norm_neg["c2"] == pytest.approx(0.7)
        assert norm_neg["c3"] == pytest.approx(1.0)

        eq = [
            _make_candidate("e1", reranker_score=3.5),
            _make_candidate("e2", reranker_score=3.5),
        ]
        norm_eq = normalize_candidate_relevance(eq, relevance_source="reranker")
        assert norm_eq == {"e1": 1.0, "e2": 1.0}

        with pytest.raises(ValueError, match="non-finite"):
            normalize_candidate_relevance(
                [_make_candidate("nan", reranker_score=float("nan"))],
                relevance_source="reranker",
            )
        with pytest.raises(ValueError, match="non-finite"):
            normalize_candidate_relevance(
                [_make_candidate("inf", reranker_score=float("inf"))],
                relevance_source="reranker",
            )

    def test_final_mmr_suppresses_duplicates_prefers_doc_diversity_and_is_deterministic(
        self,
    ) -> None:
        d1_a = RetrievedCandidate(
            chunk_id="d1-a",
            document_id="doc-1",
            user_id="user-1",
            collection_id="col-1",
            source_name="doc1.pdf",
            file_type="pdf",
            page_number=1,
            section=None,
            chunk_index=0,
            text="Doc 1 primary",
            token_count=4,
            dense_vector=[1.0, 0.0, 0.0],
            fused_score=0.04,
            reranker_score=-1.0,
        )
        d1_dup = RetrievedCandidate(
            chunk_id="d1-dup",
            document_id="doc-1",
            user_id="user-1",
            collection_id="col-1",
            source_name="doc1.pdf",
            file_type="pdf",
            page_number=2,
            section=None,
            chunk_index=1,
            text="Doc 1 duplicate",
            token_count=4,
            dense_vector=[0.999, 0.01, 0.0],
            fused_score=0.039,
            reranker_score=-1.1,
        )
        d2 = RetrievedCandidate(
            chunk_id="d2",
            document_id="doc-2",
            user_id="user-1",
            collection_id="col-1",
            source_name="doc2.md",
            file_type="md",
            page_number=None,
            section="Overview",
            chunk_index=0,
            text="Doc 2 distinct",
            token_count=4,
            dense_vector=[0.0, 1.0, 0.0],
            fused_score=0.035,
            reranker_score=-2.5,
        )
        d3_tail = RetrievedCandidate(
            chunk_id="d3-tail",
            document_id="doc-3",
            user_id="user-1",
            collection_id="col-1",
            source_name="doc3.txt",
            file_type="txt",
            page_number=None,
            section=None,
            chunk_index=0,
            text="Low relevance distractor",
            token_count=4,
            dense_vector=[0.0, 0.0, 1.0],
            fused_score=0.01,
            reranker_score=-9.0,
        )

        forward = select_mmr([d1_a, d1_dup, d2, d3_tail], lambda_param=0.70, top_k=2, enabled=True)
        reversed_order = select_mmr(
            [d3_tail, d2, d1_dup, d1_a], lambda_param=0.70, top_k=2, enabled=True
        )
        assert [c.chunk_id for c in forward] == ["d1-a", "d2"]
        assert [c.chunk_id for c in reversed_order] == ["d1-a", "d2"]

    def test_final_mmr_covers_subquestions_and_ignores_irrelevant_subq_noise(self) -> None:
        sq1_a = _make_candidate(
            "sq1-a", sub_qs=("sq-1",), reranker_score=8.0, dense_vector=[1.0, 0.0, 0.0]
        )
        sq1_b = _make_candidate(
            "sq1-b", sub_qs=("sq-1",), reranker_score=7.5, dense_vector=[0.9, 0.2, 0.0]
        )
        sq2_rel = _make_candidate(
            "sq2-rel", sub_qs=("sq-2",), reranker_score=4.0, dense_vector=[0.0, 1.0, 0.0]
        )
        sq3_noise = _make_candidate(
            "sq3-noise", sub_qs=("sq-3",), reranker_score=-10.0, dense_vector=[0.0, 0.0, 1.0]
        )

        chosen = select_mmr(
            [sq1_a, sq1_b, sq2_rel, sq3_noise],
            lambda_param=0.70,
            top_k=3,
            enabled=True,
            relevance_source="reranker",
        )
        ids = [c.chunk_id for c in chosen]
        assert "sq1-a" in ids
        assert "sq2-rel" in ids
        assert "sq1-b" in ids
        assert "sq3-noise" not in ids

    async def test_pipeline_runs_reranking_before_final_mmr_and_omits_when_disabled(self) -> None:
        fake_plan = QueryPlan(
            intent="comparative",
            standalone_query="Compare A and B",
            strategy="single",
            search_queries=("Compare A and B",),
            sub_questions=(),
            rewritten=False,
            used_fallback=False,
            planning_latency_ms=3.0,
        )
        hits = [
            _make_hit("a1", score=0.90, document_id="doc-1", dense_vector=[1.0, 0.0, 0.0]),
            _make_hit("a2", score=0.88, document_id="doc-1", dense_vector=[0.999, 0.01, 0.0]),
            _make_hit("b1", score=0.84, document_id="doc-2", dense_vector=[0.0, 1.0, 0.0]),
            _make_hit("t1", score=0.50, document_id="doc-3", dense_vector=[0.0, 0.0, 1.0]),
        ]
        fake_retriever = SimpleNamespace(
            retrieve_for_plan=AsyncMock(
                return_value=SimpleNamespace(
                    ranked_lists=[
                        RankedRetrievalList(
                            query_id="q-1",
                            query_text="Compare A and B",
                            retriever_type="dense",
                            hits=hits,
                        )
                    ],
                    searched_document_ids=["doc-1", "doc-2"],
                    has_completed_documents=True,
                    dense_candidate_count=3,
                    sparse_candidate_count=0,
                    dense_latency_ms=4.0,
                    sparse_latency_ms=2.0,
                )
            )
        )
        fake_embedder = SimpleNamespace(get_token_counter=lambda: OfflineFallbackTokenCounter())

        rerank_calls = 0

        async def fake_rerank(
            *,
            query: str,
            candidates: list[RetrievedCandidate],
            top_n: int,
            batch_size: int = 8,
        ) -> list[RetrievedCandidate]:
            del query, batch_size
            nonlocal rerank_calls
            rerank_calls += 1
            assert top_n == len(candidates)
            scores = {"a1": 7.0, "a2": 6.9, "b1": 6.2, "t1": -4.0}
            out: list[RetrievedCandidate] = []
            for rank, c in enumerate(candidates, start=1):
                out.append(
                    RetrievedCandidate(
                        chunk_id=c.chunk_id,
                        document_id=c.document_id,
                        user_id=c.user_id,
                        collection_id=c.collection_id,
                        source_name=c.source_name,
                        file_type=c.file_type,
                        page_number=c.page_number,
                        section=c.section,
                        chunk_index=c.chunk_index,
                        text=c.text,
                        token_count=c.token_count,
                        dense_vector=c.dense_vector,
                        retrieval_query_ids=c.retrieval_query_ids,
                        query_texts=c.query_texts,
                        retriever_types=c.retriever_types,
                        dense_rank=c.dense_rank,
                        sparse_rank=c.sparse_rank,
                        dense_score=c.dense_score,
                        sparse_score=c.sparse_score,
                        matched_sub_question_ids=c.matched_sub_question_ids,
                        fused_score=c.fused_score,
                        mmr_position=c.mmr_position,
                        reranker_score=scores[c.chunk_id],
                        final_rank=rank,
                    )
                )
            return out

        fake_reranker = SimpleNamespace(
            model_name=LOCKED_RERANKER_MODEL,
            rerank=AsyncMock(side_effect=fake_rerank),
        )

        # 1. Reranker ENABLED: emits reranking_evidence BEFORE diversifying_results
        enabled_settings = Settings(
            RERANKER_ENABLED=True,
            FINAL_MMR_ENABLED=True,
            FINAL_MMR_LAMBDA=0.70,
            FINAL_CONTEXT_CHUNKS=2,
        )
        planner_stub = cast(QueryPlanner, SimpleNamespace(plan=AsyncMock(return_value=fake_plan)))
        pipeline_on = AdaptiveRetrievalPipeline(
            query_planner=planner_stub,
            hybrid_retriever=cast(HybridRetriever, fake_retriever),
            embedding_provider=cast(EmbeddingProvider, fake_embedder),
            reranker=cast(RerankerProvider, fake_reranker),
            settings=enabled_settings,
        )
        events_on = [
            ev
            async for ev in pipeline_on.execute(
                user_id="u1",
                collection_id="c1",
                conversation_id="conv1",
                selected_document_ids=[],
                original_question="Compare A and B",
                recent_history=[],
                llm_provider=_StubPlannerProvider([]),
                request_id="req-on",
            )
        ]
        stages_on = [ev.stage for ev in events_on if isinstance(ev, PipelineStageEvent)]
        assert stages_on == [
            "understanding_question",
            "searching_documents",
            "fusing_results",
            "reranking_evidence",
            "diversifying_results",
        ]
        outcome_on = events_on[-1]
        assert isinstance(outcome_on, PipelineOutcome)
        assert rerank_calls == 1
        assert [c.chunk_id for c in outcome_on.candidates] == ["a1", "b1"]  # a2 dup suppressed!
        assert outcome_on.retrieval_metadata.reranked_candidate_count == 4
        assert outcome_on.retrieval_metadata.mmr_candidate_count == 2

        # 2. Reranker DISABLED: omits reranking_evidence and uses fused scores in Final MMR
        disabled_settings = Settings(
            RERANKER_ENABLED=False,
            FINAL_MMR_ENABLED=True,
            FINAL_CONTEXT_CHUNKS=2,
        )
        pipeline_off = AdaptiveRetrievalPipeline(
            query_planner=planner_stub,
            hybrid_retriever=cast(HybridRetriever, fake_retriever),
            embedding_provider=cast(EmbeddingProvider, fake_embedder),
            reranker=cast(RerankerProvider, fake_reranker),
            settings=disabled_settings,
        )
        events_off = [
            ev
            async for ev in pipeline_off.execute(
                user_id="u1",
                collection_id="c1",
                conversation_id="conv1",
                selected_document_ids=[],
                original_question="Compare A and B",
                recent_history=[],
                llm_provider=_StubPlannerProvider([]),
                request_id="req-off",
            )
        ]
        stages_off = [ev.stage for ev in events_off if isinstance(ev, PipelineStageEvent)]
        assert stages_off == [
            "understanding_question",
            "searching_documents",
            "fusing_results",
            "diversifying_results",
        ]
        assert rerank_calls == 1  # Not called when disabled!
        outcome_off = events_off[-1]
        assert isinstance(outcome_off, PipelineOutcome)
        assert outcome_off.retrieval_metadata.reranked_candidate_count == 0
        assert [c.chunk_id for c in outcome_off.candidates] == ["a1", "b1"]

    def test_phase5_config_validation_and_evidence_based_defaults(self) -> None:
        defaults = Settings()
        assert defaults.RERANKER_ENABLED is False
        assert defaults.FINAL_MMR_ENABLED is True
        assert pytest.approx(0.70) == defaults.FINAL_MMR_LAMBDA
        assert defaults.RERANKER_CANDIDATES == 15
        assert defaults.FINAL_CONTEXT_CHUNKS == 6

        with pytest.raises(ValidationError):
            Settings(FINAL_CONTEXT_CHUNKS=10, RERANKER_CANDIDATES=8, RETRIEVAL_TOP_K=12)
        with pytest.raises(ValidationError):
            Settings(RERANKER_CANDIDATES=35, FUSION_TOP_K=30)
        with pytest.raises(ValidationError):
            Settings(FINAL_MMR_LAMBDA=1.5)


class TestMultiEntityCoverageCorrection:
    """General regression tests ensuring multi-entity, multi-attribute evidence balance."""

    async def test_planner_repairs_dropped_entities_when_splitting_multi_entity_query(
        self,
    ) -> None:
        settings = Settings(MAX_SUB_QUESTIONS=4, MAX_SEARCH_QUERIES=4)
        planner = QueryPlanner(settings)

        # Simulate an LLM decomposing only by attribute and omitting named entities
        stub = _StubPlannerProvider(
            [
                json.dumps(
                    {
                        "intent": "comparative",
                        "standalone_query": (
                            "Compare location, technology, main challenge, and solution "
                            "for Project Alpha and Project Beta."
                        ),
                        "strategy": "decompose",
                        "entities": ["Project Alpha", "Project Beta"],
                        "search_queries": ["Project Alpha overview", "Project Beta overview"],
                        "sub_questions": [
                            "What is the location?",
                            "What technology is used?",
                            "What is the main challenge?",
                            "What is the solution?",
                        ],
                    }
                )
            ]
        )

        plan = await planner.plan(
            original_question=(
                "For Project Alpha and Project Beta, give location, technology, challenge, "
                "and solution."
            ),
            recent_history=[],
            llm_provider=stub,
            request_id="req-ent",
            user_id="u1",
            conversation_id="c1",
        )
        assert plan.entities == ("Project Alpha", "Project Beta")
        assert plan.strategy == "decompose"
        joined = " ".join(plan.sub_questions).lower()
        assert "alpha" in joined
        assert "beta" in joined

    async def test_multi_entity_and_reversed_order_and_comparative_coverage(self) -> None:
        # Simulate two multi-chunk documents where Doc B slightly outscores Doc A plus distractors
        settings = Settings(RERANKER_ENABLED=False, FINAL_MMR_ENABLED=True, FINAL_CONTEXT_CHUNKS=6)
        doc_a_chunks = [
            _make_hit(
                "a-tech-loc",
                score=0.76,
                document_id="doc-a",
                text="Entity Alpha uses solar storage in Region North.",
                dense_vector=[0.8, 0.2, 0.0],
            ),
            _make_hit(
                "a-chal",
                score=0.84,
                document_id="doc-a",
                text="Entity Alpha main challenge is intermittent cloud cover.",
                dense_vector=[0.78, 0.22, 0.0],
            ),
            _make_hit(
                "a-sol",
                score=0.74,
                document_id="doc-a",
                text="Entity Alpha solution uses predictive forecasting.",
                dense_vector=[0.75, 0.25, 0.0],
            ),
        ]
        doc_b_chunks = [
            _make_hit(
                "b-tech-loc",
                score=0.91,
                document_id="doc-b",
                text="Entity Beta uses offshore wind in Region Coast.",
                dense_vector=[0.1, 0.9, 0.0],
            ),
            _make_hit(
                "b-chal",
                score=0.89,
                document_id="doc-b",
                text="Entity Beta main challenge is remote turbine upkeep.",
                dense_vector=[0.12, 0.88, 0.0],
            ),
            _make_hit(
                "b-sol",
                score=0.88,
                document_id="doc-b",
                text="Entity Beta solution uses inspection drones.",
                dense_vector=[0.14, 0.86, 0.0],
            ),
        ]
        distractor = _make_hit(
            "dist-0",
            score=0.45,
            document_id="doc-dist",
            text="Unrelated deployment appendix notes.",
            dense_vector=[0.0, 0.0, 1.0],
        )

        # Attribute-only sub-questions where Doc B dominates dense ranks 1..3
        all_hits = [*doc_b_chunks, *doc_a_chunks, distractor]
        fake_retriever = SimpleNamespace(
            retrieve_for_plan=AsyncMock(
                return_value=SimpleNamespace(
                    ranked_lists=[
                        RankedRetrievalList(
                            "sq-1", "location", "dense", list(all_hits), sub_question_id="sq-1"
                        ),
                        RankedRetrievalList(
                            "sq-2", "technology", "dense", list(all_hits), sub_question_id="sq-2"
                        ),
                        RankedRetrievalList(
                            "sq-3",
                            "challenge",
                            "dense",
                            [doc_a_chunks[1], *doc_b_chunks, doc_a_chunks[0], doc_a_chunks[2]],
                            sub_question_id="sq-3",
                        ),
                        RankedRetrievalList(
                            "sq-4", "solution", "dense", list(all_hits), sub_question_id="sq-4"
                        ),
                    ],
                    searched_document_ids=["doc-a", "doc-b", "doc-dist"],
                    has_completed_documents=True,
                    dense_candidate_count=10,
                    sparse_candidate_count=0,
                    dense_latency_ms=4.0,
                    sparse_latency_ms=0.0,
                )
            )
        )
        fake_embedder = SimpleNamespace(get_token_counter=lambda: OfflineFallbackTokenCounter())

        for q_text, entities in [
            (
                "For each entity, give location, technology, challenge and solution.",
                (),
            ),
            (
                "For Entity Beta and Entity Alpha, give location, technology, challenge, solution.",
                ("Entity Beta", "Entity Alpha"),
            ),
            (
                "Compare how Entity Alpha and Entity Beta handle their operational challenges.",
                ("Entity Alpha", "Entity Beta"),
            ),
        ]:
            plan = QueryPlan(
                intent="comparative",
                standalone_query=q_text,
                strategy="decompose",
                search_queries=(q_text,),
                sub_questions=(
                    "What is location?",
                    "What is technology?",
                    "What is challenge?",
                    "What is solution?",
                ),
                rewritten=False,
                used_fallback=False,
                planning_latency_ms=2.0,
                entities=entities,
            )
            planner_obj = cast(QueryPlanner, SimpleNamespace(plan=AsyncMock(return_value=plan)))
            pipe = AdaptiveRetrievalPipeline(
                query_planner=planner_obj,
                hybrid_retriever=cast(HybridRetriever, fake_retriever),
                embedding_provider=cast(EmbeddingProvider, fake_embedder),
                reranker=None,
                settings=settings,
            )
            events = [
                ev
                async for ev in pipe.execute(
                    user_id="u1",
                    collection_id="c1",
                    conversation_id="conv1",
                    selected_document_ids=[],
                    original_question=q_text,
                    recent_history=[],
                    llm_provider=_StubPlannerProvider([]),
                    request_id="req-bal",
                )
            ]
            outcome = events[-1]
            assert isinstance(outcome, PipelineOutcome)
            assert outcome.built_context is not None
            ctx = outcome.built_context.context_text
            # Balanced 3 chunks from doc-a and 3 chunks from doc-b (0 distractors!)
            assert sum(1 for c in outcome.candidates if c.document_id == "doc-a") == 3
            assert sum(1 for c in outcome.candidates if c.document_id == "doc-b") == 3
            assert "dist-0" not in {c.chunk_id for c in outcome.candidates}
            assert "Region North" in ctx and "predictive forecasting" in ctx
            assert "Region Coast" in ctx and "inspection drones" in ctx

    @pytest.mark.parametrize("split", [False, True])
    async def test_single_entity_question_excludes_unrelated_entity_document(
        self, split: bool
    ) -> None:
        settings = Settings(RERANKER_ENABLED=False, FINAL_MMR_ENABLED=True, FINAL_CONTEXT_CHUNKS=6)
        single_plan = QueryPlan(
            intent="multi_part" if split else "factual",
            standalone_query="Tell me about Project Alpha technology and location.",
            strategy="decompose" if split else "single",
            search_queries=("Tell me about Project Alpha technology and location.",),
            sub_questions=("technology", "location") if split else (),
            rewritten=False,
            used_fallback=False,
            planning_latency_ms=2.0,
            entities=("Project Alpha",),
        )
        fake_retriever = SimpleNamespace(
            retrieve_for_plan=AsyncMock(
                return_value=SimpleNamespace(
                    ranked_lists=[
                        RankedRetrievalList(
                            "q-1",
                            single_plan.standalone_query,
                            "dense",
                            [
                                _make_hit(
                                    "alpha-1",
                                    score=0.88,
                                    document_id="doc-alpha",
                                    text="Project Alpha uses solar in North.",
                                    dense_vector=[1.0, 0.0],
                                ),
                                _make_hit(
                                    "beta-1",
                                    score=0.61,
                                    document_id="doc-beta",
                                    text="Project Beta uses wind offshore.",
                                    dense_vector=[0.0, 1.0],
                                ),
                            ],
                        )
                    ],
                    searched_document_ids=["doc-alpha", "doc-beta"],
                    has_completed_documents=True,
                    dense_candidate_count=2,
                    sparse_candidate_count=0,
                    dense_latency_ms=2.0,
                    sparse_latency_ms=0.0,
                )
            )
        )
        pipe = AdaptiveRetrievalPipeline(
            query_planner=cast(
                QueryPlanner, SimpleNamespace(plan=AsyncMock(return_value=single_plan))
            ),
            hybrid_retriever=cast(HybridRetriever, fake_retriever),
            embedding_provider=cast(
                EmbeddingProvider,
                SimpleNamespace(get_token_counter=lambda: OfflineFallbackTokenCounter()),
            ),
            reranker=None,
            settings=settings,
        )
        events = [
            ev
            async for ev in pipe.execute(
                user_id="u1",
                collection_id="c1",
                conversation_id="conv1",
                selected_document_ids=[],
                original_question="Tell me about Project Alpha.",
                recent_history=[],
                llm_provider=_StubPlannerProvider([]),
                request_id="req-single",
            )
        ]
        outcome = events[-1]
        assert isinstance(outcome, PipelineOutcome)
        assert [c.document_id for c in outcome.candidates] == ["doc-alpha"]

    async def test_partial_attribute_doc_filtering_unsupported_and_both_providers_and_isolation(
        self,
        client: AsyncClient,
        app_instance: FastAPI,
        mock_qdrant_client: AsyncMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        headers_u1, u1 = await _register_and_login(client, email="owner.sv@example.com")
        headers_u2, _u2 = await _register_and_login(client, email="other.sv@example.com")
        col_id = await _create_collection(client, headers_u1, "Multi-Entity Corpus")
        doc1_id = await _seed_document(
            app_instance, user_id=u1, collection_id=col_id, filename="alpha_partial.md"
        )
        doc2_id = await _seed_document(
            app_instance, user_id=u1, collection_id=col_id, filename="beta_full.md"
        )

        # Partial Alpha (missing location) + Full Beta
        partial_points = [
            SimpleNamespace(
                id="c-alpha",
                score=0.82,
                vector={"dense": [0.8, 0.2]},
                payload={
                    "chunk_id": "c-alpha",
                    "document_id": doc1_id,
                    "user_id": u1,
                    "collection_id": col_id,
                    "source_name": "alpha_partial.md",
                    "file_type": "md",
                    "page_number": None,
                    "section": "Alpha",
                    "chunk_index": 0,
                    "text": (
                        "# Alpha\nTechnology: Solar.\nMain challenge: Clouds.\nSolution: Batteries."
                    ),
                    "token_count": 12,
                },
            ),
            SimpleNamespace(
                id="c-beta",
                score=0.86,
                vector={"dense": [0.2, 0.8]},
                payload={
                    "chunk_id": "c-beta",
                    "document_id": doc2_id,
                    "user_id": u1,
                    "collection_id": col_id,
                    "source_name": "beta_full.md",
                    "file_type": "md",
                    "page_number": None,
                    "section": "Beta",
                    "chunk_index": 0,
                    "text": (
                        "# Beta\nLocation: Coast.\nTechnology: Wind.\nMain challenge: Access.\n"
                        "Solution: Drones."
                    ),
                    "token_count": 16,
                },
            ),
        ]

        async def filter_aware_qdrant(**kwargs: object) -> SimpleNamespace:
            qf = kwargs["query_filter"]
            allowed_docs: set[str] | None = None
            for cond in getattr(qf, "must", []):
                if cond.key == "document_id" and hasattr(cond.match, "any"):
                    allowed_docs = set(cond.match.any)
            pts = [
                p
                for p in partial_points
                if allowed_docs is None or p.payload["document_id"] in allowed_docs
            ]
            # Empty hits when unsupported sports query is passed
            return SimpleNamespace(points=pts)

        mock_qdrant_client.query_points = AsyncMock(side_effect=filter_aware_qdrant)

        async def fake_complete(
            _self: object, messages: list[BaseMessage], *, max_tokens: int | None = None
        ) -> tuple[str, TokenUsage | None]:
            del max_tokens
            q_content = str(messages[-1].content)
            if "fifa" in q_content.lower():
                return (
                    json.dumps(
                        {
                            "intent": "factual",
                            "standalone_query": "Who won the 2022 FIFA World Cup?",
                            "strategy": "single",
                            "entities": [],
                            "search_queries": ["2022 FIFA World Cup winner"],
                            "sub_questions": [],
                        }
                    ),
                    None,
                )
            return (
                json.dumps(
                    {
                        "intent": "comparative",
                        "standalone_query": "Compare Alpha and Beta attributes.",
                        "strategy": "decompose",
                        "entities": ["Alpha", "Beta"],
                        "search_queries": ["Alpha solar solution", "Beta wind solution"],
                        "sub_questions": [
                            "Alpha location, technology, challenge, solution",
                            "Beta location, technology, challenge, solution",
                        ],
                    }
                ),
                None,
            )

        captured_prompts: list[str] = []

        async def fake_stream(
            _self: object, messages: list[BaseMessage], *, cancel_event: asyncio.Event | None = None
        ) -> AsyncIterator[LLMStreamChunk]:
            del cancel_event
            captured_prompts.append(str(messages[-1].content))
            yield LLMStreamChunk(
                text_delta=(
                    "Alpha uses Solar [1] (location not specified); Beta uses Wind in Coast [2]."
                ),
                token_usage=TokenUsage(input_tokens=30, output_tokens=15, total_tokens=45),
            )

        monkeypatch.setattr(GroqProvider, "complete_chat", fake_complete)
        monkeypatch.setattr(GroqProvider, "stream_chat", fake_stream)
        monkeypatch.setattr(GeminiProvider, "complete_chat", fake_complete)
        monkeypatch.setattr(GeminiProvider, "stream_chat", fake_stream)

        # 1. Groq answers partial-info multi-doc query cleanly
        conv_id = (
            await client.post(
                f"/api/v1/collections/{col_id}/conversations", headers=headers_u1, json={}
            )
        ).json()["id"]
        r_groq = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers_u1,
            json={
                "content": "Give location, technology, challenge, solution for both.",
                "client_message_id": "g1",
            },
        )
        assert r_groq.status_code == 200
        assert "alpha_partial.md" in captured_prompts[-1]
        assert "beta_full.md" in captured_prompts[-1]
        assert "location not specified" in _parse_sse_frames(r_groq.text)[-1][1]["content"]

        # 2. Gemini answers same conversation cleanly after model switch
        await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers_u1,
            json={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
        )
        r_gemini = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers_u1,
            json={
                "content": "Give location, technology, challenge, solution for both.",
                "client_message_id": "m1",
            },
        )
        assert r_gemini.status_code == 200
        assert _parse_sse_frames(r_gemini.text)[-1][1]["provider"] == "gemini"

        # 3. Selected-document filtering excludes Beta completely
        await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers_u1,
            json={"selected_document_ids": [doc1_id]},
        )
        r_filt = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers_u1,
            json={"content": "Give details for both.", "client_message_id": "f1"},
        )
        assert r_filt.status_code == 200
        assert "alpha_partial.md" in captured_prompts[-1]
        assert "beta_full.md" not in captured_prompts[-1]

        # 4. Unsupported question returns insufficient evidence when Qdrant has no matches
        mock_qdrant_client.query_points = AsyncMock(return_value=SimpleNamespace(points=[]))
        r_unsupp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers_u1,
            json={"content": "Who won the 2022 FIFA World Cup?", "client_message_id": "u-fifa"},
        )
        assert r_unsupp.status_code == 200
        assert _parse_sse_frames(r_unsupp.text)[-1][1]["insufficient_evidence"] is True

        # 5. Cross-user isolation blocks u2 cleanly (404)
        assert (
            await client.post(
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers_u2,
                json={"content": "Leak data", "client_message_id": "x1"},
            )
        ).status_code == 404

    async def test_truncated_groq_plan_retains_comparison(self) -> None:
        from app.services.llm.groq_provider import GroqProvider

        settings = Settings()
        provider = GroqProvider(settings)
        question = "Compare both proposals and their costs."
        response = SimpleNamespace(
            content='{"intent":"comparative",',
            usage_metadata=None,
            response_metadata={"reasoning_tokens": 770},
        )
        from unittest.mock import patch

        with (
            patch("app.services.llm.groq_provider.ChatGroq") as client,
            patch.object(provider, "_api_key", "fake-test"),
        ):
            client.return_value.ainvoke = AsyncMock(return_value=response)
            plan = await QueryPlanner(settings).plan(
                original_question=question,
                recent_history=[],
                llm_provider=provider,
                request_id="r",
                user_id="u",
                conversation_id="c",
            )
        assert client.call_args.kwargs["reasoning_effort"] == "low"
        assert client.call_args.kwargs["max_tokens"] == settings.QUERY_PLANNER_MAX_TOKENS
        assert plan.used_fallback and plan.intent == "comparative"
        assert plan.search_queries == (question,)

    def test_budget_skips_oversized_block_and_keeps_citation_ids(self) -> None:
        hits = [
            _make_candidate(str(i), text=text)
            for i, text in enumerate(["first", "large " * 500, "last"])
        ]
        for order in (hits, hits[1:]):
            built = build_citation_context(
                order, max_chunks=3, max_tokens=100, token_counter=OfflineFallbackTokenCounter()
            )
            assert 0 < built.total_tokens <= 100
            if order is hits:
                assert built.source_map[2].text == "last"
