"""Deterministic regression tests for TOC-only deprioritization and partial/abstention grading."""

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

from app.core.config import Settings
from app.models.conversation import ConversationDocument
from app.services.ingestion.chunker import OfflineFallbackTokenCounter
from app.services.rag.candidates import RetrievedCandidate
from app.services.rag.context_builder import build_citation_context
from app.services.rag.mmr import is_contents_only_chunk, select_mmr
from app.services.rag.pipeline import AdaptiveRetrievalPipeline, PipelineStageEvent
from app.services.rag.query_planner import QueryPlanner
from app.services.rag.workflow import Workflow
from app.services.vector_store.qdrant_store import DenseSearchHit


def _cand(
    cid: str,
    doc_id: str,
    source_name: str,
    page: int,
    text: str,
    score: float,
    sq_ids: tuple[str, ...],
) -> RetrievedCandidate:
    return RetrievedCandidate(
        chunk_id=cid,
        document_id=doc_id,
        user_id="u1",
        collection_id="c1",
        source_name=source_name,
        file_type="pdf",
        page_number=page,
        section=None,
        chunk_index=0,
        text=text,
        token_count=20,
        fused_score=score,
        retrieval_query_ids=("sq-1",),
        query_texts=("q",),
        retriever_types=frozenset({"dense", "sparse"}),
        matched_sub_question_ids=sq_ids,
    )


class TestTOCDetectionAndMMR:
    def test_toc_detection_is_conservative(self) -> None:
        toc_only = (
            "Contents\n"
            "1. Introduction ............ 1\n"
            "2. What is Development? ..... 5\n"
            "3. Summary .................. 12"
        )
        assert is_contents_only_chunk(toc_only) is True

        toc_no_dots = (
            "Module 3: Development\n"
            "Contents\n"
            "1. Introduction\n"
            "2. What is Development?\n"
            "3. Capabilities\n"
            "4. Summary"
        )
        assert is_contents_only_chunk(toc_no_dots) is True

        contents_with_short_bullets = (
            "Contents\n"
            "- Policy: A formal course of action.\n"
            "- Governance: How decisions are made.\n"
            "- Development: Expanding people's choices."
        )
        assert is_contents_only_chunk(contents_with_short_bullets) is False

        toc_with_prose = (
            "Contents\n"
            "1. Overview ... 1\n"
            "2. Policy ..... 4\n"
            "This module introduces public policy as a purposive course of action "
            "followed by an actor in dealing with a problem."
        )
        assert is_contents_only_chunk(toc_with_prose) is False

        numbered_list = (
            "Key principles of governance:\n"
            "1. Accountability to citizens and stakeholders.\n"
            "2. Transparency in decision-making processes.\n"
            "3. Rule of law and fair enforcement."
        )
        assert is_contents_only_chunk(numbered_list) is False

    def test_decomposed_mmr_prefers_definition_over_toc_within_six_slots(self) -> None:
        toc_m3 = _cand(
            "m3-p1",
            "d3",
            "Module 3-Development.pdf",
            1,
            "Contents\n1. Introduction .... 1\n"
            "2. Development Definition .... 5\n3. Conclusion .... 10",
            0.0943,
            ("sq-3",),
        )
        def_m3 = _cand(
            "m3-p5",
            "d3",
            "Module 3-Development.pdf",
            5,
            "Development is a multidimensional process involving major changes "
            "in social structures and institutions.",
            0.0872,
            ("sq-3",),
        )
        candidates = [
            _cand(
                "m2-p2",
                "d2",
                "Module 2-Governance.pdf",
                2,
                "Governance is the exercise of authority.",
                0.1478,
                ("sq-2",),
            ),
            _cand(
                "m1-p10",
                "d1",
                "Module 1-Policy.pdf",
                10,
                "Policy is a purposive course of action.",
                0.1417,
                ("sq-1",),
            ),
            _cand(
                "m1-p1",
                "d1",
                "Module 1-Policy.pdf",
                1,
                "Contents\n1. Policy .... 1\n2. Scope .... 10",
                0.1316,
                ("sq-1",),
            ),
            _cand(
                "m1-p6",
                "d1",
                "Module 1-Policy.pdf",
                6,
                "Policy formulation involves agenda setting.",
                0.1315,
                ("sq-1",),
            ),
            _cand(
                "m2-p4",
                "d2",
                "Module 2-Governance.pdf",
                4,
                "Good governance requires participation.",
                0.1239,
                ("sq-1",),
            ),
            toc_m3,
            def_m3,
            _cand("tail", "d1", "Module 1-Policy.pdf", 18, "Appendix.", 0.02, ()),
        ]
        selected = select_mmr(candidates, top_k=6, enabled=True, relevance_source="fused")
        selected_ids = [c.chunk_id for c in selected]
        assert len(selected) == 6
        assert "m3-p5" in selected_ids

        ctx = build_citation_context(
            hits=selected,
            token_counter=OfflineFallbackTokenCounter(),
            max_chunks=6,
            max_tokens=4500,
        )
        assert any(h.document_id == "d3" and h.page_number == 5 for h in ctx.source_map.values())

    def test_fallback_when_only_contents_available(self) -> None:
        toc_m3 = _cand(
            "m3-p1",
            "d3",
            "Module 3-Development.pdf",
            1,
            "Contents\n1. Introduction .... 1\n2. Development .... 5",
            0.0943,
            ("sq-3",),
        )
        candidates = [
            _cand(
                "m2-p2",
                "d2",
                "Module 2-Governance.pdf",
                2,
                "Governance is authority.",
                0.1478,
                ("sq-2",),
            ),
            _cand(
                "m1-p10", "d1", "Module 1-Policy.pdf", 10, "Policy is action.", 0.1417, ("sq-1",)
            ),
            toc_m3,
        ]
        selected = select_mmr(candidates, top_k=6, enabled=True, relevance_source="fused")
        assert "m3-p1" in [c.chunk_id for c in selected]


class TestGradingPartialAndAbstention:
    async def test_contents_only_evidence_abstains_and_partial_definition_succeeds(self) -> None:
        now = datetime.now(UTC)
        conv = ConversationDocument(
            id="conv1",
            user_id="u1",
            collection_id="c1",
            title="test",
            provider="groq",
            model="openai/gpt-oss-120b",
            created_at=now,
            updated_at=now,
            selected_document_ids=[],
        )
        settings = Settings(APP_ENV="test", CORRECTIVE_RAG_ENABLED=True, LLM_CALL_POLICY="always")
        docs = MagicMock()
        docs.list_completed_in_collection_for_user = AsyncMock(
            return_value=[MagicMock(id="d1"), MagicMock(id="d2")]
        )
        store = MagicMock()
        store.search_dense = AsyncMock(
            return_value=[
                DenseSearchHit(
                    chunk_id="m2-p2",
                    document_id="d2",
                    user_id="u1",
                    collection_id="c1",
                    source_name="Module 2-Governance.pdf",
                    file_type="pdf",
                    page_number=2,
                    section=None,
                    chunk_index=0,
                    text=(
                        "Governance is the exercise of economic, political, "
                        "and administrative authority."
                    ),
                    token_count=15,
                    score=0.9,
                    dense_vector=[1.0, 0.0],
                )
            ]
        )
        store.search_sparse = AsyncMock(return_value=[])
        emb = MagicMock()
        emb.embed_query = AsyncMock(return_value=[1.0, 0.0])
        emb.embed_sparse_query = AsyncMock(return_value=MagicMock())
        counter = OfflineFallbackTokenCounter()
        emb.get_token_counter.return_value = counter

        from app.services.rag.hybrid_retriever import HybridRetriever

        pipeline = AdaptiveRetrievalPipeline(
            query_planner=QueryPlanner(settings),
            hybrid_retriever=HybridRetriever(
                document_repo=docs, embedding_provider=emb, vector_store=store, settings=settings
            ),
            embedding_provider=emb,
            reranker=None,
            settings=settings,
        )

        # Case 1: Partial (governance supported, others missing) -> cited partial answer
        provider_partial = MagicMock(provider_id="groq", model_id="openai/gpt-oss-120b")
        provider_partial.complete_chat = AsyncMock(
            side_effect=[
                (
                    json.dumps(
                        {
                            "intent": "factual",
                            "strategy": "single",
                            "standalone_query": "Define policy, governance, and development.",
                        }
                    ),
                    None,
                ),
                (
                    json.dumps(
                        {
                            "decision": "partial",
                            "supported_aspects": ["governance"],
                            "missing_aspects": ["policy", "development"],
                            "corrective_queries": [],
                        }
                    ),
                    None,
                ),
                (json.dumps({"decision": "valid"}), None),
            ]
        )

        async def _stream_partial(*_a: object, **_kw: object):  # type: ignore[no-untyped-def]
            from app.services.llm.base import LLMStreamChunk

            yield LLMStreamChunk(
                text_delta=(
                    "Governance is the exercise of authority [1]. "
                    "Policy and development definitions are not in the retrieved sources."
                )
            )

        provider_partial.stream_chat = _stream_partial
        flow_partial = Workflow(
            conv,
            provider_partial,
            pipeline,
            AsyncMock(),
            AsyncMock(),
            settings,
            counter,
            "r1",
            AsyncMock(return_value=False),
        )
        async for ev in flow_partial.execute("Define policy, governance, and development.", []):
            if isinstance(ev, PipelineStageEvent):
                pass
        assert flow_partial.result is not None
        assert flow_partial.result.retrieval_metadata.final_decision == "partial"
        assert "[1]" in flow_partial.answer

        # Case 2: Contents-only / all-unsupported -> abstains
        provider_insuff = MagicMock(provider_id="groq", model_id="openai/gpt-oss-120b")
        provider_insuff.complete_chat = AsyncMock(
            side_effect=[
                (
                    json.dumps(
                        {
                            "intent": "factual",
                            "strategy": "single",
                            "standalone_query": "Define policy, governance, and development.",
                        }
                    ),
                    None,
                ),
                (
                    json.dumps(
                        {
                            "decision": "insufficient",
                            "supported_aspects": [],
                            "missing_aspects": ["policy", "governance", "development"],
                            "corrective_queries": [],
                        }
                    ),
                    None,
                ),
            ]
        )
        flow_insuff = Workflow(
            conv,
            provider_insuff,
            pipeline,
            AsyncMock(),
            AsyncMock(),
            settings,
            counter,
            "r2",
            AsyncMock(return_value=False),
        )
        async for _ in flow_insuff.execute("Define policy, governance, and development.", []):
            pass
        assert flow_insuff.result is not None
        assert flow_insuff.result.retrieval_metadata.final_decision == "insufficient"
        assert flow_insuff.answer == ""
