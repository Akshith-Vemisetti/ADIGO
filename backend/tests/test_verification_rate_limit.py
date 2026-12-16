"""Regression tests for provider rate-limit/unavailability during post-revision verification."""

import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.config import Settings
from app.models.conversation import ConversationDocument
from app.services.ingestion.chunker import OfflineFallbackTokenCounter
from app.services.llm.errors import NormalizedLLMError
from app.services.rag.candidates import RetrievedCandidate
from app.services.rag.context_builder import build_citation_context
from app.services.rag.pipeline import PipelineOutcome
from app.services.rag.query_planner import QueryPlan
from app.services.rag.workflow import AdaptiveRAGState, Workflow


def _make_workflow(provider: MagicMock) -> tuple[Workflow, AdaptiveRAGState]:
    cfg = Settings(
        LLM_CALL_POLICY="adaptive",
        QUERY_PLANNER_POLICY="adaptive",
        EVIDENCE_GRADER_POLICY="adaptive",
        ANSWER_VERIFIER_POLICY="adaptive",
        MAX_ANSWER_REVISIONS=1,
    )
    conv = ConversationDocument(
        id="conv-1",
        user_id="user-1",
        collection_id="col-1",
        title="Test",
        provider="groq",
        model="openai/gpt-oss-120b",
        selected_document_ids=["doc-1"],
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    cand = RetrievedCandidate(
        chunk_id="c1",
        document_id="doc-1",
        user_id="user-1",
        collection_id="col-1",
        source_name="Module 3-Development.pdf",
        file_type="pdf",
        page_number=5,
        section=None,
        chunk_index=0,
        text="Development is the process of expanding people's choices and opportunities.",
        token_count=12,
        fused_score=0.9,
        retrieval_query_ids=("sq-1",),
        query_texts=("what is development",),
        retriever_types=frozenset({"dense", "sparse"}),
        matched_sub_question_ids=("sq-1",),
    )
    built = build_citation_context(
        [cand],
        max_chunks=6,
        max_tokens=3000,
        token_counter=OfflineFallbackTokenCounter(),
    )
    outcome = MagicMock(spec=PipelineOutcome)
    outcome.built_context = built
    outcome.retrieval_metadata = MagicMock(
        strategy="decompose",
        sub_question_count=1,
        selected_document_ids=["doc-1"],
    )
    wf = Workflow(
        conv,
        provider,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        cfg,
        OfflineFallbackTokenCounter(),
        "run-1",
        AsyncMock(return_value=False),
    )
    state: AdaptiveRAGState = {
        "question": "what is the difference between the policy governance and development",
        "answer": "Development expands people's choices [1].",
        "revisions": 1,
        "attempts": 0,
        "outcome": outcome,
        "plan": QueryPlan(
            intent="comparative",
            standalone_query="What is development?",
            strategy="decompose",
            sub_questions=("What is development?",),
            search_queries=("What is development?",),
            rewritten=True,
            used_fallback=False,
            planning_latency_ms=1.0,
        ),
    }
    return wf, state


class TestVerificationRateLimit:
    @pytest.mark.asyncio
    async def test_post_revision_rate_limit_surfaces_structured_error(self) -> None:
        provider = MagicMock()
        provider.provider_name = "Groq"
        provider.complete_chat = AsyncMock(
            side_effect=NormalizedLLMError(
                code="PROVIDER_RATE_LIMITED",
                message="Rate limit exceeded",
                status_code=429,
                retry_after_seconds=30,
                retryable=True,
            )
        )
        wf, state = _make_workflow(provider)
        with pytest.raises(NormalizedLLMError) as exc_info:
            await wf.verify(state)

        assert exc_info.value.code == "PROVIDER_RATE_LIMITED"
        assert (
            exc_info.value.message
            == "Groq's rate limit interrupted answer verification. Please try again later."
        )
        assert exc_info.value.retry_after_seconds == 30

    @pytest.mark.asyncio
    async def test_post_revision_unavailable_surfaces_structured_error(self) -> None:
        provider = MagicMock()
        provider.provider_name = "Groq"
        provider.complete_chat = AsyncMock(
            side_effect=NormalizedLLMError(
                code="PROVIDER_UNAVAILABLE",
                message="Service unavailable",
                status_code=503,
                retryable=True,
            )
        )
        wf, state = _make_workflow(provider)
        with pytest.raises(NormalizedLLMError) as exc_info:
            await wf.verify(state)

        assert exc_info.value.code == "PROVIDER_UNAVAILABLE"
        assert (
            exc_info.value.message
            == "Groq became unavailable during answer verification. Please try again later."
        )

    @pytest.mark.asyncio
    async def test_genuine_unsupported_verdict_still_abstains(self) -> None:
        provider = MagicMock()
        provider.provider_name = "Groq"
        provider.complete_chat = AsyncMock(
            return_value=(
                json.dumps({"decision": "unsupported", "reason": "Insufficient evidence."}),
                MagicMock(input_tokens=10, output_tokens=10),
            )
        )
        wf, state = _make_workflow(provider)
        result = await wf.verify(state)
        assert result["route"] == "abstain"
