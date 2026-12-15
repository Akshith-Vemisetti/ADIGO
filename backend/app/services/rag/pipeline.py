"""Adaptive retrieval orchestration pipeline for Phase 5."""

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace

import structlog

from app.core.config import Settings
from app.core.metrics import record_retrieval_metrics
from app.models.message import MessageDocument, RetrievalMetadata
from app.services.embeddings.base import EmbeddingProvider
from app.services.llm.base import LLMProvider
from app.services.rag.candidates import RetrievedCandidate
from app.services.rag.context_builder import BuiltContext, build_citation_context
from app.services.rag.fusion import RankedRetrievalList, reciprocal_rank_fusion
from app.services.rag.hybrid_retriever import HybridRetriever
from app.services.rag.mmr import RelevanceSource, select_mmr
from app.services.rag.query_planner import QueryPlan, QueryPlanner, extract_entity_tokens
from app.services.reranking.base import RerankerProvider

logger = structlog.get_logger("app.services.rag.pipeline")


def _filter_single_entity_scope(
    candidates: list[RetrievedCandidate],
    plan: QueryPlan,
) -> list[RetrievedCandidate]:
    """On single-entity factual questions, avoid pulling unrelated entity documents."""
    if (
        not candidates
        or len(plan.entities) != 1
        or plan.intent not in {"factual", "follow_up", "summarization", "multi_part"}
    ):
        return candidates

    tokens = extract_entity_tokens(plan.entities[0])
    if not tokens:
        return candidates

    matched_docs = {
        cand.document_id
        for cand in candidates
        if any(
            tok in f"{cand.source_name} {cand.section or ''} {cand.text}".lower() for tok in tokens
        )
    }
    all_docs = {cand.document_id for cand in candidates}
    if 0 < len(matched_docs) < len(all_docs):
        return [cand for cand in candidates if cand.document_id in matched_docs]
    return candidates


@dataclass(frozen=True, slots=True)
class PipelineStageEvent:
    """Real-time SSE retrieval stage emitted during adaptive retrieval."""

    stage: str


@dataclass(frozen=True, slots=True)
class PipelineOutcome:
    """Completed adaptive retrieval output paired with safe diagnostics."""

    plan: QueryPlan
    built_context: BuiltContext | None
    candidates: list[RetrievedCandidate]
    retrieval_metadata: RetrievalMetadata
    no_retrieval: bool
    insufficient_evidence: bool
    degraded_reranker: bool


class AdaptiveRetrievalPipeline:
    """Coordinates planning, hybrid search, RRF, MMR, local reranking, and context assembly."""

    def __init__(
        self,
        *,
        query_planner: QueryPlanner,
        hybrid_retriever: HybridRetriever,
        embedding_provider: EmbeddingProvider,
        reranker: RerankerProvider | None,
        settings: Settings,
    ) -> None:
        self.planner = query_planner
        self._retriever = hybrid_retriever
        self._embeddings = embedding_provider
        self._reranker = reranker
        self._settings = settings

    async def completed_ids(
        self, user_id: str, collection_id: str, selected: list[str]
    ) -> set[str]:
        return set(
            await self._retriever.validate_scope(
                user_id=user_id, collection_id=collection_id, selected_document_ids=selected
            )
        )

    async def execute(
        self,
        *,
        user_id: str,
        collection_id: str,
        conversation_id: str,
        selected_document_ids: list[str],
        original_question: str,
        recent_history: list[MessageDocument],
        llm_provider: LLMProvider,
        request_id: str,
        planned: QueryPlan | None = None,
        rankings: list[RankedRetrievalList] | None = None,
        corrections: tuple[str, ...] = (),
    ) -> AsyncIterator[PipelineStageEvent | PipelineOutcome]:
        """Run adaptive retrieval, yielding stage notifications followed by a final outcome."""
        total_t0 = time.perf_counter()
        degraded_flags: list[str] = []

        # 1. Query Planning & Intent Analysis
        if planned is None:
            yield PipelineStageEvent(stage="understanding_question")
        plan = planned or await self.planner.plan(
            original_question=original_question,
            recent_history=recent_history,
            llm_provider=llm_provider,
            request_id=request_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )
        if plan.used_fallback:
            degraded_flags.append("query_planning_fallback")

        if plan.rewritten and not corrections:
            yield PipelineStageEvent(stage="rewriting_query")

        # 2. Conversational / No-retrieval short-circuit
        if plan.strategy == "no_retrieval":
            total_ms = round((time.perf_counter() - total_t0) * 1000, 2)
            yield PipelineOutcome(
                plan=plan,
                built_context=None,
                candidates=[],
                retrieval_metadata=RetrievalMetadata(
                    retrieved_count=0,
                    selected_count=0,
                    insufficient_evidence=False,
                    selected_document_ids=list(selected_document_ids),
                    intent=plan.intent,
                    strategy=plan.strategy,
                    standalone_query=plan.standalone_query,
                    generated_query_count=0,
                    sub_question_count=0,
                    planning_latency_ms=plan.planning_latency_ms,
                    total_retrieval_latency_ms=total_ms,
                    degraded_flags=degraded_flags,
                ),
                no_retrieval=True,
                insufficient_evidence=False,
                degraded_reranker=False,
            )
            return

        # 3. Hybrid Dense + Sparse Retrieval
        yield PipelineStageEvent(stage="searching_documents")
        search_out = await self._retriever.retrieve_for_plan(
            user_id=user_id,
            collection_id=collection_id,
            selected_document_ids=selected_document_ids,
            plan=replace(plan, strategy="multi_query", search_queries=corrections, sub_questions=())
            if corrections
            else plan,
        )
        record_retrieval_metrics(
            duration_seconds=max(0.0, time.perf_counter() - total_t0),
            cache_status="hit" if getattr(search_out, "cache_hit", False) else "miss",
            dense_count=search_out.dense_candidate_count,
            sparse_count=search_out.sparse_candidate_count,
        )
        if rankings is not None:
            allowed = set(search_out.searched_document_ids)
            if corrections:
                rankings[:] = [
                    replace(row, hits=[h for h in row.hits if h.document_id in allowed])
                    for row in rankings
                ]
                rankings.extend(
                    replace(row, query_id="repair-" + row.query_id)
                    for row in search_out.ranked_lists
                )
            else:
                rankings[:] = search_out.ranked_lists
            search_out = replace(search_out, ranked_lists=rankings)
        logger.info(
            "dense_retrieval_completed",
            request_id=request_id,
            user_id=user_id,
            collection_id=collection_id,
            conversation_id=conversation_id,
            candidate_count=search_out.dense_candidate_count,
            latency_ms=search_out.dense_latency_ms,
        )
        logger.info(
            "sparse_retrieval_completed",
            request_id=request_id,
            user_id=user_id,
            collection_id=collection_id,
            conversation_id=conversation_id,
            candidate_count=search_out.sparse_candidate_count,
            latency_ms=search_out.sparse_latency_ms,
        )

        # 4. Reciprocal Rank Fusion & Deduplication
        yield PipelineStageEvent(stage="fusing_results")
        fusion_t0 = time.perf_counter()
        fused_candidates = reciprocal_rank_fusion(
            search_out.ranked_lists,
            rrf_k=self._settings.RRF_K,
            top_k=self._settings.FUSION_TOP_K,
        )
        fusion_ms = round((time.perf_counter() - fusion_t0) * 1000, 2)
        logger.info(
            "rrf_fusion_completed",
            request_id=request_id,
            user_id=user_id,
            conversation_id=conversation_id,
            fused_count=len(fused_candidates),
            latency_ms=fusion_ms,
        )

        if not fused_candidates:
            total_ms = round((time.perf_counter() - total_t0) * 1000, 2)
            yield PipelineOutcome(
                plan=plan,
                built_context=None,
                candidates=[],
                retrieval_metadata=RetrievalMetadata(
                    retrieved_count=0,
                    selected_count=0,
                    insufficient_evidence=True,
                    selected_document_ids=search_out.searched_document_ids,
                    intent=plan.intent,
                    strategy=plan.strategy,
                    standalone_query=plan.standalone_query,
                    generated_query_count=len(plan.search_queries),
                    sub_question_count=len(plan.sub_questions),
                    dense_candidate_count=search_out.dense_candidate_count,
                    sparse_candidate_count=search_out.sparse_candidate_count,
                    fused_candidate_count=0,
                    planning_latency_ms=plan.planning_latency_ms,
                    dense_retrieval_latency_ms=search_out.dense_latency_ms,
                    sparse_retrieval_latency_ms=search_out.sparse_latency_ms,
                    fusion_latency_ms=fusion_ms,
                    total_retrieval_latency_ms=total_ms,
                    degraded_flags=degraded_flags,
                ),
                no_retrieval=False,
                insufficient_evidence=True,
                degraded_reranker=False,
            )
            return

        # 5. Optional Local FastEmbed Cross-Encoder Reranking (scores shortlist before final MMR)
        scoped_candidates = _filter_single_entity_scope(fused_candidates, plan)
        reranker_active = self._settings.RERANKER_ENABLED and self._reranker is not None
        rerank_shortlist = (
            scoped_candidates[: self._settings.RERANKER_CANDIDATES]
            if reranker_active
            else scoped_candidates
        )
        scored_shortlist = rerank_shortlist
        rerank_ms = 0.0
        reranked_count = 0
        degraded_reranker = False

        if reranker_active:
            assert self._reranker is not None
            yield PipelineStageEvent(stage="reranking_evidence")
            logger.info(
                "reranking_started",
                request_id=request_id,
                user_id=user_id,
                conversation_id=conversation_id,
                candidate_count=len(rerank_shortlist),
                model=self._reranker.model_name,
            )
            rerank_t0 = time.perf_counter()
            try:
                scored_shortlist = await self._reranker.rerank(
                    query=plan.standalone_query,
                    candidates=rerank_shortlist,
                    top_n=len(rerank_shortlist),
                    batch_size=self._settings.RERANKER_BATCH_SIZE,
                )
                reranked_count = len(scored_shortlist)
                rerank_ms = round((time.perf_counter() - rerank_t0) * 1000, 2)
                logger.info(
                    "reranking_completed",
                    request_id=request_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    reranked_count=reranked_count,
                    latency_ms=rerank_ms,
                )
            except Exception as exc:
                rerank_ms = round((time.perf_counter() - rerank_t0) * 1000, 2)
                logger.warning(
                    "reranking_degraded",
                    request_id=request_id,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    exc_type=type(exc).__name__,
                    fallback_permitted=self._settings.RERANKER_ALLOW_DEGRADED_FALLBACK,
                    latency_ms=rerank_ms,
                )
                if not self._settings.RERANKER_ALLOW_DEGRADED_FALLBACK:
                    raise
                degraded_reranker = True
                degraded_flags.append("reranker_degraded")
                scored_shortlist = rerank_shortlist
                reranked_count = 0

        # 6. Final Diversity-Aware MMR Selection
        mmr_t0 = time.perf_counter()
        relevance_source: RelevanceSource = (
            "auto" if (reranker_active and not degraded_reranker) else "fused"
        )
        balance_documents = (
            plan.intent == "comparative"
            or (plan.intent == "multi_part" and not plan.entities)
            or len(plan.entities) >= 2
        )
        if self._settings.FINAL_MMR_ENABLED:
            yield PipelineStageEvent(stage="diversifying_results")
            final_candidates = select_mmr(
                scored_shortlist,
                lambda_param=self._settings.FINAL_MMR_LAMBDA,
                top_k=self._settings.FINAL_CONTEXT_CHUNKS,
                enabled=True,
                relevance_source=relevance_source,
                balance_documents=balance_documents,
            )
        else:
            final_candidates = select_mmr(
                scored_shortlist,
                lambda_param=self._settings.FINAL_MMR_LAMBDA,
                top_k=self._settings.FINAL_CONTEXT_CHUNKS,
                enabled=False,
                relevance_source=relevance_source,
                balance_documents=balance_documents,
            )
        if corrections and rankings and final_candidates:
            # Retain the strongest original hit even if several repair lists agree.
            original = reciprocal_rank_fusion(
                [row for row in rankings if not row.query_id.startswith("repair-")],
                rrf_k=self._settings.RRF_K,
                top_k=1,
            )
            if original:
                anchor = next(
                    (c for c in scored_shortlist if c.chunk_id == original[0].chunk_id), None
                )
                if anchor and anchor not in final_candidates:
                    final_candidates[-1] = anchor
                    anchor.mmr_position = len(final_candidates)
        for rank_idx, cand in enumerate(final_candidates, start=1):
            cand.final_rank = rank_idx
        mmr_ms = round((time.perf_counter() - mmr_t0) * 1000, 2)
        logger.info(
            "mmr_completed",
            request_id=request_id,
            user_id=user_id,
            conversation_id=conversation_id,
            enabled=self._settings.FINAL_MMR_ENABLED,
            relevance_source=relevance_source,
            mmr_count=len(final_candidates),
            latency_ms=mmr_ms,
        )

        # 7. Final Token-Budgeted Context Construction
        token_counter = self._embeddings.get_token_counter()
        built_context = build_citation_context(
            final_candidates,
            max_chunks=self._settings.FINAL_CONTEXT_CHUNKS,
            max_tokens=self._settings.MAX_CONTEXT_TOKENS,
            token_counter=token_counter,
            min_reranker_score=self._settings.MIN_FINAL_RERANK_SCORE,
        )
        total_ms = round((time.perf_counter() - total_t0) * 1000, 2)

        logger.info(
            "advanced_context_built",
            request_id=request_id,
            user_id=user_id,
            collection_id=collection_id,
            conversation_id=conversation_id,
            final_context_count=built_context.selected_count,
            context_tokens=built_context.total_tokens,
            total_retrieval_latency_ms=total_ms,
            degraded_flags=degraded_flags,
        )

        insufficient = built_context.selected_count == 0
        yield PipelineOutcome(
            plan=plan,
            built_context=built_context if not insufficient else None,
            candidates=final_candidates,
            retrieval_metadata=RetrievalMetadata(
                retrieved_count=search_out.dense_candidate_count
                + search_out.sparse_candidate_count,
                selected_count=built_context.selected_count,
                insufficient_evidence=insufficient,
                selected_document_ids=search_out.searched_document_ids,
                intent=plan.intent,
                strategy=plan.strategy,
                standalone_query=plan.standalone_query,
                generated_query_count=len(plan.search_queries),
                sub_question_count=len(plan.sub_questions),
                dense_candidate_count=search_out.dense_candidate_count,
                sparse_candidate_count=search_out.sparse_candidate_count,
                fused_candidate_count=len(fused_candidates),
                mmr_candidate_count=len(final_candidates),
                reranked_candidate_count=reranked_count,
                final_context_count=built_context.selected_count,
                planning_latency_ms=plan.planning_latency_ms,
                dense_retrieval_latency_ms=search_out.dense_latency_ms,
                sparse_retrieval_latency_ms=search_out.sparse_latency_ms,
                fusion_latency_ms=fusion_ms,
                mmr_latency_ms=mmr_ms,
                reranking_latency_ms=rerank_ms,
                total_retrieval_latency_ms=total_ms,
                degraded_flags=degraded_flags,
            ),
            no_retrieval=False,
            insufficient_evidence=insufficient,
            degraded_reranker=degraded_reranker,
        )
