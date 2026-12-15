"""Grounded RAG chat orchestration service with SSE streaming and citation validation."""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import structlog
from fastapi import Request, status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.conversation import ConversationDocument
from app.models.message import MessageDocument, TokenUsage
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import DuplicateClientMessageError, MessageRepository
from app.schemas.message import CitationResponse, StreamMessageRequest, TokenUsageResponse
from app.services.conversations import DEFAULT_CONVERSATION_TITLE
from app.services.embeddings.base import EmbeddingProvider
from app.services.llm.base import LLMProvider
from app.services.llm.errors import NormalizedLLMError, normalize_provider_exception
from app.services.llm.factory import LLMProviderFactory
from app.services.rag.citations import sanitize_visible_answer, validate_and_extract_citations
from app.services.rag.hybrid_retriever import HybridRetriever
from app.services.rag.pipeline import (
    AdaptiveRetrievalPipeline,
    PipelineOutcome,
    PipelineStageEvent,
)
from app.services.rag.prompts import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_conversational_messages,
    build_rag_messages,
    select_bounded_history,
)
from app.services.rag.query_planner import QueryPlanner
from app.services.rag.retriever import DenseRetriever
from app.services.rag.workflow import Workflow, verified_chunks
from app.services.reranking.base import RerankerProvider

logger = structlog.get_logger("app.services.chat")


def derive_deterministic_title(question: str, max_length: int = 60) -> str:
    """Generate a clean conversation title deterministically from the first question."""
    normalized = " ".join(question.strip().split())
    if not normalized:
        return DEFAULT_CONVERSATION_TITLE
    if len(normalized) <= max_length:
        return normalized
    clipped = normalized[: max_length - 3].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0].rstrip()
    return f"{clipped}..." if clipped else normalized[: max_length - 3] + "..."


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Encode an SSE frame safely using JSON payload serialization."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ChatService:
    """Executes collection-scoped dense retrieval, citation validation, and SSE streaming."""

    def __init__(
        self,
        *,
        conversation_repo: ConversationRepository,
        message_repo: MessageRepository,
        retriever: DenseRetriever,
        embedding_provider: EmbeddingProvider,
        llm_factory: LLMProviderFactory,
        settings: Settings,
        adaptive_pipeline: AdaptiveRetrievalPipeline | None = None,
        reranker: RerankerProvider | None = None,
    ) -> None:
        self._conversations = conversation_repo
        self._messages = message_repo
        self._retriever = retriever
        self._embeddings = embedding_provider
        self._llm_factory = llm_factory
        self._settings = settings
        if adaptive_pipeline is not None:
            self._pipeline = adaptive_pipeline
        else:
            hybrid = HybridRetriever(
                document_repo=retriever._documents,
                embedding_provider=embedding_provider,
                vector_store=retriever._vector_store,
                settings=settings,
            )
            self._pipeline = AdaptiveRetrievalPipeline(
                query_planner=QueryPlanner(settings),
                hybrid_retriever=hybrid,
                embedding_provider=embedding_provider,
                reranker=reranker,
                settings=settings,
            )

    async def prepare_stream(
        self,
        *,
        conversation_id: str,
        user_id: str,
    ) -> tuple[ConversationDocument, LLMProvider]:
        """Validate ownership and configured LLM adapter before opening an SSE stream."""
        conversation = await self._conversations.get_by_id_for_user(
            conversation_id=conversation_id,
            user_id=user_id,
        )
        if conversation is None:
            raise AppError(
                code="CONVERSATION_NOT_FOUND",
                message="Conversation not found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )

        llm_provider = self._llm_factory.get_provider(
            provider=conversation.provider,
            model=conversation.model,
        )
        return conversation, llm_provider

    async def stream_response(
        self,
        *,
        request: Request,
        conversation: ConversationDocument,
        llm_provider: LLMProvider,
        payload: StreamMessageRequest,
        user_id: str,
        request_id: str,
    ) -> AsyncIterator[str]:
        """Stream SSE events for retrieval, generation, citations, completion, or errors."""
        start_time = time.perf_counter()
        logger.info(
            "chat_request_received",
            request_id=request_id,
            user_id=user_id,
            collection_id=conversation.collection_id,
            conversation_id=conversation.id,
            provider=llm_provider.provider_id,
            model=llm_provider.model_id,
        )

        # Idempotency check if client_message_id was already recorded
        if payload.client_message_id is not None:
            existing_user = await self._messages.get_by_client_message_id(
                conversation_id=conversation.id,
                user_id=user_id,
                client_message_id=payload.client_message_id,
            )
            if existing_user is not None:
                async for frame in self._replay_idempotent_turn(
                    existing_user=existing_user,
                    conversation=conversation,
                    request_id=request_id,
                ):
                    yield frame
                return

        try:
            user_msg = await self._messages.create_user_message(
                conversation_id=conversation.id,
                user_id=user_id,
                content=payload.content,
                client_message_id=payload.client_message_id,
            )
        except DuplicateClientMessageError:
            assert payload.client_message_id is not None
            existing_user = await self._messages.get_by_client_message_id(
                conversation_id=conversation.id,
                user_id=user_id,
                client_message_id=payload.client_message_id,
            )
            if existing_user is not None:
                async for frame in self._replay_idempotent_turn(
                    existing_user=existing_user,
                    conversation=conversation,
                    request_id=request_id,
                ):
                    yield frame
            return

        new_title: str | None = None
        if conversation.message_count == 0 and conversation.title == DEFAULT_CONVERSATION_TITLE:
            new_title = derive_deterministic_title(payload.content)

        await self._conversations.record_message_activity(
            conversation_id=conversation.id,
            user_id=user_id,
            message_delta=1,
            new_title=new_title,
        )

        # Load bounded recent history BEFORE inserting assistant placeholder
        token_counter = self._embeddings.get_token_counter()
        recent_completed = await self._messages.list_recent_completed_window(
            conversation_id=conversation.id,
            user_id=user_id,
            limit=max(
                self._settings.CHAT_HISTORY_MAX_MESSAGES, self._settings.MEMORY_RECENT_MESSAGES
            )
            + 1,
        )
        prior_turns = [msg for msg in recent_completed if msg.id != user_msg.id]
        bounded_history = select_bounded_history(
            prior_turns,
            max_messages=self._settings.CHAT_HISTORY_MAX_MESSAGES,
            max_tokens=self._settings.CHAT_HISTORY_MAX_TOKENS,
            token_counter=token_counter,
        )

        # Stage 1: Phase 5 Adaptive Retrieval Pipeline
        pipeline_outcome: PipelineOutcome | None = None
        workflow = (
            Workflow(
                conversation,
                llm_provider,
                self._pipeline,
                self._messages,
                self._conversations,
                self._settings,
                token_counter,
                request_id,
                request.is_disconnected,
            )
            if self._settings.CORRECTIVE_RAG_ENABLED
            else None
        )
        try:
            events = (
                workflow.execute(payload.content, prior_turns)
                if workflow
                else self._pipeline.execute(
                    user_id=user_id,
                    collection_id=conversation.collection_id,
                    conversation_id=conversation.id,
                    selected_document_ids=conversation.selected_document_ids,
                    original_question=payload.content,
                    recent_history=bounded_history,
                    llm_provider=llm_provider,
                    request_id=request_id,
                )
            )
            async for item in events:
                if isinstance(item, PipelineStageEvent):
                    yield format_sse_event(
                        "status",
                        {
                            "stage": item.stage,
                            "provider": llm_provider.provider_id,
                            "model": llm_provider.model_id,
                        },
                    )
                else:
                    pipeline_outcome = item
        except asyncio.CancelledError:
            if workflow:
                cancelled = await self._messages.create_assistant_message(
                    conversation_id=conversation.id,
                    user_id=user_id,
                    provider=llm_provider.provider_id,
                    model=llm_provider.model_id,
                    initial_status="cancelled",
                )
                await self._messages.finalize_assistant_message(
                    message_id=cancelled.id,
                    user_id=user_id,
                    status="cancelled",
                    content="",
                    citations=[],
                    error_code="GENERATION_CANCELLED",
                )
                await self._conversations.record_message_activity(
                    conversation_id=conversation.id, user_id=user_id, message_delta=1
                )
            raise
        except NormalizedLLMError as exc:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            failed_msg = await self._messages.create_assistant_message(
                conversation_id=conversation.id,
                user_id=user_id,
                provider=llm_provider.provider_id,
                model=llm_provider.model_id,
                initial_status="failed",
            )
            await self._messages.finalize_assistant_message(
                message_id=failed_msg.id,
                user_id=user_id,
                status="failed",
                content="",
                citations=[],
                latency_ms=latency_ms,
                error_code=exc.code,
            )
            await self._conversations.record_message_activity(
                conversation_id=conversation.id,
                user_id=user_id,
                message_delta=1,
            )
            yield format_sse_event(
                "error",
                {
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": request_id,
                    "retry_after_seconds": exc.retry_after_seconds,
                },
            )
            return

        assert pipeline_outcome is not None
        retrieval_meta = pipeline_outcome.retrieval_metadata

        # Insufficient evidence -> skip LLM generation call
        if pipeline_outcome.insufficient_evidence:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            assistant_msg = await self._messages.create_assistant_message(
                conversation_id=conversation.id,
                user_id=user_id,
                provider=llm_provider.provider_id,
                model=llm_provider.model_id,
                initial_status="streaming",
                retrieval_metadata=retrieval_meta,
            )
            final_msg = await self._messages.finalize_assistant_message(
                message_id=assistant_msg.id,
                user_id=user_id,
                status="completed",
                content=INSUFFICIENT_EVIDENCE_MESSAGE,
                citations=[],
                retrieval_metadata=retrieval_meta,
                latency_ms=latency_ms,
            )
            await self._conversations.record_message_activity(
                conversation_id=conversation.id,
                user_id=user_id,
                message_delta=1,
            )
            msg_out = final_msg or assistant_msg
            if workflow:
                yield format_sse_event("status", {"stage": "complete"})
            yield format_sse_event("token", {"content": INSUFFICIENT_EVIDENCE_MESSAGE})
            yield format_sse_event("citations", {"citations": []})
            yield format_sse_event(
                "done",
                {
                    "message_id": msg_out.id,
                    "user_message_id": user_msg.id,
                    "content": INSUFFICIENT_EVIDENCE_MESSAGE,
                    "provider": llm_provider.provider_id,
                    "model": llm_provider.model_id,
                    "citations": [],
                    "token_usage": None,
                    "latency_ms": latency_ms,
                    "insufficient_evidence": True,
                    "degraded": bool(retrieval_meta.degraded_flags),
                },
            )
            return

        built_context = pipeline_outcome.built_context
        if pipeline_outcome.no_retrieval or built_context is None:
            sources_payload: list[dict[str, Any]] = []
            source_map_for_citations = {}
            prompt_messages = build_conversational_messages(
                question=payload.content,
                history_messages=bounded_history,
            )
        else:
            source_map_for_citations = built_context.source_map
            sources_payload = [
                {
                    "citation_id": cid,
                    "document_id": hit.document_id,
                    "document_name": hit.source_name,
                    "page_number": hit.page_number if hit.file_type == "pdf" else None,
                    "section": hit.section,
                    "file_type": hit.file_type,
                }
                for cid, hit in built_context.source_map.items()
            ]
            yield format_sse_event("sources", {"sources": sources_payload})
            prompt_messages = build_rag_messages(
                question=payload.content,
                context_text=built_context.context_text,
                history_messages=bounded_history,
            )

        assistant_msg = await self._messages.create_assistant_message(
            conversation_id=conversation.id,
            user_id=user_id,
            provider=llm_provider.provider_id,
            model=llm_provider.model_id,
            initial_status="streaming",
            retrieval_metadata=retrieval_meta,
        )

        if not workflow:
            yield format_sse_event(
                "status",
                {
                    "stage": "generating_answer",
                    "provider": llm_provider.provider_id,
                    "model": llm_provider.model_id,
                    "degraded": bool(retrieval_meta.degraded_flags),
                },
            )
        logger.info(
            "generation_started",
            request_id=request_id,
            user_id=user_id,
            collection_id=conversation.collection_id,
            conversation_id=conversation.id,
            message_id=assistant_msg.id,
            provider=llm_provider.provider_id,
            model=llm_provider.model_id,
        )

        cancel_event = asyncio.Event()
        raw_parts: list[str] = []
        latest_usage: TokenUsage | None = None

        try:
            chunks = (
                verified_chunks(workflow.answer, workflow.usage)
                if workflow
                else llm_provider.stream_chat(prompt_messages, cancel_event=cancel_event)
            )
            async for chunk in chunks:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                if chunk.text_delta:
                    raw_parts.append(chunk.text_delta)
                    yield format_sse_event("token", {"content": chunk.text_delta})
                if chunk.token_usage is not None:
                    latest_usage = chunk.token_usage

            if cancel_event.is_set() or await request.is_disconnected():
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                partial = sanitize_visible_answer("".join(raw_parts))
                await self._messages.finalize_assistant_message(
                    message_id=assistant_msg.id,
                    user_id=user_id,
                    status="cancelled",
                    content=partial,
                    citations=[],
                    token_usage=latest_usage,
                    latency_ms=latency_ms,
                    error_code="GENERATION_CANCELLED",
                )
                await self._conversations.record_message_activity(
                    conversation_id=conversation.id,
                    user_id=user_id,
                    message_delta=1,
                )
                logger.info(
                    "generation_cancelled",
                    request_id=request_id,
                    user_id=user_id,
                    conversation_id=conversation.id,
                    message_id=assistant_msg.id,
                    provider=llm_provider.provider_id,
                    model=llm_provider.model_id,
                    latency_ms=latency_ms,
                )
                return

        except asyncio.CancelledError:
            cancel_event.set()
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            partial = sanitize_visible_answer("".join(raw_parts))
            await self._messages.finalize_assistant_message(
                message_id=assistant_msg.id,
                user_id=user_id,
                status="cancelled",
                content=partial,
                citations=[],
                token_usage=latest_usage,
                latency_ms=latency_ms,
                error_code="GENERATION_CANCELLED",
            )
            await self._conversations.record_message_activity(
                conversation_id=conversation.id,
                user_id=user_id,
                message_delta=1,
            )
            logger.info(
                "generation_cancelled",
                request_id=request_id,
                user_id=user_id,
                conversation_id=conversation.id,
                message_id=assistant_msg.id,
                provider=llm_provider.provider_id,
                model=llm_provider.model_id,
                latency_ms=latency_ms,
            )
            return

        except NormalizedLLMError as exc:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            await self._messages.finalize_assistant_message(
                message_id=assistant_msg.id,
                user_id=user_id,
                status="failed",
                content="",
                citations=[],
                token_usage=latest_usage,
                latency_ms=latency_ms,
                error_code=exc.code,
            )
            await self._conversations.record_message_activity(
                conversation_id=conversation.id,
                user_id=user_id,
                message_delta=1,
            )
            if exc.code == "PROVIDER_RATE_LIMITED":
                logger.warning(
                    "provider_rate_limited",
                    request_id=request_id,
                    user_id=user_id,
                    conversation_id=conversation.id,
                    provider=llm_provider.provider_id,
                    model=llm_provider.model_id,
                    retry_after_seconds=exc.retry_after_seconds,
                )
            logger.error(
                "generation_failed",
                request_id=request_id,
                user_id=user_id,
                conversation_id=conversation.id,
                message_id=assistant_msg.id,
                provider=llm_provider.provider_id,
                model=llm_provider.model_id,
                error_code=exc.code,
                latency_ms=latency_ms,
            )
            yield format_sse_event(
                "error",
                {
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": request_id,
                    "retry_after_seconds": exc.retry_after_seconds,
                },
            )
            return

        except Exception as exc:
            normalized = normalize_provider_exception(exc, provider_name=llm_provider.provider_name)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            await self._messages.finalize_assistant_message(
                message_id=assistant_msg.id,
                user_id=user_id,
                status="failed",
                content="",
                citations=[],
                latency_ms=latency_ms,
                error_code=normalized.code,
            )
            await self._conversations.record_message_activity(
                conversation_id=conversation.id,
                user_id=user_id,
                message_delta=1,
            )
            logger.error(
                "generation_failed",
                request_id=request_id,
                user_id=user_id,
                conversation_id=conversation.id,
                message_id=assistant_msg.id,
                provider=llm_provider.provider_id,
                model=llm_provider.model_id,
                error_code=normalized.code,
                latency_ms=latency_ms,
            )
            yield format_sse_event(
                "error",
                {
                    "code": normalized.code,
                    "message": normalized.message,
                    "request_id": request_id,
                },
            )
            return

        # Stage 3: Validate citations server-side and persist canonical answer
        raw_answer = "".join(raw_parts)
        canonical_answer, citations = validate_and_extract_citations(
            raw_answer,
            source_map_for_citations,
        )
        if not canonical_answer:
            canonical_answer = INSUFFICIENT_EVIDENCE_MESSAGE
            citations = []

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        logger.info(
            "citation_validation_completed",
            request_id=request_id,
            user_id=user_id,
            conversation_id=conversation.id,
            message_id=assistant_msg.id,
            retrieved_chunk_count=retrieval_meta.selected_count,
            cited_chunk_count=len(citations),
        )

        final_msg = await self._messages.finalize_assistant_message(
            message_id=assistant_msg.id,
            user_id=user_id,
            status="completed",
            content=canonical_answer,
            citations=citations,
            retrieval_metadata=retrieval_meta,
            token_usage=latest_usage,
            latency_ms=latency_ms,
        )
        await self._conversations.record_message_activity(
            conversation_id=conversation.id,
            user_id=user_id,
            message_delta=1,
        )

        logger.info(
            "generation_completed",
            request_id=request_id,
            user_id=user_id,
            collection_id=conversation.collection_id,
            conversation_id=conversation.id,
            message_id=assistant_msg.id,
            provider=llm_provider.provider_id,
            model=llm_provider.model_id,
            cited_chunk_count=len(citations),
            latency_ms=latency_ms,
            input_tokens=latest_usage.input_tokens if latest_usage else None,
            output_tokens=latest_usage.output_tokens if latest_usage else None,
            total_tokens=latest_usage.total_tokens if latest_usage else None,
        )

        serialized_citations = [
            CitationResponse.model_validate(item).model_dump(mode="json") for item in citations
        ]
        serialized_usage = (
            TokenUsageResponse.model_validate(latest_usage).model_dump(mode="json")
            if latest_usage is not None
            else None
        )
        msg_out = final_msg or assistant_msg

        if workflow:
            yield format_sse_event("status", {"stage": "complete"})
        yield format_sse_event("citations", {"citations": serialized_citations})
        yield format_sse_event(
            "done",
            {
                "message_id": msg_out.id,
                "user_message_id": user_msg.id,
                "content": canonical_answer,
                "provider": llm_provider.provider_id,
                "model": llm_provider.model_id,
                "citations": serialized_citations,
                "token_usage": serialized_usage,
                "latency_ms": latency_ms,
                "insufficient_evidence": False,
                "degraded": bool(retrieval_meta.degraded_flags),
            },
        )

    async def _replay_idempotent_turn(
        self,
        *,
        existing_user: MessageDocument,
        conversation: ConversationDocument,
        request_id: str,
    ) -> AsyncIterator[str]:
        """Replay a completed idempotent turn or report active conflict without duplication."""
        assistant = await self._messages.find_following_assistant_message(
            conversation_id=conversation.id,
            user_id=conversation.user_id,
            after_created_at=existing_user.created_at,
        )
        if assistant is None or assistant.status in ("pending", "streaming"):
            yield format_sse_event(
                "error",
                {
                    "code": "MESSAGE_ALREADY_IN_PROGRESS",
                    "message": "This message is already being processed.",
                    "request_id": request_id,
                },
            )
            return

        if assistant.status == "failed":
            yield format_sse_event(
                "error",
                {
                    "code": assistant.error_code or "GENERATION_FAILED",
                    "message": "Previous attempt failed. Please send a new message to retry.",
                    "request_id": request_id,
                },
            )
            return

        serialized_citations = [
            CitationResponse.model_validate(item).model_dump(mode="json")
            for item in assistant.citations
        ]
        serialized_usage = (
            TokenUsageResponse.model_validate(assistant.token_usage).model_dump(mode="json")
            if assistant.token_usage is not None
            else None
        )
        yield format_sse_event("citations", {"citations": serialized_citations})
        yield format_sse_event(
            "done",
            {
                "message_id": assistant.id,
                "user_message_id": existing_user.id,
                "content": assistant.content,
                "provider": assistant.provider,
                "model": assistant.model,
                "citations": serialized_citations,
                "token_usage": serialized_usage,
                "latency_ms": assistant.latency_ms,
                "insufficient_evidence": bool(
                    assistant.retrieval_metadata
                    and assistant.retrieval_metadata.insufficient_evidence
                ),
            },
        )
