"""Unit tests for Phase 4 LLM registry, provider adapters, retriever, context, and citations."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from qdrant_client.http import models

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.logging import redact_sensitive_text
from app.models.document import ChunkingConfigSnapshot
from app.models.message import MessageDocument
from app.repositories.documents import DocumentRepository
from app.services.ingestion.chunker import OfflineFallbackTokenCounter
from app.services.llm.base import LLMStreamChunk
from app.services.llm.errors import normalize_provider_exception
from app.services.llm.factory import LLMProviderFactory
from app.services.llm.gemini_provider import GeminiProvider
from app.services.llm.groq_provider import GroqProvider
from app.services.llm.registry import list_model_info, validate_model_selection
from app.services.rag.citations import validate_and_extract_citations
from app.services.rag.context_builder import build_citation_context
from app.services.rag.prompts import build_rag_messages, select_bounded_history
from app.services.rag.retriever import DenseRetriever
from app.services.vector_store.qdrant_store import DenseSearchHit, QdrantVectorStore
from tests.fakes import InMemoryDatabase


class TestLLMRegistryAndConfig:
    """Verify strict model allowlist, error codes, and secret redaction."""

    def test_registry_lists_only_two_approved_models_and_configured_flags(self) -> None:
        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            GROQ_API_KEY="unit-test-only-groq-placeholder",
            GEMINI_API_KEY=None,
        )
        models_info = list_model_info(settings)
        assert len(models_info) == 2
        assert [(m.provider, m.model, m.configured, m.is_default) for m in models_info] == [
            ("groq", "openai/gpt-oss-120b", True, True),
            ("gemini", "gemini-3.5-flash-lite", False, False),
        ]
        # Never expose key material
        serialized = str([m.model_dump() for m in models_info])
        assert "unit-test-only-groq-placeholder" not in serialized

    def test_registry_rejects_invalid_provider_model_and_mismatched_pairs(self) -> None:
        settings = Settings(_env_file=None, APP_ENV="test")
        with pytest.raises(AppError) as invalid_provider:
            validate_model_selection(settings=settings, provider="openai", model="gpt-4o")
        assert invalid_provider.value.code == "INVALID_MODEL_SELECTION"

        with pytest.raises(AppError) as invalid_model:
            validate_model_selection(settings=settings, provider="groq", model="llama-3.1-8b")
        assert invalid_model.value.code == "INVALID_MODEL_SELECTION"

        with pytest.raises(AppError) as mismatched:
            validate_model_selection(
                settings=settings,
                provider="groq",
                model="gemini-3.5-flash-lite",
            )
        assert mismatched.value.code == "INVALID_MODEL_SELECTION"

    async def test_production_startup_requires_at_least_one_llm_provider_key(self) -> None:
        from app.main import create_app

        bad_settings = Settings(
            _env_file=None,
            APP_ENV="production",
            MONGODB_URL="mongodb://mongo:27017",
            MONGODB_DATABASE="adigo",
            QDRANT_URL="http://qdrant:6333",
            REDIS_URL="redis://redis:6379/0",
            JWT_SECRET_KEY="a-very-strong-production-secret-string-exceeding-32-chars",
            COOKIE_SECURE=True,
            GROQ_API_KEY=None,
            GEMINI_API_KEY=None,
        )
        bad_app = create_app(settings_override=bad_settings)
        with pytest.raises(RuntimeError, match="At least one approved LLM provider key"):
            async with bad_app.router.lifespan_context(bad_app):
                pass

        # Starts cleanly when one provider is configured
        ok_settings = Settings(
            _env_file=None,
            APP_ENV="production",
            MONGODB_URL="mongodb://mongo:27017",
            MONGODB_DATABASE="adigo",
            QDRANT_URL="http://qdrant:6333",
            REDIS_URL="redis://redis:6379/0",
            JWT_SECRET_KEY="a-very-strong-production-secret-string-exceeding-32-chars",
            COOKIE_SECURE=True,
            GROQ_API_KEY="unit-test-only-groq-placeholder",
            GEMINI_API_KEY=None,
        )
        assert ok_settings.has_any_llm_provider is True

    def test_log_redaction_sanitizes_keys_and_bearer_headers(self) -> None:
        sample = (
            "Authorization: Bearer abc.def.ghi key=AIzaDummyValue123456 token=gsk_DummyKey123456"
        )
        redacted = redact_sensitive_text(sample)
        assert "abc.def.ghi" not in redacted
        assert "AIzaDummyValue123456" not in redacted
        assert "gsk_DummyKey123456" not in redacted


class TestProviderAdaptersAndErrors:
    """Verify Groq/Gemini streaming normalization, timeouts, cancellation, and error mapping."""

    async def test_groq_adapter_streams_text_and_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            GROQ_API_KEY="unit-test-only-groq-placeholder",
        )
        provider = GroqProvider(settings)

        async def fake_astream(_messages):
            yield SimpleNamespace(content="ADIGO ", usage_metadata=None)
            yield SimpleNamespace(
                content="uses Qdrant [1].",
                usage_metadata={"input_tokens": 20, "output_tokens": 5, "total_tokens": 25},
            )

        monkeypatch.setattr(
            provider, "_build_client", lambda: SimpleNamespace(astream=fake_astream)
        )
        chunks = [c async for c in provider.stream_chat([])]
        assert "".join(c.text_delta for c in chunks) == "ADIGO uses Qdrant [1]."
        assert chunks[-1].token_usage is not None
        assert chunks[-1].token_usage.total_tokens == 25

    async def test_gemini_adapter_extracts_text_blocks_and_ignores_signatures(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            GEMINI_API_KEY="unit-test-only-gemini-placeholder",
        )
        provider = GeminiProvider(settings)

        async def fake_astream(_messages):
            yield SimpleNamespace(
                content=[
                    {"type": "thinking", "thinking": "hidden internal chain of thought"},
                    {"type": "text", "text": "Gemini grounded "},
                ],
                usage_metadata=None,
            )
            yield SimpleNamespace(
                content=[
                    {"type": "text", "text": "answer [1].", "extras": {"signature": "sig123"}},
                ],
                usage_metadata={"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
            )

        monkeypatch.setattr(
            provider, "_build_client", lambda: SimpleNamespace(astream=fake_astream)
        )
        chunks = [c async for c in provider.stream_chat([])]
        combined = "".join(c.text_delta for c in chunks)
        assert combined == "Gemini grounded answer [1]."
        assert "hidden internal chain of thought" not in combined

    def test_error_normalization_covers_rate_limits_auth_timeout_and_model_errors(self) -> None:
        class FakeRateLimitError(Exception):
            status_code = 429

        rl = normalize_provider_exception(
            FakeRateLimitError("Rate limit reached. Retry-After: 12"),
            provider_name="Groq",
        )
        assert rl.code == "PROVIDER_RATE_LIMITED"
        assert rl.retry_after_seconds == 12
        assert rl.status_code == 429

        class FakeAuthError(Exception):
            status_code = 401

        auth_err = normalize_provider_exception(
            FakeAuthError("Invalid secret key sk-test"),
            provider_name="Google Gemini",
            secret_values=("sk-test",),
        )
        assert auth_err.code == "PROVIDER_AUTHENTICATION_FAILED"
        assert "sk-test" not in auth_err.message

        timeout_err = normalize_provider_exception(TimeoutError(), provider_name="Groq")
        assert timeout_err.code == "PROVIDER_TIMEOUT"

        class FakeNotFoundError(Exception):
            status_code = 404

        model_err = normalize_provider_exception(
            FakeNotFoundError("not found"), provider_name="Groq"
        )
        assert model_err.code == "MODEL_UNAVAILABLE"

    def test_factory_does_not_fall_back_when_selected_provider_unconfigured(self) -> None:
        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            GROQ_API_KEY="unit-test-only-groq-placeholder",
            GEMINI_API_KEY=None,
        )
        factory = LLMProviderFactory(settings)
        with pytest.raises(AppError) as exc_info:
            factory.get_provider(provider="gemini", model="gemini-3.5-flash-lite")
        assert exc_info.value.code == "PROVIDER_NOT_CONFIGURED"

    async def test_stream_cancellation_stops_iteration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            GROQ_API_KEY="unit-test-only-groq-placeholder",
        )
        provider = GroqProvider(settings)
        cancel_event = asyncio.Event()

        async def fake_astream(_messages):
            yield SimpleNamespace(content="Part 1 ", usage_metadata=None)
            cancel_event.set()
            yield SimpleNamespace(content="Part 2 should stop", usage_metadata=None)

        monkeypatch.setattr(
            provider, "_build_client", lambda: SimpleNamespace(astream=fake_astream)
        )
        collected: list[LLMStreamChunk] = [
            c async for c in provider.stream_chat([], cancel_event=cancel_event)
        ]
        assert [c.text_delta for c in collected] == ["Part 1 "]


class TestDenseRetrievalContextAndCitations:
    """Verify Qdrant dense-only filtering, context budgets, history bounds, and citations."""

    async def test_dense_retriever_enforces_user_collection_completed_doc_filters(self) -> None:
        db = InMemoryDatabase()
        doc_repo = DocumentRepository(db)  # type: ignore[arg-type]
        settings = Settings(_env_file=None, APP_ENV="test", MIN_RETRIEVAL_SCORE=0.3)

        completed_doc = await doc_repo.create(
            document_id=ObjectId(),
            user_id="user-a",
            collection_id="col-1",
            original_filename="guide.pdf",
            safe_storage_name="doc1.pdf",
            storage_key="user-a/col-1/doc1/doc1.pdf",
            file_extension=".pdf",
            mime_type="application/pdf",
            file_size_bytes=512,
            checksum_sha256="sha-1",
            embedding_provider="fastembed",
            dense_embedding_model="BAAI/bge-small-en-v1.5",
            sparse_embedding_model="Qdrant/bm25",
            embedding_dimensions=384,
            chunking_config=ChunkingConfigSnapshot(
                chunk_size_tokens=400,
                chunk_overlap_tokens=60,
                min_chunk_tokens=20,
                model_max_tokens=512,
            ),
            initial_status="uploaded",
        )
        await doc_repo.mark_completed(
            document_id=completed_doc.id,
            page_count=3,
            chunk_count=1,
        )

        # Non-completed document in the same collection must never be queried
        await doc_repo.create(
            document_id=ObjectId(),
            user_id="user-a",
            collection_id="col-1",
            original_filename="pending.pdf",
            safe_storage_name="doc2.pdf",
            storage_key="user-a/col-1/doc2/doc2.pdf",
            file_extension=".pdf",
            mime_type="application/pdf",
            file_size_bytes=512,
            checksum_sha256="sha-2",
            embedding_provider="fastembed",
            dense_embedding_model="BAAI/bge-small-en-v1.5",
            sparse_embedding_model="Qdrant/bm25",
            embedding_dimensions=384,
            chunking_config=ChunkingConfigSnapshot(
                chunk_size_tokens=400,
                chunk_overlap_tokens=60,
                min_chunk_tokens=20,
                model_max_tokens=512,
            ),
            initial_status="processing",
        )

        mock_client = AsyncMock()
        mock_client.collection_exists = AsyncMock(return_value=True)
        # Include one foreign point to verify defense-in-depth user isolation
        mock_client.query_points = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="chunk-1",
                        score=0.82,
                        payload={
                            "chunk_id": "chunk-1",
                            "document_id": completed_doc.id,
                            "user_id": "user-a",
                            "collection_id": "col-1",
                            "source_name": "guide.pdf",
                            "file_type": "pdf",
                            "page_number": 2,
                            "section": None,
                            "chunk_index": 0,
                            "text": "Ground truth fact on page 2.",
                            "token_count": 10,
                        },
                    ),
                    SimpleNamespace(
                        id="chunk-foreign",
                        score=0.95,
                        payload={
                            "chunk_id": "chunk-foreign",
                            "document_id": completed_doc.id,
                            "user_id": "user-b",
                            "collection_id": "col-1",
                            "source_name": "secret.pdf",
                            "file_type": "pdf",
                            "page_number": 1,
                            "section": None,
                            "chunk_index": 0,
                            "text": "Should never leak across users.",
                            "token_count": 8,
                        },
                    ),
                ]
            )
        )

        embedder = MagicMock()
        embedder.embed_query = AsyncMock(return_value=[0.1] * 384)
        vector_store = QdrantVectorStore(client=mock_client)
        retriever = DenseRetriever(
            document_repo=doc_repo,
            embedding_provider=embedder,
            vector_store=vector_store,
            settings=settings,
        )

        result = await retriever.retrieve(
            user_id="user-a",
            collection_id="col-1",
            query="What is on page 2?",
            selected_document_ids=[],
        )

        assert result.has_completed_documents is True
        assert result.searched_document_ids == [completed_doc.id]
        assert len(result.hits) == 1
        assert result.hits[0].chunk_id == "chunk-1"

        # Verify query_points used dense vector only + Qdrant Filter conditions
        call_kwargs = mock_client.query_points.call_args.kwargs
        assert call_kwargs["using"] == "dense"
        assert isinstance(call_kwargs["query_filter"], models.Filter)
        must_conds = call_kwargs["query_filter"].must
        assert isinstance(must_conds, list)
        filter_keys = [cond.key for cond in must_conds if isinstance(cond, models.FieldCondition)]
        assert filter_keys == ["user_id", "collection_id", "document_id"]

    def test_context_builder_respects_token_budget_and_deduplicates(self) -> None:
        counter = OfflineFallbackTokenCounter()
        hits = [
            DenseSearchHit(
                chunk_id="c1",
                document_id="d1",
                user_id="u1",
                collection_id="col1",
                source_name="paper.pdf",
                file_type="pdf",
                page_number=3,
                section=None,
                chunk_index=0,
                text="First evidence chunk with important finding. " * 4,
                token_count=30,
                score=0.9,
            ),
            DenseSearchHit(
                chunk_id="c1",  # duplicate chunk_id
                document_id="d1",
                user_id="u1",
                collection_id="col1",
                source_name="paper.pdf",
                file_type="pdf",
                page_number=3,
                section=None,
                chunk_index=0,
                text="First evidence chunk with important finding. " * 4,
                token_count=30,
                score=0.88,
            ),
            DenseSearchHit(
                chunk_id="c2",
                document_id="d2",
                user_id="u1",
                collection_id="col1",
                source_name="notes.md",
                file_type="md",
                page_number=None,
                section="Deployment",
                chunk_index=1,
                text="Second chunk that would overflow small budget. " * 20,
                token_count=180,
                score=0.75,
            ),
        ]

        built = build_citation_context(hits, max_chunks=6, max_tokens=100, token_counter=counter)
        assert built.selected_count == 1
        assert 1 in built.source_map
        assert 'document="paper.pdf" page="3"' in built.context_text

    def test_citation_validator_maps_valid_strips_invalid_and_never_invents_pages(self) -> None:
        source_map = {
            1: DenseSearchHit(
                chunk_id="c-pdf",
                document_id="d-pdf",
                user_id="u1",
                collection_id="col1",
                source_name="architecture.pdf",
                file_type="pdf",
                page_number=4,
                section=None,
                chunk_index=0,
                text="FastEmbed generates 384-d embeddings.",
                token_count=8,
                score=0.85,
            ),
            2: DenseSearchHit(
                chunk_id="c-md",
                document_id="d-md",
                user_id="u1",
                collection_id="col1",
                source_name="readme.md",
                file_type="md",
                page_number=99,  # non-PDF must NEVER retain page numbers
                section="Storage",
                chunk_index=1,
                text="Files are stored under collection directories.",
                token_count=8,
                score=0.78,
            ),
            3: DenseSearchHit(
                chunk_id="c-unused",
                document_id="d-txt",
                user_id="u1",
                collection_id="col1",
                source_name="unused.txt",
                file_type="txt",
                page_number=None,
                section=None,
                chunk_index=0,
                text="Unused passage.",
                token_count=4,
                score=0.5,
            ),
        }

        raw = (
            "<think>internal thought</think>Vectors use 384 dims [1, 99]. Storage uses dirs 【2】."
        )
        canonical, citations = validate_and_extract_citations(raw, source_map)

        assert "<think>" not in canonical
        assert "[99]" not in canonical
        assert "[1]" in canonical
        assert "[2]" in canonical
        # Only referenced citations [1] and [2] are persisted; unused [3] is omitted
        assert [c.citation_id for c in citations] == [1, 2]
        assert citations[0].page_number == 4
        assert citations[0].document_name == "architecture.pdf"
        assert citations[1].page_number is None
        assert citations[1].section == "Storage"

    def test_bounded_history_window_respects_limits_and_separates_context(self) -> None:
        counter = OfflineFallbackTokenCounter()
        now = datetime.now(UTC)
        msgs = [
            MessageDocument(
                id=f"m{i}",
                conversation_id="conv1",
                user_id="u1",
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn message number {i} " * 5,
                status="completed",
                created_at=now,
            )
            for i in range(10)
        ]

        selected = select_bounded_history(
            msgs,
            max_messages=4,
            max_tokens=100,
            token_counter=counter,
        )
        assert 1 <= len(selected) <= 4
        assert selected[-1].id == "m9"

        prompt_msgs = build_rag_messages(
            question="Latest question?",
            context_text='<source id="1" document="a.pdf" page="1" section="">Fact</source>',
            history_messages=selected,
        )
        assert prompt_msgs[0].type == "system"
        assert prompt_msgs[-1].type == "human"
        assert "<sources>" in str(prompt_msgs[-1].content)
        assert "<question>" in str(prompt_msgs[-1].content)
