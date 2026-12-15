"""Integration tests for Phase 4 conversations, streaming chat, citations, and tenant isolation."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.config import Settings
from app.repositories.documents import DocumentRepository
from app.services.llm.errors import NormalizedLLMError


async def _register_and_login(
    client: AsyncClient, *, email: str, password: str = "StrongPass123"
) -> tuple[dict[str, str], str]:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": "Test User"},
    )
    assert reg.status_code == 201
    user_id = reg.json()["id"]
    login = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, user_id


async def _create_collection(client: AsyncClient, headers: dict[str, str], name: str) -> str:
    resp = await client.post(
        "/api/v1/collections",
        headers=headers,
        json={"name": name, "description": "Test collection"},
    )
    assert resp.status_code == 201
    return str(resp.json()["id"])


async def _seed_document(
    app: FastAPI,
    *,
    user_id: str,
    collection_id: str,
    filename: str = "architecture.pdf",
    file_extension: str = ".pdf",
    status_value: str = "completed",
) -> str:
    from app.models.document import ChunkingConfigSnapshot

    repo = DocumentRepository(app.state.mongodb.get_database())
    doc = await repo.create(
        document_id=ObjectId(),
        user_id=user_id,
        collection_id=collection_id,
        original_filename=filename,
        safe_storage_name=f"stored_{filename}",
        storage_key=f"{user_id}/{collection_id}/{filename}",
        file_extension=file_extension,
        mime_type="application/pdf" if file_extension == ".pdf" else "text/markdown",
        file_size_bytes=256,
        checksum_sha256=f"checksum-{filename}-{ObjectId()}",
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
    if status_value == "completed":
        await repo.mark_completed(
            document_id=doc.id,
            page_count=4 if file_extension == ".pdf" else None,
            chunk_count=2,
        )
    elif status_value == "failed":
        await repo.mark_failed(
            document_id=doc.id,
            error_code="OCR_REQUIRED",
            error_message="Needs OCR",
        )
    return doc.id


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_raw = line.split(":", 1)[1].strip()
        if data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


class TestModelsAndConversationsAPI:
    """Tests for /llm/models, conversation CRUD, model selection, and tenant isolation."""

    async def test_llm_models_requires_auth_and_returns_two_models(
        self, client: AsyncClient
    ) -> None:
        unauth = await client.get("/api/v1/llm/models")
        assert unauth.status_code == 401

        headers, _ = await _register_and_login(client, email="models@example.com")
        resp = await client.get("/api/v1/llm/models", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 2
        assert data[0]["provider"] == "groq"
        assert data[0]["model"] == "openai/gpt-oss-120b"
        assert data[0]["configured"] is True
        assert data[0]["is_default"] is True
        assert data[1]["provider"] == "gemini"
        assert data[1]["model"] == "gemini-3.5-flash-lite"
        assert data[1]["configured"] is True
        assert data[1]["is_default"] is False

    async def test_conversation_crud_model_switching_doc_filter_and_isolation(
        self, app_instance: FastAPI, client: AsyncClient
    ) -> None:
        headers_a, user_a = await _register_and_login(client, email="usera@example.com")
        headers_b, _ = await _register_and_login(client, email="userb@example.com")

        col_a = await _create_collection(client, headers_a, "Collection A")
        completed_doc = await _seed_document(
            app_instance, user_id=user_a, collection_id=col_a, filename="valid.pdf"
        )
        failed_doc = await _seed_document(
            app_instance,
            user_id=user_a,
            collection_id=col_a,
            filename="failed.pdf",
            status_value="failed",
        )

        # Reject invalid/uncompleted document filter
        bad_doc_resp = await client.post(
            f"/api/v1/collections/{col_a}/conversations",
            headers=headers_a,
            json={"selected_document_ids": [failed_doc]},
        )
        assert bad_doc_resp.status_code == 422
        assert bad_doc_resp.json()["error"]["code"] == "INVALID_DOCUMENT_FILTER"

        # Reject invalid model combination
        bad_model_resp = await client.post(
            f"/api/v1/collections/{col_a}/conversations",
            headers=headers_a,
            json={"provider": "groq", "model": "gemini-3.5-flash-lite"},
        )
        assert bad_model_resp.status_code == 422
        assert bad_model_resp.json()["error"]["code"] == "INVALID_MODEL_SELECTION"

        # Default creates Groq GPT-OSS 120B conversation
        create_resp = await client.post(
            f"/api/v1/collections/{col_a}/conversations",
            headers=headers_a,
            json={"selected_document_ids": [completed_doc]},
        )
        assert create_resp.status_code == 201
        conv = create_resp.json()
        conv_id = conv["id"]
        assert conv["provider"] == "groq"
        assert conv["model"] == "openai/gpt-oss-120b"
        assert conv["selected_document_ids"] == [completed_doc]
        assert conv["title"] == "New Chat"

        # Rename & switch model to Gemini
        patch_resp = await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers_a,
            json={
                "title": "Architecture Research",
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
            },
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["title"] == "Architecture Research"
        assert patch_resp.json()["provider"] == "gemini"
        assert patch_resp.json()["model"] == "gemini-3.5-flash-lite"

        # User B cannot access, list, update, stream, or delete User A's collection/conversation
        assert (
            await client.get(f"/api/v1/collections/{col_a}/conversations", headers=headers_b)
        ).status_code == 404
        assert (
            await client.post(
                f"/api/v1/collections/{col_a}/conversations", headers=headers_b, json={}
            )
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/conversations/{conv_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.patch(
                f"/api/v1/conversations/{conv_id}", headers=headers_b, json={"title": "Hijacked"}
            )
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers_b)
        ).status_code == 404
        assert (
            await client.post(
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers_b,
                json={"content": "Steal context"},
            )
        ).status_code == 404
        assert (
            await client.delete(f"/api/v1/conversations/{conv_id}", headers=headers_b)
        ).status_code == 404

        # List recent and collection conversations
        recent = await client.get("/api/v1/conversations", headers=headers_a)
        assert recent.status_code == 200
        assert len(recent.json()["items"]) == 1

        col_list = await client.get(f"/api/v1/collections/{col_a}/conversations", headers=headers_a)
        assert col_list.status_code == 200
        assert col_list.json()["pagination"]["total"] == 1

        # Delete conversation succeeds cleanly and idempotent repeat gives 404
        assert (
            await client.delete(f"/api/v1/conversations/{conv_id}", headers=headers_a)
        ).status_code == 204
        assert (
            await client.delete(f"/api/v1/conversations/{conv_id}", headers=headers_a)
        ).status_code == 404


class TestStreamingRAGAndPersistence:
    """Tests for SSE streaming, citation validation, idempotency, rate limits, and cleanup."""

    async def test_streaming_groq_and_gemini_switch_persists_citations_and_idempotency(
        self,
        app_instance: FastAPI,
        mock_qdrant_client: AsyncMock,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        headers, user_id = await _register_and_login(client, email="rag@example.com")
        col_id = await _create_collection(client, headers, "RAG Collection")
        pdf_id = await _seed_document(
            app_instance,
            user_id=user_id,
            collection_id=col_id,
            filename="system.pdf",
            file_extension=".pdf",
        )
        md_id = await _seed_document(
            app_instance,
            user_id=user_id,
            collection_id=col_id,
            filename="notes.md",
            file_extension=".md",
        )

        # Configure mock Qdrant points
        mock_qdrant_client.query_points = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="chunk-pdf-1",
                        score=0.89,
                        payload={
                            "chunk_id": "chunk-pdf-1",
                            "document_id": pdf_id,
                            "user_id": user_id,
                            "collection_id": col_id,
                            "source_name": "system.pdf",
                            "file_type": "pdf",
                            "page_number": 2,
                            "section": None,
                            "chunk_index": 0,
                            "text": "ADIGO stores vector chunks in Qdrant with 384 dims.",
                            "token_count": 12,
                        },
                    ),
                    SimpleNamespace(
                        id="chunk-md-1",
                        score=0.77,
                        payload={
                            "chunk_id": "chunk-md-1",
                            "document_id": md_id,
                            "user_id": user_id,
                            "collection_id": col_id,
                            "source_name": "notes.md",
                            "file_type": "md",
                            "page_number": None,
                            "section": "Ingestion",
                            "chunk_index": 0,
                            "text": "Background jobs run via Redis and ARQ workers.",
                            "token_count": 10,
                        },
                    ),
                ]
            )
        )

        # Mock Groq and Gemini Chat models cleanly
        async def fake_groq_astream(_messages):
            yield SimpleNamespace(content="Qdrant stores chunks ", usage_metadata=None)
            yield SimpleNamespace(
                content="at 384 dims [1] and bogus [77].",
                usage_metadata={"input_tokens": 50, "output_tokens": 12, "total_tokens": 62},
            )

        async def fake_gemini_astream(_messages):
            yield SimpleNamespace(
                content=[{"type": "text", "text": "Workers use Redis and ARQ [2]."}],
                usage_metadata={"input_tokens": 60, "output_tokens": 9, "total_tokens": 69},
            )

        from app.services.llm.gemini_provider import GeminiProvider
        from app.services.llm.groq_provider import GroqProvider

        async def fake_complete_chat(
            _self: object, _messages: object, *, max_tokens: int | None = None
        ) -> tuple[str, None]:
            return (
                '{"intent":"factual","standalone_query":"How are chunks stored in ADIGO?",'
                '"strategy":"single","search_queries":["How are chunks stored in ADIGO?"],'
                '"sub_questions":[]}',
                None,
            )

        monkeypatch.setattr(GroqProvider, "complete_chat", fake_complete_chat)
        monkeypatch.setattr(GeminiProvider, "complete_chat", fake_complete_chat)
        monkeypatch.setattr(
            GroqProvider,
            "_build_client",
            lambda self, **_kwargs: SimpleNamespace(astream=fake_groq_astream),
        )
        monkeypatch.setattr(
            GeminiProvider,
            "_build_client",
            lambda self, **_kwargs: SimpleNamespace(astream=fake_gemini_astream),
        )

        conv_resp = await client.post(
            f"/api/v1/collections/{col_id}/conversations",
            headers=headers,
            json={},
        )
        assert conv_resp.status_code == 201
        conv_id = conv_resp.json()["id"]

        # 1. Stream with default Groq model
        stream_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "How are chunks stored in ADIGO?", "client_message_id": "msg-1"},
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse_frames(stream_resp.text)
        event_names = [name for name, _ in frames]
        assert event_names == [
            "status",
            "status",
            "status",
            "status",
            "sources",
            "status",
            "token",
            "token",
            "citations",
            "done",
        ]
        status_stages = [payload["stage"] for name, payload in frames if name == "status"]
        assert status_stages == [
            "understanding_question",
            "searching_documents",
            "fusing_results",
            "diversifying_results",
            "generating_answer",
        ]
        done_payload = frames[-1][1]
        assert done_payload["provider"] == "groq"
        assert done_payload["model"] == "openai/gpt-oss-120b"
        assert "[77]" not in done_payload["content"]
        assert "[1]" in done_payload["content"]
        assert len(done_payload["citations"]) == 1
        assert done_payload["citations"][0]["document_name"] == "system.pdf"
        assert done_payload["citations"][0]["page_number"] == 2

        # Idempotent retry with same client_message_id must not create duplicate user messages
        replay_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "How are chunks stored in ADIGO?", "client_message_id": "msg-1"},
        )
        assert replay_resp.status_code == 200
        replay_frames = _parse_sse_frames(replay_resp.text)
        assert replay_frames[-1][0] == "done"

        # Deterministic initial title set from first question
        conv_after_first = (
            await client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
        ).json()
        assert conv_after_first["title"] == "How are chunks stored in ADIGO?"
        assert conv_after_first["message_count"] == 2

        # 2. Switch conversation model to Gemini and ask follow-up question
        switch_resp = await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers,
            json={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
        )
        assert switch_resp.status_code == 200

        stream_gemini = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "How do background jobs run?", "client_message_id": "msg-2"},
        )
        assert stream_gemini.status_code == 200
        gemini_frames = _parse_sse_frames(stream_gemini.text)
        gemini_done = gemini_frames[-1][1]
        assert gemini_done["provider"] == "gemini"
        assert gemini_done["model"] == "gemini-3.5-flash-lite"
        assert gemini_done["citations"][0]["document_name"] == "notes.md"
        assert gemini_done["citations"][0]["page_number"] is None
        assert gemini_done["citations"][0]["section"] == "Ingestion"

        # Verify first message retained Groq metadata while second message stored Gemini metadata
        msgs_resp = await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
        assert msgs_resp.status_code == 200
        items = msgs_resp.json()["items"]
        assert len(items) == 4
        assert [m["role"] for m in items] == ["user", "assistant", "user", "assistant"]
        assert items[1]["provider"] == "groq"
        assert items[1]["model"] == "openai/gpt-oss-120b"
        assert items[3]["provider"] == "gemini"
        assert items[3]["model"] == "gemini-3.5-flash-lite"

        # 3. Document deletion scrubs citations and removes document from filters while keeping text
        await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers,
            json={"selected_document_ids": [pdf_id, md_id]},
        )
        del_doc_resp = await client.delete(f"/api/v1/documents/{pdf_id}", headers=headers)
        assert del_doc_resp.status_code == 204

        conv_after_del = (
            await client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
        ).json()
        assert conv_after_del["selected_document_ids"] == [md_id]

        msgs_after_del = (
            await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
        ).json()["items"]
        first_assistant = msgs_after_del[1]
        assert first_assistant["content"] == "Qdrant stores chunks at 384 dims [1] and bogus."
        assert first_assistant["citations"][0]["source_deleted"] is True
        assert first_assistant["citations"][0]["excerpt"] == "[Source document deleted]"
        # Unrelated citation in second assistant message stays intact
        assert msgs_after_del[3]["citations"][0]["source_deleted"] is False

        # 4. Collection deletion removes conversations & messages cleanly
        del_col_resp = await client.delete(f"/api/v1/collections/{col_id}", headers=headers)
        assert del_col_resp.status_code == 204
        assert (
            await client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
        ).status_code == 404

    async def test_insufficient_evidence_skips_llm_and_rate_limit_does_not_fallback(
        self,
        app_instance: FastAPI,
        mock_qdrant_client: AsyncMock,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        headers, user_id = await _register_and_login(client, email="limits@example.com")
        col_id = await _create_collection(client, headers, "Limits Collection")
        await _seed_document(app_instance, user_id=user_id, collection_id=col_id)

        conv_id = (
            await client.post(
                f"/api/v1/collections/{col_id}/conversations", headers=headers, json={}
            )
        ).json()["id"]

        # Case A: Qdrant returns no points -> insufficient evidence without calling LLM
        mock_qdrant_client.query_points = AsyncMock(return_value=SimpleNamespace(points=[]))
        llm_called = False

        async def fail_if_called(*_args, **_kwargs):
            nonlocal llm_called
            llm_called = True
            yield SimpleNamespace(content="Should not run", usage_metadata=None)

        from app.services.llm.groq_provider import GroqProvider

        async def fake_planner_complete(
            _self: object, _messages: object, *, max_tokens: int | None = None
        ) -> tuple[str, None]:
            return (
                '{"intent":"factual","standalone_query":"What is the secret password?",'
                '"strategy":"single","search_queries":["What is the secret password?"],'
                '"sub_questions":[]}',
                None,
            )

        monkeypatch.setattr(GroqProvider, "complete_chat", fake_planner_complete)
        monkeypatch.setattr(GroqProvider, "stream_chat", fail_if_called)

        resp_insuff = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "What is the unknown secret?", "client_message_id": "insuff-1"},
        )
        assert resp_insuff.status_code == 200
        assert llm_called is False
        frames_insuff = _parse_sse_frames(resp_insuff.text)
        assert frames_insuff[-1][0] == "done"
        expected_insuff = (
            "I couldn't find enough information in the selected documents to answer that question."
        )
        assert frames_insuff[-1][1]["content"] == expected_insuff
        assert frames_insuff[-1][1]["insufficient_evidence"] is True

        # Case B: Groq raises PROVIDER_RATE_LIMITED -> emits error, NO Gemini fallback
        mock_qdrant_client.query_points = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="c1",
                        score=0.9,
                        payload={
                            "chunk_id": "c1",
                            "document_id": (
                                await DocumentRepository(
                                    app_instance.state.mongodb.get_database()
                                ).list_all_in_collection_for_user(
                                    user_id=user_id, collection_id=col_id
                                )
                            )[0].id,
                            "user_id": user_id,
                            "collection_id": col_id,
                            "source_name": "architecture.pdf",
                            "file_type": "pdf",
                            "page_number": 1,
                            "section": None,
                            "chunk_index": 0,
                            "text": "Sample text",
                            "token_count": 3,
                        },
                    )
                ]
            )
        )

        async def raise_rate_limit(*_args, **_kwargs):
            raise NormalizedLLMError(
                code="PROVIDER_RATE_LIMITED",
                message=(
                    "Groq rate limit reached. Try again in about 10s or switch to the other model."
                ),
                status_code=429,
                retry_after_seconds=10,
            )
            yield  # pragma: no cover

        gemini_fallback_called = False

        async def fail_if_gemini_called(*_args, **_kwargs):
            nonlocal gemini_fallback_called
            gemini_fallback_called = True
            yield MagicMock()

        from app.services.llm.gemini_provider import GeminiProvider

        monkeypatch.setattr(GroqProvider, "complete_chat", fake_planner_complete)
        monkeypatch.setattr(GroqProvider, "stream_chat", raise_rate_limit)
        monkeypatch.setattr(GeminiProvider, "complete_chat", fail_if_gemini_called)
        monkeypatch.setattr(GeminiProvider, "stream_chat", fail_if_gemini_called)

        resp_rl = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "Explain sample text", "client_message_id": "rl-1"},
        )
        assert resp_rl.status_code == 200
        assert gemini_fallback_called is False
        frames_rl = _parse_sse_frames(resp_rl.text)
        assert frames_rl[-1][0] == "error"
        assert frames_rl[-1][1]["code"] == "PROVIDER_RATE_LIMITED"
        assert frames_rl[-1][1]["retry_after_seconds"] == 10

        msgs = (
            await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
        ).json()["items"]
        assert msgs[-1]["status"] == "failed"
        assert msgs[-1]["error_code"] == "PROVIDER_RATE_LIMITED"
        assert msgs[-1]["provider"] == "groq"

    async def test_unconfigured_provider_is_rejected_without_switching(
        self,
        tmp_path: Path,
        memory_db: Any,
        mock_qdrant_client: AsyncMock,
        mock_ingestion_queue: AsyncMock,
    ) -> None:
        from httpx import ASGITransport
        from httpx import AsyncClient as HttpxAsyncClient

        from app.main import create_app
        from app.services.ingestion.chunker import OfflineFallbackTokenCounter
        from app.services.storage.local import LocalStorageBackend

        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            MONGODB_URL="mongodb://localhost:27017",
            MONGODB_DATABASE="adigo_test",
            QDRANT_URL="http://localhost:6333",
            REDIS_URL="redis://localhost:6379/0",
            JWT_SECRET_KEY="test-only-jwt-secret-with-more-than-32-bytes-length",
            STORAGE_LOCAL_ROOT=str(tmp_path / "uploads"),
            GROQ_API_KEY="unit-test-only-groq-placeholder",
            GEMINI_API_KEY=None,
        )
        app = create_app(settings_override=settings)
        mock_mongo = MagicMock()
        mock_mongo.ping = AsyncMock(return_value=True)
        mock_mongo.ensure_indexes = AsyncMock(return_value=None)
        mock_mongo.get_database = MagicMock(return_value=memory_db)
        app.state.mongodb = mock_mongo
        mock_qdrant = MagicMock()
        mock_qdrant.ping = AsyncMock(return_value=True)
        mock_qdrant.get_client = MagicMock(return_value=mock_qdrant_client)
        app.state.qdrant = mock_qdrant
        mock_redis = AsyncMock()
        mock_redis.ping = AsyncMock(return_value=True)
        app.state.redis = mock_redis
        app.state.storage = LocalStorageBackend(settings.STORAGE_LOCAL_ROOT)
        app.state.ingestion_queue = mock_ingestion_queue
        mock_embedder = MagicMock()
        mock_embedder.embed_query = AsyncMock(return_value=[0.01] * 384)
        mock_embedder.get_token_counter = MagicMock(return_value=OfflineFallbackTokenCounter())
        app.state.embedding_provider = mock_embedder

        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with HttpxAsyncClient(
            transport=transport, base_url="http://testserver"
        ) as test_client:
            headers, _ = await _register_and_login(test_client, email="unconf@example.com")
            col_id = await _create_collection(test_client, headers, "Unconf")
            conv_id = (
                await test_client.post(
                    f"/api/v1/collections/{col_id}/conversations",
                    headers=headers,
                    json={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
                )
            ).json()["id"]
            stream_err = await test_client.post(
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Hello?"},
            )
            assert stream_err.status_code == 503
            assert stream_err.json()["error"]["code"] == "PROVIDER_NOT_CONFIGURED"

    async def test_client_disconnect_persists_cancelled_assistant_message(
        self,
        app_instance: FastAPI,
        mock_qdrant_client: AsyncMock,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from app.repositories.conversations import ConversationRepository
        from app.repositories.messages import MessageRepository
        from app.schemas.message import StreamMessageRequest
        from app.services.chat import ChatService
        from app.services.llm.base import LLMStreamChunk
        from app.services.llm.factory import LLMProviderFactory
        from app.services.llm.groq_provider import GroqProvider
        from app.services.rag.retriever import DenseRetriever
        from app.services.vector_store.qdrant_store import QdrantVectorStore

        headers, user_id = await _register_and_login(client, email="cancel@example.com")
        col_id = await _create_collection(client, headers, "Cancel Collection")
        doc_id = await _seed_document(app_instance, user_id=user_id, collection_id=col_id)
        conv_id = (
            await client.post(
                f"/api/v1/collections/{col_id}/conversations", headers=headers, json={}
            )
        ).json()["id"]

        mock_qdrant_client.query_points = AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="c1",
                        score=0.9,
                        payload={
                            "chunk_id": "c1",
                            "document_id": doc_id,
                            "user_id": user_id,
                            "collection_id": col_id,
                            "source_name": "architecture.pdf",
                            "file_type": "pdf",
                            "page_number": 1,
                            "section": None,
                            "chunk_index": 0,
                            "text": "Sample text",
                            "token_count": 3,
                        },
                    )
                ]
            )
        )

        checks = 0

        async def fake_is_disconnected() -> bool:
            nonlocal checks
            checks += 1
            return checks >= 2

        async def slow_stream(_self, _messages, *, cancel_event=None):
            yield LLMStreamChunk(text_delta="First chunk ")
            yield LLMStreamChunk(text_delta="Second chunk")

        async def fake_cancel_planner(
            _self: object, _messages: object, *, max_tokens: int | None = None
        ) -> tuple[str, None]:
            return (
                '{"intent":"factual","standalone_query":"Explain sample",'
                '"strategy":"single","search_queries":["Explain sample"],'
                '"sub_questions":[]}',
                None,
            )

        monkeypatch.setattr(GroqProvider, "complete_chat", fake_cancel_planner)
        monkeypatch.setattr(GroqProvider, "stream_chat", slow_stream)

        db = app_instance.state.mongodb.get_database()
        settings = app_instance.state.settings
        chat_svc = ChatService(
            conversation_repo=ConversationRepository(db),
            message_repo=MessageRepository(db),
            retriever=DenseRetriever(
                document_repo=DocumentRepository(db),
                embedding_provider=app_instance.state.embedding_provider,
                vector_store=QdrantVectorStore(client=mock_qdrant_client),
                settings=settings,
            ),
            embedding_provider=app_instance.state.embedding_provider,
            llm_factory=LLMProviderFactory(settings),
            settings=settings,
        )
        conv, llm = await chat_svc.prepare_stream(conversation_id=conv_id, user_id=user_id)
        fake_req = SimpleNamespace(is_disconnected=fake_is_disconnected)

        emitted = [
            frame
            async for frame in chat_svc.stream_response(
                request=fake_req,  # type: ignore[arg-type]
                conversation=conv,
                llm_provider=llm,
                payload=StreamMessageRequest(content="Explain sample"),
                user_id=user_id,
                request_id="req-cancel-1",
            )
        ]
        assert any("First chunk" in frame for frame in emitted)

        msgs = (
            await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
        ).json()["items"]
        assert msgs[-1]["status"] == "cancelled"
        assert msgs[-1]["error_code"] == "GENERATION_CANCELLED"


@pytest.mark.parametrize("name", ["direct", "partial", "unsupported", "mismatch", "error"])
async def test_phase6_sse_boundary(
    name: str,
    app_instance: FastAPI,
    mock_qdrant_client: AsyncMock,
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.eval_phase6 import Scenario

    from app.services.llm.groq_provider import GroqProvider

    app_instance.state.settings.CORRECTIVE_RAG_ENABLED = True
    headers, uid = await _register_and_login(client, email="graph@example.com")
    col = await _create_collection(client, headers, "Workflow")
    doc = await _seed_document(app_instance, user_id=uid, collection_id=col)
    cid = (
        await client.post(f"/api/v1/collections/{col}/conversations", headers=headers, json={})
    ).json()["id"]
    case = Scenario("direct" if name == "error" else name)
    mock_qdrant_client.query_points = AsyncMock(
        return_value=SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="ch",
                    score=0.9,
                    payload=dict(
                        chunk_id="ch",
                        document_id=doc,
                        user_id=uid,
                        collection_id=col,
                        source_name="architecture.pdf",
                        file_type="pdf",
                        page_number=1,
                        section=None,
                        chunk_index=0,
                        text="Iris is located in Pune.",
                        token_count=7,
                    ),
                )
            ]
        )
    )
    monkeypatch.setattr(GroqProvider, "complete_chat", case.complete)
    if name == "error":

        def fail(*args: Any, **kwargs: Any) -> None:
            raise NormalizedLLMError(code="PROVIDER_RATE_LIMITED", message="busy")

        monkeypatch.setattr(GroqProvider, "stream_chat", fail)
    else:
        monkeypatch.setattr(GroqProvider, "stream_chat", case.generate)
    response = await client.post(
        f"/api/v1/conversations/{cid}/messages/stream",
        headers=headers,
        json={"content": case.question, "client_message_id": "phase6-case"},
    )
    frames = _parse_sse_frames(response.text)
    sequence = [d["stage"] if n == "status" else n for n, d in frames]
    search = ["searching_documents", "fusing_results", "diversifying_results", "grading_evidence"]
    expected = ["loading_memory", "planning", *search]
    if name == "partial":
        expected += ["refining_search", *search]
    if name == "unsupported":
        expected += ["complete", "token", "citations", "done"]
    else:
        expected += ["building_context", "generating_answer"]
        if name == "error":
            expected += ["error"]
        else:
            expected += ["verifying_answer"]
            if name == "mismatch":
                expected += ["revising_answer", "verifying_answer"]
            expected += ["sources", "token", "complete", "citations", "done"]
    assert sequence == expected
    assert "[99]" not in response.text
    if name not in {"unsupported", "error"}:
        assert frames[-1][1]["citations"][0]["document_id"] == doc
    if name == "unsupported":
        assert frames[-1][1]["insufficient_evidence"] and not frames[-1][1]["citations"]
    for suffix in ("", "/messages"):
        result = await client.get(f"/api/v1/conversations/{cid}{suffix}", headers=headers)
        assert result.status_code == 200
        for private in (
            "memory_summary",
            "retrieval_metadata",
            "evidence_grade",
            "stage_latencies",
            "conflict_detected",
        ):
            assert private not in result.text


async def test_phase6_long_memory_summarization_api_isolation(
    app_instance: FastAPI,
    memory_db: Any,
    mock_qdrant_client: AsyncMock,
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from scripts.eval_phase6 import Scenario

    from app.services.llm.groq_provider import GroqProvider

    settings = app_instance.state.settings
    monkeypatch.setattr(settings, "CORRECTIVE_RAG_ENABLED", True)
    monkeypatch.setattr(settings, "MEMORY_SUMMARY_TRIGGER_TOKENS", 128)
    monkeypatch.setattr(settings, "MEMORY_RECENT_MESSAGES", 2)

    headers, uid = await _register_and_login(client, email="mem@example.com")
    col = await _create_collection(client, headers, "Memory")
    doc = await _seed_document(app_instance, user_id=uid, collection_id=col)
    cid = (
        await client.post(f"/api/v1/collections/{col}/conversations", headers=headers, json={})
    ).json()["id"]

    mock_qdrant_client.query_points = AsyncMock(
        return_value=SimpleNamespace(
            points=[
                SimpleNamespace(
                    id="ch",
                    score=0.9,
                    payload=dict(
                        chunk_id="ch",
                        document_id=doc,
                        user_id=uid,
                        collection_id=col,
                        source_name="architecture.pdf",
                        file_type="pdf",
                        page_number=1,
                        section=None,
                        chunk_index=0,
                        text="Iris is located in Pune.",
                        token_count=7,
                    ),
                )
            ]
        )
    )
    case = Scenario("direct")
    seen_planner_prompts: list[str] = []

    async def complete_with_memory(
        _provider: Any, messages: list[Any], **kwargs: Any
    ) -> tuple[str, None]:
        sys_text = messages[0].content
        if sys_text.startswith("Summarize older turns"):
            return "Earlier user discussed Iris project details.", None
        if "query planning" in sys_text.lower():
            seen_planner_prompts.append(" ".join(m.content for m in messages))
            return (
                json.dumps(
                    {
                        "intent": "factual",
                        "strategy": "single",
                        "standalone_query": "Where is Iris?",
                    }
                ),
                None,
            )
        return await case.complete(messages, **kwargs)

    from bson import ObjectId

    from app.models.message import MessageDocument
    from app.repositories.messages import MessageRepository

    async def fake_memory_window(
        _self: Any, conversation_id: str, user_id: str, after: str | None, before: str
    ) -> list[MessageDocument]:
        rows = [
            d
            for d in memory_db["messages"]._docs
            if d["conversation_id"] == conversation_id
            and d["user_id"] == user_id
            and d["status"] == "completed"
            and d["_id"] < ObjectId(before)
            and (after is None or d["_id"] > ObjectId(after))
        ]
        rows.sort(key=lambda d: d["_id"])
        return [MessageDocument.from_mongo(d) for d in rows[:64]]

    monkeypatch.setattr(MessageRepository, "memory_window", fake_memory_window)
    monkeypatch.setattr(GroqProvider, "complete_chat", complete_with_memory)
    monkeypatch.setattr(GroqProvider, "stream_chat", case.generate)

    long_note = " ".join(["history_token"] * 140)
    for idx in range(3):
        resp = await client.post(
            f"/api/v1/conversations/{cid}/messages/stream",
            headers=headers,
            json={
                "content": f"Turn {idx} {long_note}. Where is Iris?",
                "client_message_id": f"m-{idx}",
            },
        )
        assert resp.status_code == 200

    # Verify MongoDB conversation summary & cursor advanced without exposing via API
    conv_doc = await memory_db["conversations"].find_one({"_id": ObjectId(cid)})
    assert conv_doc is not None
    assert conv_doc.get("summary_version", 0) >= 1
    assert conv_doc.get("summary_cursor") is not None
    assert conv_doc.get("memory_summary") == "Earlier user discussed Iris project details."
    # Recent messages remained verbatim in planner input alongside summary
    assert any("Earlier user discussed Iris project details." in p for p in seen_planner_prompts)
    assert any("Turn 1" in p for p in seen_planner_prompts)

    for suffix in ("", "/messages"):
        api_res = await client.get(f"/api/v1/conversations/{cid}{suffix}", headers=headers)
        assert api_res.status_code == 200
        assert "memory_summary" not in api_res.text
        assert "summary_cursor" not in api_res.text
        assert "Earlier user discussed Iris project details." not in api_res.text
