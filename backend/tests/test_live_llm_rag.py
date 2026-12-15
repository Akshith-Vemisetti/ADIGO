"""Opt-in live cloud LLM verification for Phase 5 adaptive retrieval & grounded RAG."""

import json
import os
import time
import uuid

import httpx
import pytest

from tests.test_ingestion_pipeline import _make_text_pdf_bytes

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "true",
    reason="Opt-in live LLM tests disabled by default (set RUN_LIVE_LLM_TESTS=true to enable).",
)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, object]]]:
    frames: list[tuple[str, dict[str, object]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if data_line:
            frames.append((event_name, json.loads(data_line)))
    return frames


def test_live_groq_and_gemini_grounded_rag_end_to_end() -> None:
    """Verify real Docker API + Qdrant + FastEmbed BGE/BM25/MiniLM + Groq + Gemini."""
    api_base = os.getenv("ADIGO_LIVE_API_BASE", "http://localhost:8000/api/v1")
    suffix = uuid.uuid4().hex[:8]
    email = f"live.rag.{suffix}@example.com"
    other_email = f"live.other.{suffix}@example.com"
    password = "LiveRagVerifyPassword123"

    pdf_bytes = _make_text_pdf_bytes(
        [
            (
                "ADIGO uses FastEmbed BAAI/bge-small-en-v1.5 with 384 dimensions and Cosine "
                "distance. When a duplicate SHA-256 document is uploaded in the same collection, "
                "ADIGO raises error code ADIGO_ERR_7714 to prevent redundant indexing."
            ),
            (
                "ADIGO applies duplicate upload detection cleanly and prevents repeated identical "
                "document indexing using SHA-256 digests in MongoDB. "
                "ADIGO persists chat conversations and user-owned knowledge "
                "collections inside MongoDB."
            ),
        ]
    )
    md_bytes = (
        b"# Reranker Architecture\n\n"
        b"ADIGO applies Reciprocal Rank Fusion (RRF_K=60), MMR diversification, and "
        b"local FastEmbed TextCrossEncoder Xenova/ms-marco-MiniLM-L-6-v2 reranking.\n"
    )

    collection_id: str | None = None
    headers: dict[str, str] = {}
    with httpx.Client(timeout=120.0) as client:
        try:
            reg = client.post(
                f"{api_base}/auth/register",
                json={"email": email, "password": password, "full_name": "Live RAG Verifier"},
            )
            assert reg.status_code == 201, reg.text

            login = client.post(
                f"{api_base}/auth/login",
                json={"email": email, "password": password},
            )
            assert login.status_code == 200, login.text
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

            models_resp = client.get(f"{api_base}/llm/models", headers=headers)
            assert models_resp.status_code == 200
            models_data = models_resp.json()
            assert [m["provider"] for m in models_data] == ["groq", "gemini"]
            assert all(m["configured"] for m in models_data)

            col = client.post(
                f"{api_base}/collections",
                headers=headers,
                json={"name": f"Live RAG {suffix}", "description": "Live provider check"},
            )
            assert col.status_code == 201, col.text
            collection_id = col.json()["id"]

            up = client.post(
                f"{api_base}/collections/{collection_id}/documents",
                headers=headers,
                files=[
                    ("files", ("adigo_facts.pdf", pdf_bytes, "application/pdf")),
                    ("files", ("reranker_notes.md", md_bytes, "text/markdown")),
                ],
            )
            assert up.status_code == 202, up.text
            accepted_ids = [item["id"] for item in up.json()["accepted"]]
            assert len(accepted_ids) == 2

            for doc_id in accepted_ids:
                for _ in range(90):
                    doc_status = client.get(
                        f"{api_base}/documents/{doc_id}", headers=headers
                    ).json()["status"]
                    if doc_status == "completed":
                        break
                    assert doc_status != "failed"
                    time.sleep(0.5)
                else:
                    pytest.fail("Timed out waiting for document ingestion")

            # 1. Groq default conversation + exact keyword/factual question + Phase 5 SSE stages
            conv = client.post(
                f"{api_base}/collections/{collection_id}/conversations",
                headers=headers,
                json={},
            )
            assert conv.status_code == 201
            conv_data = conv.json()
            assert conv_data["provider"] == "groq"
            assert conv_data["model"] == "openai/gpt-oss-120b"
            conv_id = conv_data["id"]

            groq_stream = client.post(
                f"{api_base}/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={
                    "content": (
                        "What triggers ADIGO_ERR_7714 and which embedding dimensions are used?"
                    ),
                    "client_message_id": f"live-groq-{suffix}",
                },
            )
            assert groq_stream.status_code == 200
            groq_frames = _parse_sse(groq_stream.text)
            assert groq_frames[-1][0] == "done", groq_frames
            groq_stages = [p["stage"] for name, p in groq_frames if name == "status"]
            if "planning" in groq_stages:
                assert {"grading_evidence", "verifying_answer"} <= set(groq_stages)
            else:
                assert "understanding_question" in groq_stages
            assert "searching_documents" in groq_stages
            assert "fusing_results" in groq_stages
            assert "diversifying_results" in groq_stages
            assert "reranking_evidence" not in groq_stages
            assert "generating_answer" in groq_stages
            groq_done = groq_frames[-1][1]
            assert groq_done["provider"] == "groq"
            assert groq_done["model"] == "openai/gpt-oss-120b"
            groq_text = str(groq_done["content"]).lower()
            assert "384" in groq_text or "duplicate" in groq_text
            groq_citations = groq_done["citations"]
            assert isinstance(groq_citations, list) and len(groq_citations) >= 1

            # 1b. Follow-up question preserves original wording in API messages
            followup_q = "Why is that error returned?"
            fu_stream = client.post(
                f"{api_base}/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={
                    "content": followup_q,
                    "client_message_id": f"live-followup-{suffix}",
                },
            )
            assert fu_stream.status_code == 200
            fu_frames = _parse_sse(fu_stream.text)
            assert fu_frames[-1][0] == "done", fu_frames

            # 2. Switch conversation to Gemini + comparative multi-doc question
            patch_resp = client.patch(
                f"{api_base}/conversations/{conv_id}",
                headers=headers,
                json={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
            )
            assert patch_resp.status_code == 200

            gemini_stream = client.post(
                f"{api_base}/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={
                    "content": (
                        "Compare what ADIGO stores in MongoDB versus which local reranker "
                        "model it runs."
                    ),
                    "client_message_id": f"live-gemini-{suffix}",
                },
            )
            assert gemini_stream.status_code == 200
            gemini_frames = _parse_sse(gemini_stream.text)
            assert gemini_frames[-1][0] == "done", gemini_frames
            gemini_done = gemini_frames[-1][1]
            assert gemini_done["provider"] == "gemini"
            assert gemini_done["model"] == "gemini-3.5-flash-lite"
            gemini_lower = str(gemini_done["content"]).lower()
            assert "mongodb" in gemini_lower or "minilm" in gemini_lower or "xenova" in gemini_lower
            gemini_citations = gemini_done["citations"]
            assert isinstance(gemini_citations, list) and len(gemini_citations) >= 1

            # 3. Selected-document filter restricts retrieval solely to the selected doc
            filter_patch = client.patch(
                f"{api_base}/conversations/{conv_id}",
                headers=headers,
                json={"selected_document_ids": [accepted_ids[1]]},
            )
            assert filter_patch.status_code == 200
            filtered_stream = client.post(
                f"{api_base}/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={
                    "content": "Which cross-encoder reranker model is configured for optional use?",
                    "client_message_id": f"live-filter-{suffix}",
                },
            )
            assert filtered_stream.status_code == 200
            filtered_frames = _parse_sse(filtered_stream.text)
            assert filtered_frames[-1][0] == "done"
            filtered_cits = filtered_frames[-1][1]["citations"]
            assert isinstance(filtered_cits, list)
            assert all(c["document_id"] == accepted_ids[1] for c in filtered_cits)

            # Clear document filter for unsupported check
            client.patch(
                f"{api_base}/conversations/{conv_id}",
                headers=headers,
                json={"selected_document_ids": []},
            )

            # 4. Unsupported question -> safe handling
            unsupp_stream = client.post(
                f"{api_base}/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={
                    "content": "What was the weather in Tokyo in 1995?",
                    "client_message_id": f"live-unsupp-{suffix}",
                },
            )
            assert unsupp_stream.status_code == 200
            unsupp_frames = _parse_sse(unsupp_stream.text)
            assert unsupp_frames[-1][0] == "done"

            # 5. Cross-user isolation: secondary user gets 404 on collection/conversation
            client.post(
                f"{api_base}/auth/register",
                json={"email": other_email, "password": password, "full_name": "Other User"},
            )
            other_login = client.post(
                f"{api_base}/auth/login",
                json={"email": other_email, "password": password},
            )
            assert other_login.status_code == 200
            other_headers = {"Authorization": f"Bearer {other_login.json()['access_token']}"}
            other_col_resp = client.get(
                f"{api_base}/collections/{collection_id}", headers=other_headers
            )
            assert other_col_resp.status_code == 404
            assert (
                client.post(
                    f"{api_base}/conversations/{conv_id}/messages/stream",
                    headers=other_headers,
                    json={"content": "Steal secrets", "client_message_id": f"steal-{suffix}"},
                ).status_code
                == 404
            )

            # 6. Verify persisted messages kept distinct provider/model & original follow-up wording
            msgs = client.get(
                f"{api_base}/conversations/{conv_id}/messages", headers=headers
            ).json()["items"]
            assert msgs[1]["provider"] == "groq"
            assert msgs[1]["model"] == "openai/gpt-oss-120b"
            assert msgs[2]["content"] == followup_q
            assert msgs[5]["provider"] == "gemini"
            assert msgs[5]["model"] == "gemini-3.5-flash-lite"
        finally:
            if collection_id and headers:
                client.delete(f"{api_base}/collections/{collection_id}", headers=headers)
