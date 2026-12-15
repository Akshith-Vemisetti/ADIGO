"""Opt-in live cloud LLM verification for Phase 4 grounded RAG (RUN_LIVE_LLM_TESTS=true)."""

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
    """Verify real Docker API + Qdrant + FastEmbed + Groq GPT-OSS 120B + Gemini 3.5 Flash-Lite."""
    api_base = os.getenv("ADIGO_LIVE_API_BASE", "http://localhost:8000/api/v1")
    suffix = uuid.uuid4().hex[:8]
    email = f"live.rag.{suffix}@example.com"
    password = "LiveRagVerifyPassword123"

    pdf_bytes = _make_text_pdf_bytes(
        [
            "ADIGO uses FastEmbed BAAI/bge-small-en-v1.5 with 384 dimensions and Cosine distance.",
            (
                "ADIGO persists chat conversations and user-owned knowledge "
                "collections inside MongoDB."
            ),
        ]
    )

    collection_id: str | None = None
    headers: dict[str, str] = {}
    with httpx.Client(timeout=90.0) as client:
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
                files=[("files", ("adigo_facts.pdf", pdf_bytes, "application/pdf"))],
            )
            assert up.status_code == 202, up.text
            doc_id = up.json()["accepted"][0]["id"]

            for _ in range(90):
                doc_status = client.get(f"{api_base}/documents/{doc_id}", headers=headers).json()[
                    "status"
                ]
                if doc_status == "completed":
                    break
                assert doc_status != "failed"
                time.sleep(0.5)
            else:
                pytest.fail("Timed out waiting for document ingestion")

            # 1. Groq default conversation + grounded question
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
                    "content": "Which embedding model and dimensions does ADIGO use?",
                    "client_message_id": f"live-groq-{suffix}",
                },
            )
            assert groq_stream.status_code == 200
            groq_frames = _parse_sse(groq_stream.text)
            assert groq_frames[-1][0] == "done", groq_frames
            groq_done = groq_frames[-1][1]
            assert groq_done["provider"] == "groq"
            assert groq_done["model"] == "openai/gpt-oss-120b"
            assert "384" in str(groq_done["content"])
            groq_citations = groq_done["citations"]
            assert isinstance(groq_citations, list) and len(groq_citations) >= 1

            # 2. Switch conversation to Gemini + grounded question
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
                    "content": "Where does ADIGO persist chat conversations?",
                    "client_message_id": f"live-gemini-{suffix}",
                },
            )
            assert gemini_stream.status_code == 200
            gemini_frames = _parse_sse(gemini_stream.text)
            assert gemini_frames[-1][0] == "done", gemini_frames
            gemini_done = gemini_frames[-1][1]
            assert gemini_done["provider"] == "gemini"
            assert gemini_done["model"] == "gemini-3.5-flash-lite"
            assert "mongodb" in str(gemini_done["content"]).lower()
            gemini_citations = gemini_done["citations"]
            assert isinstance(gemini_citations, list) and len(gemini_citations) >= 1

            # 3. Unsupported question -> insufficient evidence behavior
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

            # 4. Verify persisted messages kept distinct original provider/model metadata
            msgs = client.get(
                f"{api_base}/conversations/{conv_id}/messages", headers=headers
            ).json()["items"]
            assert msgs[1]["provider"] == "groq"
            assert msgs[1]["model"] == "openai/gpt-oss-120b"
            assert msgs[3]["provider"] == "gemini"
            assert msgs[3]["model"] == "gemini-3.5-flash-lite"
        finally:
            if collection_id and headers:
                client.delete(f"{api_base}/collections/{collection_id}", headers=headers)
