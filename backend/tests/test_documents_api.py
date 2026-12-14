"""Tests for document upload, deduplication, listing, reprocess, deletion, and isolation."""

from unittest.mock import AsyncMock

from fastapi import FastAPI
from httpx import AsyncClient

from tests.test_collections import _auth_headers


async def _create_collection(client: AsyncClient, headers: dict[str, str], name: str) -> str:
    res = await client.post("/api/v1/collections", headers=headers, json={"name": name})
    assert res.status_code == 201
    return str(res.json()["id"])


class TestDocumentsAPI:
    """API tests for /api/v1/collections/{id}/documents and /api/v1/documents/{id}."""

    async def test_mixed_batch_upload_handles_valid_invalid_and_duplicate_files(
        self,
        client: AsyncClient,
        app_instance: FastAPI,
        mock_ingestion_queue: AsyncMock,
    ) -> None:
        headers = await _auth_headers(client, "uploader@example.com", "Uploader")
        col_id = await _create_collection(client, headers, "Upload Workspace")

        res = await client.post(
            f"/api/v1/collections/{col_id}/documents",
            headers=headers,
            files=[
                ("files", ("notes.md", b"# Heading\n\nValid markdown content.", "text/markdown")),
                ("files", ("malware.exe", b"MZ\x90\x00", "application/octet-stream")),
                ("files", ("empty.txt", b"", "text/plain")),
            ],
        )
        assert res.status_code == 202
        body = res.json()
        assert len(body["accepted"]) == 1
        assert len(body["rejected"]) == 2
        doc = body["accepted"][0]
        assert doc["original_filename"] == "notes.md"
        assert doc["status"] == "queued"
        assert "storage_key" not in doc
        assert "safe_storage_name" not in doc
        mock_ingestion_queue.enqueue_ingestion.assert_awaited_once()

        # Collection document_count incremented ONLY for accepted document
        col_res = await client.get(f"/api/v1/collections/{col_id}", headers=headers)
        assert col_res.json()["document_count"] == 1

        # Duplicate upload into the SAME collection is rejected with DUPLICATE_DOCUMENT
        dup_res = await client.post(
            f"/api/v1/collections/{col_id}/documents",
            headers=headers,
            files=[
                ("files", ("copy.md", b"# Heading\n\nValid markdown content.", "text/markdown")),
            ],
        )
        assert dup_res.status_code == 202
        assert len(dup_res.json()["accepted"]) == 0
        assert dup_res.json()["rejected"][0]["code"] == "DUPLICATE_DOCUMENT"
        assert dup_res.json()["rejected"][0]["existing_document_id"] == doc["id"]

        # Same file CAN be uploaded into a DIFFERENT collection owned by the same user
        col_2 = await _create_collection(client, headers, "Second Workspace")
        other_col_res = await client.post(
            f"/api/v1/collections/{col_2}/documents",
            headers=headers,
            files=[
                ("files", ("notes.md", b"# Heading\n\nValid markdown content.", "text/markdown")),
            ],
        )
        assert other_col_res.status_code == 202
        assert len(other_col_res.json()["accepted"]) == 1

        # Verify file exists on disk via internal storage key
        stored_docs = (
            await app_instance.state.mongodb.get_database()["documents"].find({}).to_list()
        )
        assert len(stored_docs) == 2
        assert await app_instance.state.storage.exists(stored_docs[0]["storage_key"])

    async def test_user_isolation_across_documents(self, client: AsyncClient) -> None:
        alice_headers = await _auth_headers(client, "alice_docs@example.com", "Alice")
        bob_headers = await _auth_headers(client, "bob_docs@example.com", "Bob")

        alice_col = await _create_collection(client, alice_headers, "Alice Docs")
        up = await client.post(
            f"/api/v1/collections/{alice_col}/documents",
            headers=alice_headers,
            files=[("files", ("secret.txt", b"Confidential research notes.", "text/plain"))],
        )
        assert up.status_code == 202
        doc_id = up.json()["accepted"][0]["id"]

        # Bob cannot upload to, list, inspect, reprocess, or delete Alice's collection/document
        assert (
            await client.post(
                f"/api/v1/collections/{alice_col}/documents",
                headers=bob_headers,
                files=[("files", ("x.txt", b"intrusion", "text/plain"))],
            )
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/collections/{alice_col}/documents", headers=bob_headers)
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/documents/{doc_id}", headers=bob_headers)
        ).status_code == 404
        assert (
            await client.post(f"/api/v1/documents/{doc_id}/reprocess", headers=bob_headers)
        ).status_code == 404
        assert (
            await client.delete(f"/api/v1/documents/{doc_id}", headers=bob_headers)
        ).status_code == 404

    async def test_reprocess_and_delete_document_and_collection_cascade(
        self,
        client: AsyncClient,
        app_instance: FastAPI,
        mock_qdrant_client: AsyncMock,
    ) -> None:
        headers = await _auth_headers(client, "lifecycle@example.com", "Lifecycle")
        col_id = await _create_collection(client, headers, "Lifecycle Corpus")

        up = await client.post(
            f"/api/v1/collections/{col_id}/documents",
            headers=headers,
            files=[
                ("files", ("doc1.txt", b"Document one content.", "text/plain")),
                ("files", ("doc2.txt", b"Document two content.", "text/plain")),
            ],
        )
        assert up.status_code == 202
        doc1 = up.json()["accepted"][0]
        doc2 = up.json()["accepted"][1]

        # Queued document rejects duplicate reprocess
        busy_reprocess = await client.post(
            f"/api/v1/documents/{doc1['id']}/reprocess", headers=headers
        )
        assert busy_reprocess.status_code == 409
        assert busy_reprocess.json()["error"]["code"] == "DOCUMENT_ALREADY_PROCESSING"

        # Simulate completed doc1 -> reprocess succeeds and cleans Qdrant vectors
        db = app_instance.state.mongodb.get_database()
        from bson import ObjectId

        await db["documents"].update_one(
            {"_id": ObjectId(doc1["id"])},
            {"$set": {"status": "completed", "chunk_count": 3, "page_count": 1}},
        )

        reprocess_res = await client.post(
            f"/api/v1/documents/{doc1['id']}/reprocess", headers=headers
        )
        assert reprocess_res.status_code == 202
        assert reprocess_res.json()["document"]["status"] == "queued"
        assert reprocess_res.json()["document"]["chunk_count"] == 0
        mock_qdrant_client.delete.assert_awaited()

        # Delete doc1 -> removes vectors, file, jobs, doc, decrements collection count to 1
        doc1_record = await db["documents"].find_one({"_id": ObjectId(doc1["id"])})
        assert doc1_record is not None
        doc1_key = doc1_record["storage_key"]

        del_res = await client.delete(f"/api/v1/documents/{doc1['id']}", headers=headers)
        assert del_res.status_code == 204
        assert not await app_instance.state.storage.exists(doc1_key)
        assert (
            await client.get(f"/api/v1/documents/{doc1['id']}", headers=headers)
        ).status_code == 404

        col_after_doc_del = await client.get(f"/api/v1/collections/{col_id}", headers=headers)
        assert col_after_doc_del.json()["document_count"] == 1

        # Deleting the collection cascades to doc2's vectors, file, jobs, and record
        doc2_record = await db["documents"].find_one({"_id": ObjectId(doc2["id"])})
        assert doc2_record is not None
        doc2_key = doc2_record["storage_key"]

        col_del = await client.delete(f"/api/v1/collections/{col_id}", headers=headers)
        assert col_del.status_code == 204
        assert not await app_instance.state.storage.exists(doc2_key)
        assert await db["documents"].count_documents({"collection_id": col_id}) == 0
        assert await db["ingestion_jobs"].count_documents({"collection_id": col_id}) == 0
