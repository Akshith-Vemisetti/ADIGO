"""Knowledge collection CRUD and strict multi-tenant ownership tests."""

from httpx import AsyncClient

from tests.test_auth import register_and_login


async def _auth_headers(client: AsyncClient, email: str, full_name: str) -> dict[str, str]:
    data = await register_and_login(client, email=email, full_name=full_name)
    return {"Authorization": f"Bearer {data['access_token']}"}


class TestCollectionsAPI:
    """Tests for /api/v1/collections endpoints."""

    async def test_unauthenticated_requests_are_rejected(self, client: AsyncClient) -> None:
        list_res = await client.get("/api/v1/collections")
        create_res = await client.post("/api/v1/collections", json={"name": "Test"})
        assert list_res.status_code == 401
        assert create_res.status_code == 401

    async def test_create_list_get_update_delete_collection(self, client: AsyncClient) -> None:
        headers = await _auth_headers(client, "owner@example.com", "Owner User")

        create_res = await client.post(
            "/api/v1/collections",
            headers=headers,
            json={
                "name": "  LLM Alignment Papers  ",
                "description": "  RLHF and DPO benchmarks  ",
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        assert created["name"] == "LLM Alignment Papers"
        assert created["description"] == "RLHF and DPO benchmarks"
        assert created["document_count"] == 0
        collection_id = created["id"]

        list_res = await client.get("/api/v1/collections", headers=headers)
        assert list_res.status_code == 200
        list_body = list_res.json()
        assert len(list_body["items"]) == 1
        assert list_body["pagination"]["total"] == 1

        get_res = await client.get(f"/api/v1/collections/{collection_id}", headers=headers)
        assert get_res.status_code == 200
        assert get_res.json()["id"] == collection_id

        patch_res = await client.patch(
            f"/api/v1/collections/{collection_id}",
            headers=headers,
            json={"name": "Updated Alignment Papers"},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["name"] == "Updated Alignment Papers"
        assert patch_res.json()["description"] == "RLHF and DPO benchmarks"

        delete_res = await client.delete(f"/api/v1/collections/{collection_id}", headers=headers)
        assert delete_res.status_code == 204

        after_delete = await client.get(f"/api/v1/collections/{collection_id}", headers=headers)
        assert after_delete.status_code == 404
        assert after_delete.json()["error"]["code"] == "COLLECTION_NOT_FOUND"

    async def test_user_cannot_access_modify_or_delete_another_users_collection(
        self, client: AsyncClient
    ) -> None:
        user_a_headers = await _auth_headers(client, "alice@example.com", "Alice")
        user_b_headers = await _auth_headers(client, "bob@example.com", "Bob")

        created = await client.post(
            "/api/v1/collections",
            headers=user_a_headers,
            json={"name": "Alice Private Research", "description": "Confidential"},
        )
        assert created.status_code == 201
        alice_col_id = created.json()["id"]

        # Bob's list must not include Alice's collection
        bob_list = await client.get("/api/v1/collections", headers=user_b_headers)
        assert bob_list.status_code == 200
        assert bob_list.json()["items"] == []
        assert bob_list.json()["pagination"]["total"] == 0

        # Bob gets 404 (not 403, avoiding resource existence leak) for read/update/delete
        bob_get = await client.get(f"/api/v1/collections/{alice_col_id}", headers=user_b_headers)
        assert bob_get.status_code == 404
        assert bob_get.json()["error"]["code"] == "COLLECTION_NOT_FOUND"

        bob_patch = await client.patch(
            f"/api/v1/collections/{alice_col_id}",
            headers=user_b_headers,
            json={"name": "Hijacked"},
        )
        assert bob_patch.status_code == 404

        bob_delete = await client.delete(
            f"/api/v1/collections/{alice_col_id}", headers=user_b_headers
        )
        assert bob_delete.status_code == 404

        # Confirm Alice's collection is untouched
        alice_get = await client.get(f"/api/v1/collections/{alice_col_id}", headers=user_a_headers)
        assert alice_get.status_code == 200
        assert alice_get.json()["name"] == "Alice Private Research"

    async def test_validation_rejects_whitespace_name_and_empty_patch(
        self, client: AsyncClient
    ) -> None:
        headers = await _auth_headers(client, "validator@example.com", "Validator")

        blank_create = await client.post(
            "/api/v1/collections",
            headers=headers,
            json={"name": "   \t\n  "},
        )
        assert blank_create.status_code == 422
        assert blank_create.json()["error"]["code"] == "VALIDATION_ERROR"

        created = await client.post(
            "/api/v1/collections",
            headers=headers,
            json={"name": "Valid Name"},
        )
        col_id = created.json()["id"]

        empty_patch = await client.patch(
            f"/api/v1/collections/{col_id}",
            headers=headers,
            json={},
        )
        assert empty_patch.status_code == 422
        assert empty_patch.json()["error"]["code"] == "VALIDATION_ERROR"

    async def test_pagination_and_search(self, client: AsyncClient) -> None:
        headers = await _auth_headers(client, "pager@example.com", "Pager")
        for idx in range(5):
            res = await client.post(
                "/api/v1/collections",
                headers=headers,
                json={"name": f"Corpus {idx}" if idx < 4 else "Special RAG Corpus"},
            )
            assert res.status_code == 201

        page_1 = await client.get("/api/v1/collections?page=1&page_size=2", headers=headers)
        assert page_1.status_code == 200
        body_1 = page_1.json()
        assert len(body_1["items"]) == 2
        assert body_1["pagination"] == {
            "page": 1,
            "page_size": 2,
            "total": 5,
            "total_pages": 3,
            "has_next": True,
            "has_prev": False,
        }

        search_res = await client.get("/api/v1/collections?search=Special", headers=headers)
        assert search_res.status_code == 200
        assert len(search_res.json()["items"]) == 1
        assert search_res.json()["items"][0]["name"] == "Special RAG Corpus"
