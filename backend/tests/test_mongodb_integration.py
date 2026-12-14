"""Real MongoDB integration tests (runs when local MongoDB is reachable)."""

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.db.mongodb import MongoDBManager
from app.main import create_app


async def _connect_test_db() -> tuple[MongoDBManager, str] | None:
    db_name = f"adigo_test_{uuid.uuid4().hex[:8]}"
    manager = MongoDBManager("mongodb://localhost:27017", db_name, timeout_seconds=1.5)
    await manager.connect()
    if not await manager.ping():
        await manager.close()
        return None
    await manager.ensure_indexes()
    return manager, db_name


class TestMongoDBIntegration:
    """Verify indexes, auth flows, and tenant isolation against a real MongoDB instance."""

    async def test_end_to_end_auth_and_collections_with_real_mongodb(self) -> None:
        connected = await _connect_test_db()
        if connected is None:
            pytest.skip("Local MongoDB is not running on mongodb://localhost:27017")

        manager, db_name = connected
        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            MONGODB_URL="mongodb://localhost:27017",
            MONGODB_DATABASE=db_name,
            QDRANT_URL="http://localhost:6333",
            REDIS_URL="redis://localhost:6379/0",
            CORS_ORIGINS=["http://localhost:5173"],
            JWT_SECRET_KEY="integration-test-secret-key-at-least-32-bytes",
            COOKIE_SECURE=False,
        )
        app = create_app(settings_override=settings)
        app.state.mongodb = manager
        mock_qdrant_client = AsyncMock()
        mock_qdrant_client.collection_exists = AsyncMock(return_value=False)
        mock_qdrant = MagicMock()
        mock_qdrant.get_client = MagicMock(return_value=mock_qdrant_client)
        app.state.qdrant = mock_qdrant

        try:
            db = manager.get_database()
            user_indexes = await db["users"].index_information()
            session_indexes = await db["refresh_sessions"].index_information()
            col_indexes = await db["collections"].index_information()

            assert "uq_users_email_normalized" in user_indexes
            assert "uq_refresh_sessions_token_hash" in session_indexes
            assert "ttl_refresh_sessions_expires_at" in session_indexes
            assert "idx_collections_user_updated" in col_indexes

            transport = ASGITransport(app=app, raise_app_exceptions=False)
            async with AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. Register user 1 & login
                r1 = await client.post(
                    "/api/v1/auth/register",
                    json={
                        "email": "User1@Example.com",
                        "password": "password1234",
                        "full_name": "User One",
                    },
                )
                assert r1.status_code == 201

                l1 = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "user1@example.com", "password": "password1234"},
                )
                assert l1.status_code == 200
                token1 = l1.json()["access_token"]
                headers1 = {"Authorization": f"Bearer {token1}"}

                # 2. Access /me
                me = await client.get("/api/v1/auth/me", headers=headers1)
                assert me.status_code == 200
                assert me.json()["email"] == "User1@example.com"

                # 3. Refresh token rotation
                ref = await client.post(
                    "/api/v1/auth/refresh",
                    headers={"Origin": "http://localhost:5173"},
                )
                assert ref.status_code == 200
                token1_refreshed = ref.json()["access_token"]
                headers1 = {"Authorization": f"Bearer {token1_refreshed}"}

                # 4. Create, list, update, get collection
                c_res = await client.post(
                    "/api/v1/collections",
                    headers=headers1,
                    json={"name": "Real Mongo Corpus", "description": "Persisted in MongoDB"},
                )
                assert c_res.status_code == 201
                col_id = c_res.json()["id"]

                u_res = await client.patch(
                    f"/api/v1/collections/{col_id}",
                    headers=headers1,
                    json={"name": "Updated Mongo Corpus"},
                )
                assert u_res.status_code == 200
                assert u_res.json()["name"] == "Updated Mongo Corpus"

                # 5. Logout & login again
                out = await client.post(
                    "/api/v1/auth/logout",
                    headers={"Origin": "http://localhost:5173"},
                )
                assert out.status_code == 200

                l1_again = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "user1@example.com", "password": "password1234"},
                )
                assert l1_again.status_code == 200
                headers1_again = {"Authorization": f"Bearer {l1_again.json()['access_token']}"}

                # 6. Second user isolation check
                await client.post(
                    "/api/v1/auth/register",
                    json={
                        "email": "user2@example.com",
                        "password": "password1234",
                        "full_name": "User Two",
                    },
                )
                l2 = await client.post(
                    "/api/v1/auth/login",
                    json={"email": "user2@example.com", "password": "password1234"},
                )
                headers2 = {"Authorization": f"Bearer {l2.json()['access_token']}"}

                assert (
                    await client.get(f"/api/v1/collections/{col_id}", headers=headers2)
                ).status_code == 404

                # 7. Delete collection as owner
                assert (
                    await client.delete(f"/api/v1/collections/{col_id}", headers=headers1_again)
                ).status_code == 204
        finally:
            assert manager._client is not None
            await manager._client.drop_database(db_name)
            await manager.close()
