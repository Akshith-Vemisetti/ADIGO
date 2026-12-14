"""Authentication, refresh rotation, and user profile tests."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from httpx import AsyncClient
from pydantic import ValidationError

from app.core.config import Settings
from app.core.security import create_refresh_token, hash_token
from tests.fakes import InMemoryDatabase


async def register_and_login(
    client: AsyncClient,
    *,
    email: str = "ada@example.com",
    password: str = "correct-horse-battery",
    full_name: str = "Ada Lovelace",
) -> dict[str, object]:
    """Helper to register a user and log in."""
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": full_name},
    )
    assert reg_res.status_code == 201

    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_res.status_code == 200
    return login_res.json()  # type: ignore[no-any-return]


class TestAuthFlows:
    """Tests for registration, login, /me, refresh rotation, and logout."""

    async def test_register_hashes_password_and_excludes_hash_from_response(
        self, client: AsyncClient, memory_db: InMemoryDatabase
    ) -> None:
        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "Ada@Example.com",
                "password": "my-secure-passphrase",
                "full_name": "  Ada Lovelace  ",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["email"] == "Ada@example.com"
        assert data["full_name"] == "Ada Lovelace"
        assert "password_hash" not in data
        assert "password" not in data

        stored_user = await memory_db["users"].find_one({"email_normalized": "ada@example.com"})
        assert stored_user is not None
        assert stored_user["password_hash"] != "my-secure-passphrase"
        assert stored_user["password_hash"].startswith("$argon2")

    async def test_register_rejects_duplicate_normalized_email(self, client: AsyncClient) -> None:
        first = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "User@Example.com",
                "password": "strongpassword1",
                "full_name": "First User",
            },
        )
        assert first.status_code == 201

        second = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "user@example.com",
                "password": "strongpassword2",
                "full_name": "Second User",
            },
        )
        assert second.status_code == 409
        assert second.json()["error"]["code"] == "EMAIL_ALREADY_REGISTERED"

    async def test_login_issues_access_token_and_httponly_refresh_cookie(
        self, client: AsyncClient, memory_db: InMemoryDatabase, test_settings: Settings
    ) -> None:
        login_res = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "ada@example.com",
                "password": "correct-horse-battery",
                "full_name": "Ada Lovelace",
            },
        )
        assert login_res.status_code == 201

        res = await client.post(
            "/api/v1/auth/login",
            json={"email": "ada@example.com", "password": "correct-horse-battery"},
        )
        assert res.status_code == 200
        login_data = res.json()
        assert "access_token" in login_data
        assert login_data["token_type"] == "bearer"
        assert "password_hash" not in login_data["user"]

        set_cookie_header = res.headers.get("set-cookie", "")
        assert f"{test_settings.REFRESH_COOKIE_NAME}=" in set_cookie_header
        assert "HttpOnly" in set_cookie_header
        assert "SameSite=lax" in set_cookie_header
        assert "Path=/api/v1/auth" in set_cookie_header
        assert "Domain=" not in set_cookie_header
        assert "; Secure" not in set_cookie_header
        assert "Max-Age=604800" in set_cookie_header

        cookie_token = client.cookies.get(test_settings.REFRESH_COOKIE_NAME)
        assert cookie_token is not None

        # Verify raw refresh token is NEVER persisted in MongoDB
        sessions = await memory_db["refresh_sessions"].find({}).to_list()
        assert len(sessions) == 1
        assert sessions[0]["token_hash"] != cookie_token
        assert sessions[0]["token_hash"] == hash_token(cookie_token)

    async def test_invalid_login_returns_generic_error(self, client: AsyncClient) -> None:
        await client.post(
            "/api/v1/auth/register",
            json={
                "email": "ada@example.com",
                "password": "correct-password",
                "full_name": "Ada Lovelace",
            },
        )

        wrong_pw = await client.post(
            "/api/v1/auth/login",
            json={"email": "ada@example.com", "password": "wrong-password"},
        )
        unknown_email = await client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong-password"},
        )

        assert wrong_pw.status_code == 401
        assert unknown_email.status_code == 401
        assert wrong_pw.json()["error"]["code"] == "INVALID_CREDENTIALS"
        assert unknown_email.json()["error"]["code"] == "INVALID_CREDENTIALS"
        assert wrong_pw.json()["error"]["message"] == unknown_email.json()["error"]["message"]

    async def test_me_requires_valid_access_token_and_rejects_refresh_token(
        self, client: AsyncClient, test_settings: Settings
    ) -> None:
        missing = await client.get("/api/v1/auth/me")
        assert missing.status_code == 401

        login_data = await register_and_login(client)
        access_token = str(login_data["access_token"])

        ok_res = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["email"] == "ada@example.com"
        assert "password_hash" not in ok_res.json()

        # Refresh token must NOT be accepted as an access token
        refresh_cookie = client.cookies.get(test_settings.REFRESH_COOKIE_NAME)
        assert refresh_cookie is not None
        refresh_as_bearer = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {refresh_cookie}"},
        )
        assert refresh_as_bearer.status_code == 401
        assert refresh_as_bearer.json()["error"]["code"] == "INVALID_ACCESS_TOKEN"

        # Expired access token must be rejected
        assert test_settings.JWT_SECRET_KEY is not None
        expired_token = jwt.encode(
            {
                "sub": ok_res.json()["id"],
                "type": "access",
                "iat": int((datetime.now(UTC) - timedelta(minutes=30)).timestamp()),
                "exp": int((datetime.now(UTC) - timedelta(minutes=5)).timestamp()),
                "jti": "expired-jti",
            },
            test_settings.JWT_SECRET_KEY.get_secret_value(),
            algorithm=test_settings.JWT_ALGORITHM,
        )
        expired_res = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        assert expired_res.status_code == 401
        assert expired_res.json()["error"]["code"] == "ACCESS_TOKEN_EXPIRED"

    async def test_update_me_updates_only_full_name(self, client: AsyncClient) -> None:
        login_data = await register_and_login(client)
        token = str(login_data["access_token"])

        patch_res = await client.patch(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
            json={"full_name": "  Countess Ada  "},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["full_name"] == "Countess Ada"

    async def test_refresh_rotates_token_and_detects_old_token_reuse(
        self, client: AsyncClient, memory_db: InMemoryDatabase, test_settings: Settings
    ) -> None:
        await register_and_login(client)
        old_refresh = client.cookies.get(test_settings.REFRESH_COOKIE_NAME)
        assert old_refresh is not None

        refresh_res = await client.post(
            "/api/v1/auth/refresh",
            headers={"Origin": "http://localhost:5173"},
        )
        assert refresh_res.status_code == 200
        new_refresh = client.cookies.get(test_settings.REFRESH_COOKIE_NAME)
        assert new_refresh is not None
        assert new_refresh != old_refresh

        # Attempt to reuse the already-rotated old refresh token
        client.cookies.set(test_settings.REFRESH_COOKIE_NAME, old_refresh)
        reuse_res = await client.post(
            "/api/v1/auth/refresh",
            headers={"Origin": "http://localhost:5173"},
        )
        assert reuse_res.status_code == 401
        assert reuse_res.json()["error"]["code"] == "INVALID_REFRESH_TOKEN"

        # Entire family should now be revoked, so even the newer rotated token fails
        client.cookies.set(test_settings.REFRESH_COOKIE_NAME, new_refresh)
        family_revoked_res = await client.post(
            "/api/v1/auth/refresh",
            headers={"Origin": "http://localhost:5173"},
        )
        assert family_revoked_res.status_code == 401

        sessions = await memory_db["refresh_sessions"].find({}).to_list()
        assert all(session["revoked_at"] is not None for session in sessions)

    async def test_logout_revokes_session_and_is_idempotent(
        self, client: AsyncClient, test_settings: Settings
    ) -> None:
        await register_and_login(client)
        old_cookie = client.cookies.get(test_settings.REFRESH_COOKIE_NAME)
        assert old_cookie is not None

        logout_res = await client.post(
            "/api/v1/auth/logout",
            headers={"Origin": "http://localhost:5173"},
        )
        assert logout_res.status_code == 200
        logout_cookie = logout_res.headers.get("set-cookie", "")
        assert f"{test_settings.REFRESH_COOKIE_NAME}=" in logout_cookie
        assert "Max-Age=0" in logout_cookie
        assert "Path=/api/v1/auth" in logout_cookie

        # Idempotent second logout
        second_logout = await client.post(
            "/api/v1/auth/logout",
            headers={"Origin": "http://localhost:5173"},
        )
        assert second_logout.status_code == 200

        # Replay of logged-out cookie fails refresh
        client.cookies.set(test_settings.REFRESH_COOKIE_NAME, old_cookie)
        refresh_after_logout = await client.post(
            "/api/v1/auth/refresh",
            headers={"Origin": "http://localhost:5173"},
        )
        assert refresh_after_logout.status_code == 401

    async def test_logout_all_revokes_all_active_sessions(
        self, client: AsyncClient, memory_db: InMemoryDatabase, test_settings: Settings
    ) -> None:
        login_one = await register_and_login(client)
        # Second login creates another session family for the same user
        login_two_res = await client.post(
            "/api/v1/auth/login",
            json={"email": "ada@example.com", "password": "correct-horse-battery"},
        )
        assert login_two_res.status_code == 200
        token = str(login_one["access_token"])

        logout_all_res = await client.post(
            "/api/v1/auth/logout-all",
            headers={
                "Authorization": f"Bearer {token}",
                "Origin": "http://localhost:5173",
            },
        )
        assert logout_all_res.status_code == 200
        assert logout_all_res.json()["revoked_sessions"] == 2

        sessions = await memory_db["refresh_sessions"].find({}).to_list()
        assert all(session["revoked_at"] is not None for session in sessions)

    async def test_untrusted_origin_rejected_for_cookie_refresh(self, client: AsyncClient) -> None:
        await register_and_login(client)
        res = await client.post(
            "/api/v1/auth/refresh",
            headers={"Origin": "https://evil.example.com"},
        )
        assert res.status_code == 403
        assert res.json()["error"]["code"] == "UNTRUSTED_ORIGIN"

    def test_production_rejects_placeholder_jwt_secret_and_insecure_cookie(self) -> None:
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                APP_ENV="production",
                MONGODB_URL="mongodb://localhost:27017",
                MONGODB_DATABASE="adigo",
                QDRANT_URL="http://localhost:6333",
                REDIS_URL="redis://localhost:6379/0",
                JWT_SECRET_KEY="dev-only-insecure-secret-change-in-production-32bytes",
            )

        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                APP_ENV="production",
                MONGODB_URL="mongodb://localhost:27017",
                MONGODB_DATABASE="adigo",
                QDRANT_URL="http://localhost:6333",
                REDIS_URL="redis://localhost:6379/0",
                JWT_SECRET_KEY="x" * 40,
                COOKIE_SECURE=False,
            )

        prod_settings = Settings(
            _env_file=None,
            APP_ENV="production",
            MONGODB_URL="mongodb://localhost:27017",
            MONGODB_DATABASE="adigo",
            QDRANT_URL="http://localhost:6333",
            REDIS_URL="redis://localhost:6379/0",
            JWT_SECRET_KEY="x" * 40,
        )
        assert prod_settings.COOKIE_SECURE is True

    def test_create_refresh_token_roundtrip(self, test_settings: Settings) -> None:
        token, expires_at = create_refresh_token("user-1", "fam-1", test_settings)
        assert token
        assert expires_at > datetime.now(UTC)
