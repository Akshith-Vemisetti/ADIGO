"""Tests for health checks, configuration, request ID middleware, and error handling."""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import create_app


class TestHealthEndpoints:
    """Tests for /api/v1/health/live and /api/v1/health/ready."""

    async def test_liveness_returns_ok(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/health/live")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "service": "ADIGO API",
        }

    async def test_readiness_returns_ready_when_all_services_connected(
        self, client: AsyncClient
    ) -> None:
        response = await client.get("/api/v1/health/ready")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ready",
            "services": {
                "mongodb": "connected",
                "qdrant": "connected",
                "redis": "connected",
            },
        }

    async def test_readiness_returns_503_when_qdrant_unavailable(
        self, app_instance: FastAPI, client: AsyncClient
    ) -> None:
        app_instance.state.qdrant.ping.return_value = False

        response = await client.get("/api/v1/health/ready")
        assert response.status_code == 503
        assert response.json() == {
            "status": "degraded",
            "services": {
                "mongodb": "connected",
                "qdrant": "unavailable",
                "redis": "connected",
            },
        }

    async def test_readiness_handles_dependency_exception_without_leaking_details(
        self, app_instance: FastAPI, client: AsyncClient
    ) -> None:
        app_instance.state.mongodb.ping.side_effect = ConnectionError(
            "secret://user:pass@internal-mongo:27017"
        )
        app_instance.state.redis.ping.return_value = False

        response = await client.get("/api/v1/health/ready")
        assert response.status_code == 503
        body = response.json()
        assert body == {
            "status": "degraded",
            "services": {
                "mongodb": "unavailable",
                "qdrant": "connected",
                "redis": "unavailable",
            },
        }
        assert "secret://" not in response.text
        assert "internal-mongo" not in response.text


class TestMiddlewareAndErrors:
    """Tests for X-Request-ID header propagation and safe error responses."""

    async def test_request_id_header_is_generated(self, client: AsyncClient) -> None:
        response = await client.get("/api/v1/health/live")
        assert response.status_code == 200
        request_id = response.headers.get("X-Request-ID")
        assert request_id is not None
        assert len(request_id) >= 8

    async def test_valid_incoming_request_id_is_preserved(self, client: AsyncClient) -> None:
        response = await client.get(
            "/api/v1/health/live",
            headers={"X-Request-ID": "trace-abc-123"},
        )
        assert response.status_code == 200
        assert response.headers.get("X-Request-ID") == "trace-abc-123"

    async def test_unsafe_incoming_request_id_is_replaced(self, client: AsyncClient) -> None:
        response = await client.get(
            "/api/v1/health/live",
            headers={"X-Request-ID": "bad\nvalue;script"},
        )
        assert response.status_code == 200
        request_id = response.headers.get("X-Request-ID")
        assert request_id is not None
        assert request_id != "bad\nvalue;script"

    async def test_unhandled_exception_returns_safe_envelope(self, test_settings: Settings) -> None:
        app = create_app(settings_override=test_settings)

        @app.get("/api/v1/boom")
        async def boom() -> None:
            raise RuntimeError("sensitive internal trace details")

        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
            response = await async_client.get(
                "/api/v1/boom",
                headers={"X-Request-ID": "req-err-01"},
            )

        assert response.status_code == 500
        assert response.headers.get("X-Request-ID") == "req-err-01"
        assert response.json() == {
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred.",
                "request_id": "req-err-01",
            }
        }
        assert "sensitive internal trace details" not in response.text


class TestConfiguration:
    """Tests for Settings validation and environment defaults."""

    def test_development_defaults_populate_connection_urls(self) -> None:
        settings = Settings(_env_file=None, APP_ENV="development")
        assert settings.MONGODB_URL == "mongodb://localhost:27017"
        assert settings.MONGODB_DATABASE == "adigo"
        assert settings.QDRANT_URL == "http://localhost:6333"
        assert settings.REDIS_URL == "redis://localhost:6379/0"
        assert settings.DEBUG is True

    def test_production_requires_explicit_database_settings(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None, APP_ENV="production")
        assert "Missing required configuration" in str(exc_info.value)

    def test_cors_origins_parses_json_and_csv(self) -> None:
        json_settings = Settings(
            _env_file=None,
            APP_ENV="development",
            CORS_ORIGINS='["http://localhost:5173/", "https://app.adigo.dev"]',
        )
        assert json_settings.CORS_ORIGINS == [
            "http://localhost:5173",
            "https://app.adigo.dev",
        ]

        csv_settings = Settings(
            _env_file=None,
            APP_ENV="development",
            CORS_ORIGINS="http://localhost:5173, http://localhost:3000",
        )
        assert csv_settings.CORS_ORIGINS == [
            "http://localhost:5173",
            "http://localhost:3000",
        ]

    def test_invalid_database_scheme_fails_validation(self) -> None:
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                APP_ENV="development",
                MONGODB_URL="postgresql://localhost:5432/db",
            )
