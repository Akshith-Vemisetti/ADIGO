"""Request context, trace ID, and structured HTTP access logging middleware."""

import re
import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.metrics import record_http_request

REQUEST_ID_HEADER = "X-Request-ID"
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

logger = structlog.get_logger("app.http")


def _extract_or_generate_request_id(headers: list[tuple[bytes, bytes]]) -> str:
    """Use caller's X-Request-ID if safe, otherwise generate a new UUID hex."""
    for name, value in headers:
        if name.lower() == b"x-request-id":
            decoded = value.decode("latin-1").strip()
            if _SAFE_REQUEST_ID_RE.match(decoded):
                return decoded
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Pure ASGI middleware that binds request_id, times requests, and logs safely."""

    def __init__(self, app: ASGIApp, environment: str, service_name: str) -> None:
        self.app = app
        self.environment = environment
        self.service_name = service_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _extract_or_generate_request_id(scope.get("headers", []))
        scope.setdefault("state", {})["request_id"] = request_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            environment=self.environment,
            service=self.service_name,
            request_id=request_id,
        )

        start_time = time.perf_counter()
        status_code = 500
        method = scope.get("method", "UNKNOWN")
        path = scope.get("path", "")

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                headers = list(message.get("headers", []))
                has_header = any(k.lower() == b"x-request-id" for k, _ in headers)
                if not has_header:
                    headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            elapsed = time.perf_counter() - start_time
            duration_ms = round(elapsed * 1000, 2)
            route_obj = scope.get("route")
            route_template = getattr(route_obj, "path", None) or (
                path
                if path in {"/metrics", "/api/v1/health/live", "/api/v1/health/ready"}
                else "/unmatched"
            )
            record_http_request(method, str(route_template), status_code, elapsed)
            logger.info(
                "http_request",
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
            )
            structlog.contextvars.clear_contextvars()


class SecurityHeadersMiddleware:
    """Attach safe HTTP security headers to all responses."""

    def __init__(self, app: ASGIApp, *, enable_hsts: bool = False) -> None:
        self.app = app
        self.enable_hsts = enable_hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.extend(
                    [
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"strict-origin-when-cross-origin"),
                        (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                    ]
                )
                if self.enable_hsts:
                    headers.append(
                        (b"strict-transport-security", b"max-age=31536000; includeSubDomains")
                    )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)
