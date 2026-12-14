"""Request context, trace ID, and structured HTTP access logging middleware."""

import re
import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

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
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.info(
                "http_request",
                method=method,
                path=path,
                status_code=status_code,
                duration_ms=duration_ms,
            )
            structlog.contextvars.clear_contextvars()
