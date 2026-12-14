"""Structured logging configuration using structlog."""

import logging
import sys
from typing import Any

import structlog

from app.core.config import Settings

_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "authorization",
        "api_key",
        "qdrant_api_key",
        "token",
        "secret",
        "mongodb_url",
        "redis_url",
    }
)


def _redact_sensitive_fields(
    _: Any, __: str, event_dict: structlog.types.EventDict
) -> structlog.types.EventDict:
    """Redact known sensitive keys if passed to a structured log call."""
    for key in list(event_dict.keys()):
        lowered = key.lower()
        if lowered in _SENSITIVE_KEYS or any(
            marker in lowered for marker in ("password", "secret", "api_key", "authorization")
        ):
            event_dict[key] = "[REDACTED]"
    return event_dict


def configure_logging(settings: Settings) -> None:
    """Configure structlog and standard library logging for console or JSON output."""
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        _redact_sensitive_fields,
    ]

    renderer: structlog.types.Processor
    if settings.LOG_FORMAT == "json":
        shared_processors.append(structlog.processors.format_exc_info)
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    # Align uvicorn loggers with structured formatter while avoiding duplicate output
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(logger_name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True

    # Suppress uvicorn default access log so our RequestContextMiddleware emits structured logs
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        environment=settings.APP_ENV,
        service=settings.service_display_name,
    )
