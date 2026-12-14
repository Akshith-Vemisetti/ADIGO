"""Liveness and readiness health check endpoints."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.core.config import Settings
from app.db.mongodb import MongoDBManager
from app.db.qdrant import QdrantManager
from app.db.redis import RedisManager

router = APIRouter(prefix="/health", tags=["Health"])

ServiceState = Literal["connected", "unavailable"]


class LivenessResponse(BaseModel):
    """Liveness endpoint response schema."""

    status: Literal["ok"]
    service: str


class DependencyStatuses(BaseModel):
    """Individual dependency readiness statuses."""

    mongodb: ServiceState
    qdrant: ServiceState
    redis: ServiceState


class ReadinessResponse(BaseModel):
    """Readiness endpoint response schema."""

    status: Literal["ready", "degraded"]
    services: DependencyStatuses


async def _check_with_timeout(coro: object, timeout_seconds: float) -> bool:
    """Run a dependency ping coroutine bounded by a timeout."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)  # type: ignore[arg-type]
    except Exception:
        return False


@router.get(
    "/live",
    response_model=LivenessResponse,
    status_code=status.HTTP_200_OK,
    summary="Process liveness probe",
)
async def liveness_check(request: Request) -> LivenessResponse:
    """Confirm that the FastAPI application process is alive."""
    settings: Settings = request.app.state.settings
    return LivenessResponse(status="ok", service=settings.service_display_name)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={
        status.HTTP_200_OK: {"description": "All required dependencies are connected."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ReadinessResponse,
            "description": "One or more required dependencies are unavailable.",
        },
    },
    summary="Dependency readiness probe",
)
async def readiness_check(request: Request) -> JSONResponse:
    """Check connectivity to MongoDB, Qdrant, and Redis."""
    settings: Settings = request.app.state.settings
    mongodb: MongoDBManager = request.app.state.mongodb
    qdrant: QdrantManager = request.app.state.qdrant
    redis: RedisManager = request.app.state.redis

    timeout = settings.HEALTH_CHECK_TIMEOUT_SECONDS
    mongo_ok, qdrant_ok, redis_ok = await asyncio.gather(
        _check_with_timeout(mongodb.ping(), timeout),
        _check_with_timeout(qdrant.ping(), timeout),
        _check_with_timeout(redis.ping(), timeout),
    )

    all_ready = mongo_ok and qdrant_ok and redis_ok
    payload = ReadinessResponse(
        status="ready" if all_ready else "degraded",
        services=DependencyStatuses(
            mongodb="connected" if mongo_ok else "unavailable",
            qdrant="connected" if qdrant_ok else "unavailable",
            redis="connected" if redis_ok else "unavailable",
        ),
    )

    http_status = status.HTTP_200_OK if all_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_status, content=payload.model_dump())
