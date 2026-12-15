"""Conservative local load-test harness using mocked providers (no live LLM calls)."""

import asyncio
import json
import statistics
import time
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from httpx import ASGITransport, AsyncClient
from tests.fakes import InMemoryDatabase

from app.core.config import Settings
from app.main import create_app
from app.models.message import TokenUsage
from app.services.llm.base import LLMStreamChunk
from app.services.llm.groq_provider import GroqProvider


class _InMemoryRedis:
    """Minimal async Redis stub for offline load testing."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    async def get(self, key: str) -> Any:
        return self._store.get(key)

    async def set(self, key: str, value: Any, ex: int | None = None, nx: bool = False) -> bool:
        del ex
        if nx and key in self._store:
            return False
        self._store[key] = value
        return True

    async def incr(self, key: str) -> int:
        val = int(self._store.get(key, 0)) + 1
        self._store[key] = str(val)
        return val

    async def incrby(self, key: str, amount: int) -> int:
        val = int(self._store.get(key, 0)) + amount
        self._store[key] = str(val)
        return val

    async def expire(self, key: str, seconds: int) -> bool:
        del key, seconds
        return True

    async def ttl(self, key: str) -> int:
        del key
        return 60

    async def ping(self) -> bool:
        return True


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


async def _measure_concurrent(
    name: str, concurrency: int, total_requests: int, fn: Any
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def _one(i: int) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                ok = await fn(i)
                if not ok:
                    errors += 1
            except Exception:
                errors += 1
            finally:
                latencies.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(_one(i) for i in range(total_requests)))
    wall_s = max(0.001, time.perf_counter() - t_start)
    latencies.sort()
    return {
        "name": name,
        "requests": total_requests,
        "concurrency": concurrency,
        "rps": round(total_requests / wall_s, 1),
        "median_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_ms": round(_percentile(latencies, 95), 2),
        "error_rate": round(errors / max(1, total_requests), 4),
    }


async def run_load_test(concurrency: int = 6) -> list[dict[str, Any]]:
    settings = Settings(
        APP_ENV="test",
        GROQ_API_KEY="gsk_fake_load_test_key_0000000000000000",
        RATE_LIMIT_CHAT_USER_PER_MINUTE=500,
        RATE_LIMIT_CHAT_USER_PER_DAY=5000,
        RATE_LIMIT_API_IP_PER_MINUTE=5000,
        RATE_LIMIT_AUTH_IP_PER_MINUTE=500,
        RATE_LIMIT_UPLOAD_USER_PER_HOUR=500,
    )
    app = create_app(settings)
    fake_db = InMemoryDatabase()
    fake_redis = _InMemoryRedis()
    fake_qdrant = SimpleNamespace(
        query_points=AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id="c-1",
                        score=0.92,
                        vector={"dense": [0.25, 0.25, 0.25, 0.25]},
                        payload={
                            "chunk_id": "c-1",
                            "document_id": "doc-1",
                            "user_id": "",
                            "collection_id": "",
                            "source_name": "guide.md",
                            "file_type": "md",
                            "page_number": 1,
                            "section": None,
                            "chunk_index": 0,
                            "text": "Iris is located in Pune.",
                            "token_count": 6,
                        },
                    )
                ]
            )
        )
    )
    app.state.mongodb = SimpleNamespace(
        get_database=lambda: fake_db,
        ping=AsyncMock(return_value=True),
        ensure_indexes=AsyncMock(),
        close=AsyncMock(),
    )
    app.state.redis = SimpleNamespace(
        get_client=lambda: fake_redis,
        ping=AsyncMock(return_value=True),
        close=AsyncMock(),
    )
    app.state.qdrant = SimpleNamespace(
        get_client=lambda: fake_qdrant,
        ping=AsyncMock(return_value=True),
        close=AsyncMock(),
    )
    app.state.ingestion_queue = SimpleNamespace(
        enqueue_ingestion=AsyncMock(return_value="arq-job-1"),
        connect=AsyncMock(),
        close=AsyncMock(),
    )
    app.state.embedding_provider = SimpleNamespace(
        embed_query=AsyncMock(return_value=[0.25, 0.25, 0.25, 0.25]),
        embed_sparse_query=AsyncMock(return_value=SimpleNamespace(indices=[1], values=[1.0])),
        get_token_counter=lambda: SimpleNamespace(
            count_tokens=lambda s: max(1, len(s.split())),
            split_by_tokens=lambda s, *_: [s],
        ),
    )

    # Patch GroqProvider with deterministic offline responses
    orig_complete = GroqProvider.complete_chat
    orig_stream = GroqProvider.stream_chat

    async def _fake_complete(self: Any, messages: Any, **kw: Any) -> tuple[str, TokenUsage]:
        return json.dumps({"decision": "valid"}), TokenUsage(
            input_tokens=5, output_tokens=5, total_tokens=10
        )

    async def _fake_stream(
        self: Any, messages: Any, *, cancel_event: asyncio.Event | None = None
    ) -> AsyncIterator[LLMStreamChunk]:
        yield LLMStreamChunk(
            text_delta="Iris is located in Pune [1].",
            token_usage=TokenUsage(input_tokens=10, output_tokens=8, total_tokens=18),
        )

    GroqProvider.complete_chat = _fake_complete  # type: ignore[method-assign]
    GroqProvider.stream_chat = _fake_stream  # type: ignore[method-assign]

    results: list[dict[str, Any]] = []
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            # 1. Health checks
            results.append(
                await _measure_concurrent(
                    "health_live",
                    concurrency,
                    30,
                    lambda _: _get_ok(client, "/api/v1/health/live"),
                )
            )

            # 2. Register & login
            async def _auth_one(i: int) -> bool:
                email = f"load{i}@example.com"
                r1 = await client.post(
                    "/api/v1/auth/register",
                    json={"email": email, "password": "Password123!", "full_name": f"Load {i}"},
                )
                r2 = await client.post(
                    "/api/v1/auth/login",
                    json={"email": email, "password": "Password123!"},
                )
                return r1.status_code == 201 and r2.status_code == 200

            results.append(
                await _measure_concurrent("auth_register_login", concurrency, 12, _auth_one)
            )

            login_resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "load0@example.com", "password": "Password123!"},
            )
            token = login_resp.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            me = (await client.get("/api/v1/auth/me", headers=headers)).json()
            uid = me["id"]

            col_resp = await client.post(
                "/api/v1/collections",
                headers=headers,
                json={"name": "Load Test Collection"},
            )
            col_id = col_resp.json()["id"]

            # Seed completed document in fake DB and align Qdrant payload
            from datetime import UTC, datetime

            from bson import ObjectId

            doc_oid = ObjectId()
            doc_id = str(doc_oid)
            await fake_db["documents"].insert_one(
                {
                    "_id": doc_oid,
                    "user_id": ObjectId(uid),
                    "collection_id": ObjectId(col_id),
                    "filename": "guide.md",
                    "normalized_filename": "guide.md",
                    "file_type": "md",
                    "mime_type": "text/markdown",
                    "file_size_bytes": 120,
                    "sha256": "abc" * 21 + "a",
                    "storage_key": f"{uid}/{col_id}/{doc_id}.md",
                    "status": "completed",
                    "chunk_count": 1,
                    "created_at": datetime.now(UTC),
                    "updated_at": datetime.now(UTC),
                }
            )
            fake_qdrant.query_points.return_value.points[0].payload["document_id"] = doc_id
            fake_qdrant.query_points.return_value.points[0].payload["user_id"] = uid
            fake_qdrant.query_points.return_value.points[0].payload["collection_id"] = col_id

            # 3. Collection listing
            results.append(
                await _measure_concurrent(
                    "collections_list",
                    concurrency,
                    24,
                    lambda _: _get_ok(client, "/api/v1/collections", headers=headers),
                )
            )

            # 4. Upload acceptance
            async def _upload_one(i: int) -> bool:
                r = await client.post(
                    f"/api/v1/collections/{col_id}/documents",
                    headers=headers,
                    files={
                        "files": (f"note_{i}.txt", f"Document content {i}".encode(), "text/plain")
                    },
                )
                return r.status_code == 202

            results.append(
                await _measure_concurrent("upload_enqueue", concurrency, 12, _upload_one)
            )

            # 5. Uncached vs Cached retrieval + chat streaming
            conv_id = (
                await client.post(
                    f"/api/v1/collections/{col_id}/conversations",
                    headers=headers,
                    json={},
                )
            ).json()["id"]

            async def _chat_uncached(i: int) -> bool:
                r = await client.post(
                    f"/api/v1/conversations/{conv_id}/messages/stream",
                    headers=headers,
                    json={"content": f"Where is Iris {i}?", "client_message_id": f"unc-{i}"},
                )
                return r.status_code == 200 and "event: done" in r.text

            results.append(
                await _measure_concurrent("chat_uncached", concurrency, 12, _chat_uncached)
            )

            async def _chat_cached(i: int) -> bool:
                r = await client.post(
                    f"/api/v1/conversations/{conv_id}/messages/stream",
                    headers=headers,
                    json={"content": "Where is Iris?", "client_message_id": f"cac-{i}"},
                )
                return r.status_code == 200 and "event: done" in r.text

            results.append(await _measure_concurrent("chat_cached", concurrency, 18, _chat_cached))
    finally:
        GroqProvider.complete_chat = orig_complete  # type: ignore[method-assign]
        GroqProvider.stream_chat = orig_stream  # type: ignore[method-assign]

    return results


async def _get_ok(client: AsyncClient, url: str, headers: dict[str, str] | None = None) -> bool:
    resp = await client.get(url, headers=headers)
    return resp.status_code == 200


if __name__ == "__main__":
    report = asyncio.run(run_load_test())
    print(json.dumps(report, indent=2))
