"""Tenant-isolated, revision-versioned Redis cache for retrieval-stage outputs."""

import hashlib
import json
from typing import Any

import structlog
from redis.asyncio import Redis

from app.core.config import Settings
from app.core.metrics import record_retrieval_cache
from app.services.rag.fusion import RankedRetrievalList
from app.services.rag.query_planner import QueryPlan
from app.services.vector_store.qdrant_store import DenseSearchHit

logger = structlog.get_logger("app.services.rag.retrieval_cache")

_REV_TTL_SECONDS = 30 * 86400


def _sha256_hex(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_query(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _revision_key(user_id: str, collection_id: str) -> str:
    digest = _sha256_hex(f"{user_id}:{collection_id}")[:24]
    return f"adigo:ret:rev:{digest}"


def _serialize_hit(hit: DenseSearchHit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "user_id": hit.user_id,
        "collection_id": hit.collection_id,
        "source_name": hit.source_name,
        "file_type": hit.file_type,
        "page_number": hit.page_number,
        "section": hit.section,
        "chunk_index": hit.chunk_index,
        "text": hit.text,
        "token_count": hit.token_count,
        "score": hit.score,
        "dense_vector": hit.dense_vector,
    }


def _deserialize_hit(raw: dict[str, Any]) -> DenseSearchHit:
    return DenseSearchHit(
        chunk_id=str(raw["chunk_id"]),
        document_id=str(raw["document_id"]),
        user_id=str(raw["user_id"]),
        collection_id=str(raw["collection_id"]),
        source_name=str(raw["source_name"]),
        file_type=str(raw["file_type"]),
        page_number=raw.get("page_number"),
        section=raw.get("section"),
        chunk_index=int(raw["chunk_index"]),
        text=str(raw["text"]),
        token_count=int(raw["token_count"]),
        score=float(raw["score"]),
        dense_vector=raw.get("dense_vector"),
    )


class RetrievalCache:
    """Caches safe retrieval-stage ranked lists in Redis without caching LLM answers."""

    def __init__(self, *, redis: Redis | None, settings: Settings) -> None:
        self._redis = redis
        self._settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self._settings.RETRIEVAL_CACHE_ENABLED and self._redis is not None)

    def build_cache_key(
        self,
        *,
        user_id: str,
        collection_id: str,
        selected_document_ids: list[str],
        plan: QueryPlan,
        revision: str,
    ) -> str:
        """Build a bounded SHA-256 key encoding tenant, scope, normalized queries, and config."""
        canonical = {
            "v": self._settings.RETRIEVAL_CACHE_VERSION,
            "u": _sha256_hex(user_id)[:24],
            "c": _sha256_hex(collection_id)[:24],
            "rev": revision,
            "docs": sorted(selected_document_ids),
            "intent": plan.intent,
            "strategy": plan.strategy,
            "standalone": _normalize_query(plan.standalone_query),
            "queries": [_normalize_query(q) for q in plan.search_queries],
            "subs": [_normalize_query(q) for q in plan.sub_questions],
            "entities": [_normalize_query(e) for e in plan.entities],
            "cfg": {
                "dense_k": self._settings.DENSE_TOP_K,
                "sparse_k": self._settings.SPARSE_TOP_K,
                "rrf_k": self._settings.RRF_K,
                "fusion_k": self._settings.FUSION_TOP_K,
                "min_score": self._settings.MIN_RETRIEVAL_SCORE,
                "mmr": self._settings.FINAL_MMR_ENABLED,
                "reranker": self._settings.RERANKER_ENABLED,
            },
        }
        digest = _sha256_hex(json.dumps(canonical, sort_keys=True, separators=(",", ":")))[:40]
        return f"adigo:ret:v1:{digest}"

    async def get(
        self,
        *,
        user_id: str,
        collection_id: str,
        selected_document_ids: list[str],
        plan: QueryPlan,
    ) -> dict[str, Any] | None:
        """Fetch cached retrieval-stage payload if present and tenant-valid."""
        if not self.enabled or self._redis is None:
            record_retrieval_cache("bypass")
            return None
        try:
            rev = await self._redis.get(_revision_key(user_id, collection_id)) or "0"
            key = self.build_cache_key(
                user_id=user_id,
                collection_id=collection_id,
                selected_document_ids=selected_document_ids,
                plan=plan,
                revision=str(rev),
            )
            raw = await self._redis.get(key)
            if not raw:
                record_retrieval_cache("miss")
                return None
            payload: dict[str, Any] = json.loads(raw)
            if payload.get("user_id") != user_id or payload.get("collection_id") != collection_id:
                record_retrieval_cache("miss")
                return None
            allowed_docs = set(selected_document_ids) if selected_document_ids else None
            ranked_lists: list[RankedRetrievalList] = []
            for item in payload.get("ranked_lists", []):
                hits = [_deserialize_hit(h) for h in item.get("hits", [])]
                if any(
                    h.user_id != user_id
                    or h.collection_id != collection_id
                    or (allowed_docs is not None and h.document_id not in allowed_docs)
                    for h in hits
                ):
                    record_retrieval_cache("miss")
                    return None
                ranked_lists.append(
                    RankedRetrievalList(
                        query_id=str(item["query_id"]),
                        query_text=str(item["query_text"]),
                        retriever_type=item["retriever_type"],
                        hits=hits,
                        sub_question_id=item.get("sub_question_id"),
                    )
                )
            record_retrieval_cache("hit")
            return {
                "ranked_lists": ranked_lists,
                "searched_document_ids": list(payload["searched_document_ids"]),
                "has_completed_documents": bool(payload["has_completed_documents"]),
                "dense_candidate_count": int(payload["dense_candidate_count"]),
                "sparse_candidate_count": int(payload["sparse_candidate_count"]),
                "dense_latency_ms": 0.0,
                "sparse_latency_ms": 0.0,
            }
        except Exception as exc:
            logger.warning("retrieval_cache_get_failed", exc_type=type(exc).__name__)
            record_retrieval_cache("error")
            return None

    async def set(
        self,
        *,
        user_id: str,
        collection_id: str,
        selected_document_ids: list[str],
        plan: QueryPlan,
        ranked_lists: list[RankedRetrievalList],
        searched_document_ids: list[str],
        has_completed_documents: bool,
        dense_candidate_count: int,
        sparse_candidate_count: int,
    ) -> None:
        """Persist non-empty, non-degraded retrieval-stage ranked lists with configured TTL."""
        if not self.enabled or self._redis is None:
            return
        if not has_completed_documents or not ranked_lists:
            return
        try:
            rev = await self._redis.get(_revision_key(user_id, collection_id)) or "0"
            key = self.build_cache_key(
                user_id=user_id,
                collection_id=collection_id,
                selected_document_ids=selected_document_ids,
                plan=plan,
                revision=str(rev),
            )
            payload = {
                "user_id": user_id,
                "collection_id": collection_id,
                "searched_document_ids": searched_document_ids,
                "has_completed_documents": has_completed_documents,
                "dense_candidate_count": dense_candidate_count,
                "sparse_candidate_count": sparse_candidate_count,
                "ranked_lists": [
                    {
                        "query_id": r.query_id,
                        "query_text": r.query_text,
                        "retriever_type": r.retriever_type,
                        "sub_question_id": r.sub_question_id,
                        "hits": [_serialize_hit(h) for h in r.hits],
                    }
                    for r in ranked_lists
                ],
            }
            await self._redis.set(
                key,
                json.dumps(payload, separators=(",", ":")),
                ex=self._settings.RETRIEVAL_CACHE_TTL_SECONDS,
            )
        except Exception as exc:
            logger.warning("retrieval_cache_set_failed", exc_type=type(exc).__name__)
            record_retrieval_cache("error")

    async def invalidate_collection(self, *, user_id: str, collection_id: str) -> None:
        """Bump the collection revision token to invalidate all cached queries for it."""
        if self._redis is None:
            return
        try:
            rev_key = _revision_key(user_id, collection_id)
            await self._redis.incr(rev_key)
            await self._redis.expire(rev_key, _REV_TTL_SECONDS)
            record_retrieval_cache("invalidated")
        except Exception as exc:
            logger.warning("retrieval_cache_invalidate_failed", exc_type=type(exc).__name__)
            record_retrieval_cache("error")
