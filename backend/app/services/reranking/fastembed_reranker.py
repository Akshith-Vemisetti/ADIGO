"""Free local FastEmbed cross-encoder reranker (Xenova/ms-marco-MiniLM-L-6-v2)."""

import asyncio
import math
import threading
from dataclasses import replace

import structlog
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.services.rag.candidates import RetrievedCandidate
from app.services.reranking.base import RerankerProvider

logger = structlog.get_logger("app.services.reranking.fastembed")

LOCKED_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
_MAX_PASSAGE_CHARS = 4000


class FastEmbedReranker(RerankerProvider):
    """CPU-local Apache-2.0 cross-encoder reranker using cached FastEmbed weights."""

    def __init__(
        self,
        *,
        model_name: str = LOCKED_RERANKER_MODEL,
        cache_dir: str | None = None,
        max_concurrency: int = 2,
    ) -> None:
        if model_name != LOCKED_RERANKER_MODEL:
            raise ValueError(
                f"Unsupported Phase 5 reranker model '{model_name}'. "
                f"Expected '{LOCKED_RERANKER_MODEL}'."
            )
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model: TextCrossEncoder | None = None
        self._init_lock = threading.Lock()
        self._concurrency_semaphore = asyncio.Semaphore(max(1, max_concurrency))

    @property
    def provider_name(self) -> str:
        return "fastembed"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_model_loaded(self) -> TextCrossEncoder:
        if self._model is not None:
            return self._model
        with self._init_lock:
            if self._model is None:
                logger.info(
                    "loading_fastembed_reranker_model",
                    model=self._model_name,
                )
                self._model = TextCrossEncoder(
                    model_name=self._model_name,
                    cache_dir=self._cache_dir,
                )
        return self._model

    def _score_sync(
        self,
        query: str,
        passages: list[str],
        batch_size: int,
    ) -> list[float]:
        model = self._ensure_model_loaded()
        bounded_passages = [text[:_MAX_PASSAGE_CHARS] for text in passages]
        raw_scores = list(model.rerank(query, bounded_passages, batch_size=batch_size))
        if len(raw_scores) != len(bounded_passages):
            raise ValueError(
                f"Reranker returned {len(raw_scores)} scores for {len(bounded_passages)} inputs."
            )
        parsed: list[float] = []
        for val in raw_scores:
            score = float(val)
            if not math.isfinite(score):
                raise ValueError("Reranker produced a non-finite score.")
            parsed.append(score)
        return parsed

    async def rerank(
        self,
        *,
        query: str,
        candidates: list[RetrievedCandidate],
        top_n: int,
        batch_size: int = 8,
    ) -> list[RetrievedCandidate]:
        """Score candidates in a worker thread with bounded concurrency and deterministic order."""
        if not candidates or top_n <= 0:
            return []
        cleaned_query = " ".join(query.strip().split())
        if not cleaned_query:
            raise ValueError("Cannot rerank against an empty query.")

        passages = [cand.text for cand in candidates]
        async with self._concurrency_semaphore:
            scores = await asyncio.to_thread(
                self._score_sync,
                cleaned_query,
                passages,
                max(1, batch_size),
            )

        scored: list[RetrievedCandidate] = []
        for cand, score in zip(candidates, scores, strict=True):
            updated = replace(cand, reranker_score=round(score, 6))
            scored.append(updated)

        scored.sort(
            key=lambda c: (
                -(c.reranker_score if c.reranker_score is not None else float("-inf")),
                -round(c.fused_score, 12),
                c.chunk_id,
            )
        )
        top_candidates = scored[:top_n]
        finalized: list[RetrievedCandidate] = []
        for rank_idx, cand in enumerate(top_candidates, start=1):
            finalized.append(replace(cand, final_rank=rank_idx))
        return finalized
