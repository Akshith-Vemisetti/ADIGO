"""Abstract reranker interface for local cross-encoder evidence scoring."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.services.rag.candidates import RetrievedCandidate


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Result of cross-encoder reranking with safe degraded-mode tracking."""

    candidates: list[RetrievedCandidate]
    reranked_candidate_count: int
    degraded: bool
    degraded_reason: str | None
    latency_ms: float


class RerankerProvider(ABC):
    """Abstraction for scoring query-candidate relevance without paid API dependencies."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier for the reranker backend (e.g., 'fastembed')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured cross-encoder model identifier."""

    @abstractmethod
    async def rerank(
        self,
        *,
        query: str,
        candidates: list[RetrievedCandidate],
        top_n: int,
        batch_size: int = 8,
    ) -> list[RetrievedCandidate]:
        """Score candidates against query and return top_n ordered by descending relevance."""
