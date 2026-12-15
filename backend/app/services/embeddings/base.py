"""Abstract embedding provider interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.services.ingestion.chunker import TokenCounter


@dataclass(frozen=True, slots=True)
class SparseVectorData:
    """Sparse lexical vector payload (indices and weights)."""

    indices: list[int]
    values: list[float]


class EmbeddingProvider(ABC):
    """Provider abstraction for generating dense and sparse document embeddings."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier for the embedding backend (e.g., 'fastembed')."""

    @property
    @abstractmethod
    def dense_model_name(self) -> str:
        """Configured dense embedding model name."""

    @property
    @abstractmethod
    def sparse_model_name(self) -> str:
        """Configured sparse embedding model name."""

    @property
    @abstractmethod
    def dense_dimensions(self) -> int:
        """Expected dense embedding vector dimensionality."""

    @abstractmethod
    def get_token_counter(self) -> TokenCounter:
        """Return a model-compatible token counter for chunking."""

    @abstractmethod
    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVectorData]]:
        """Generate aligned dense and sparse vectors for document chunk texts."""

    async def embed_query(self, query: str) -> list[float]:
        """Generate a dense query vector for similarity retrieval."""
        dense_vectors, _ = await self.embed_documents([query])
        return dense_vectors[0]

    async def embed_sparse_query(self, query: str) -> SparseVectorData:
        """Generate a sparse lexical vector for BM25 keyword retrieval."""
        _, sparse_vectors = await self.embed_documents([query])
        return sparse_vectors[0]
