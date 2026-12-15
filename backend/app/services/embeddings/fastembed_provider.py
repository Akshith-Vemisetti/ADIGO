"""Local FastEmbed provider for BAAI/bge-small-en-v1.5 (dense) and Qdrant/bm25 (sparse)."""

import asyncio
from typing import Any

import structlog
from fastembed import SparseTextEmbedding, TextEmbedding
from tokenizers import Tokenizer

from app.services.embeddings.base import EmbeddingProvider, SparseVectorData
from app.services.ingestion.chunker import (
    HFTokenCounter,
    OfflineFallbackTokenCounter,
    TokenCounter,
)
from app.services.ingestion.errors import IngestionError

logger = structlog.get_logger("app.services.embeddings.fastembed")


class FastEmbedProvider(EmbeddingProvider):
    """Runs local ONNX dense and sparse embeddings without external API keys."""

    def __init__(
        self,
        *,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        dense_dimensions: int = 384,
        sparse_model_name: str = "Qdrant/bm25",
        cache_dir: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self._dense_model_name = dense_model_name
        self._dense_dimensions = dense_dimensions
        self._sparse_model_name = sparse_model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._dense_model: TextEmbedding | None = None
        self._sparse_model: SparseTextEmbedding | None = None
        self._token_counter: TokenCounter | None = None

    @property
    def provider_name(self) -> str:
        return "fastembed"

    @property
    def dense_model_name(self) -> str:
        return self._dense_model_name

    @property
    def sparse_model_name(self) -> str:
        return self._sparse_model_name

    @property
    def dense_dimensions(self) -> int:
        return self._dense_dimensions

    def _ensure_dense_model_loaded(self) -> TextEmbedding:
        if self._dense_model is None:
            logger.info(
                "loading_fastembed_dense_model",
                model=self._dense_model_name,
                cache_dir=self._cache_dir,
            )
            self._dense_model = TextEmbedding(
                model_name=self._dense_model_name,
                cache_dir=self._cache_dir,
            )
        return self._dense_model

    def _ensure_sparse_model_loaded(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            logger.info(
                "loading_fastembed_sparse_model",
                model=self._sparse_model_name,
                cache_dir=self._cache_dir,
            )
            self._sparse_model = SparseTextEmbedding(
                model_name=self._sparse_model_name,
                cache_dir=self._cache_dir,
            )
        return self._sparse_model

    def _ensure_models_loaded(self) -> tuple[TextEmbedding, SparseTextEmbedding]:
        dense_model = self._ensure_dense_model_loaded()
        sparse_model = self._ensure_sparse_model_loaded()
        return dense_model, sparse_model

    def get_token_counter(self) -> TokenCounter:
        """Return the BGE HuggingFace tokenizer bundled with the loaded FastEmbed model."""
        if self._token_counter is not None:
            return self._token_counter

        try:
            dense_model = self._ensure_dense_model_loaded()
            inner: Any = getattr(dense_model, "model", None)
            tokenizer = getattr(inner, "tokenizer", None)
            if isinstance(tokenizer, Tokenizer):
                self._token_counter = HFTokenCounter(tokenizer)
                return self._token_counter
        except Exception as exc:
            logger.warning(
                "bge_tokenizer_fallback_used",
                exc_type=type(exc).__name__,
            )

        self._token_counter = OfflineFallbackTokenCounter()
        return self._token_counter

    def _embed_sync(self, texts: list[str]) -> tuple[list[list[float]], list[SparseVectorData]]:
        dense_model, sparse_model = self._ensure_models_loaded()

        dense_embeddings = list(dense_model.embed(texts, batch_size=self._batch_size))
        sparse_embeddings = list(sparse_model.embed(texts, batch_size=self._batch_size))

        dense_vectors = [vec.tolist() for vec in dense_embeddings]
        sparse_vectors = [
            SparseVectorData(
                indices=[int(i) for i in emb.indices.tolist()],
                values=[float(v) for v in emb.values.tolist()],
            )
            for emb in sparse_embeddings
        ]
        return dense_vectors, sparse_vectors

    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVectorData]]:
        """Generate dense (384-d) and sparse (BM25) embeddings in a worker thread."""
        if not texts:
            return [], []
        try:
            dense_vectors, sparse_vectors = await asyncio.to_thread(self._embed_sync, texts)
        except Exception as exc:
            raise IngestionError(
                "EMBEDDING_FAILED",
                "Failed to compute local document embeddings.",
                retryable=True,
            ) from exc

        if len(dense_vectors) != len(texts) or len(sparse_vectors) != len(texts):
            raise IngestionError(
                "EMBEDDING_FAILED",
                "Embedding count mismatch during document processing.",
                retryable=True,
            )
        if dense_vectors and len(dense_vectors[0]) != self._dense_dimensions:
            raise IngestionError(
                "EMBEDDING_DIMENSION_MISMATCH",
                (
                    f"Expected {self._dense_dimensions} dense dimensions, "
                    f"got {len(dense_vectors[0])}."
                ),
                retryable=False,
            )

        return dense_vectors, sparse_vectors

    def _embed_query_sync(self, query: str) -> list[float]:
        dense_model = self._ensure_dense_model_loaded()
        embeddings = list(dense_model.query_embed(query))
        return [float(x) for x in embeddings[0].tolist()]

    def _embed_sparse_query_sync(self, query: str) -> SparseVectorData:
        sparse_model = self._ensure_sparse_model_loaded()
        embeddings = list(sparse_model.query_embed(query))
        emb = embeddings[0]
        return SparseVectorData(
            indices=[int(i) for i in emb.indices.tolist()],
            values=[float(v) for v in emb.values.tolist()],
        )

    async def embed_sparse_query(self, query: str) -> SparseVectorData:
        """Generate a sparse lexical query vector using the local BM25 model."""
        return await asyncio.to_thread(self._embed_sparse_query_sync, query)

    async def embed_query(self, query: str) -> list[float]:
        """Generate a dense query vector using only the local BGE dense model."""
        vector = await asyncio.to_thread(self._embed_query_sync, query)
        if len(vector) != self._dense_dimensions:
            raise IngestionError(
                "EMBEDDING_DIMENSION_MISMATCH",
                f"Expected {self._dense_dimensions} query dimensions, got {len(vector)}.",
                retryable=False,
            )
        return vector
