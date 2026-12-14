"""Embedding provider abstractions and local FastEmbed implementation."""

from app.services.embeddings.base import EmbeddingProvider, SparseVectorData
from app.services.embeddings.fastembed_provider import FastEmbedProvider

__all__ = ["EmbeddingProvider", "FastEmbedProvider", "SparseVectorData"]
