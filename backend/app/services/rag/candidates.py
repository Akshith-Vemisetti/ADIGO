"""Internal candidate representation and retrieval provenance tracking for Phase 5."""

from dataclasses import dataclass, field
from typing import Literal

RetrieverKind = Literal["dense", "sparse"]


@dataclass(slots=True)
class RetrievedCandidate:
    """Chunk candidate retaining full internal provenance across hybrid, RRF, MMR, and rerank."""

    chunk_id: str
    document_id: str
    user_id: str
    collection_id: str
    source_name: str
    file_type: str
    page_number: int | None
    section: str | None
    chunk_index: int
    text: str
    token_count: int
    dense_vector: list[float] | None = None

    # Provenance across retrieval routes and queries (internal only; never displayed as confidence)
    retrieval_query_ids: tuple[str, ...] = ()
    query_texts: tuple[str, ...] = ()
    retriever_types: frozenset[RetrieverKind] = field(default_factory=frozenset)
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    matched_sub_question_ids: tuple[str, ...] = ()
    fused_score: float = 0.0
    mmr_position: int | None = None
    reranker_score: float | None = None
    final_rank: int | None = None
