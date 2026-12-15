"""Reciprocal Rank Fusion (RRF) with candidate provenance and sub-question balance."""

from dataclasses import dataclass

from app.services.rag.candidates import RetrievedCandidate, RetrieverKind
from app.services.vector_store.qdrant_store import DenseSearchHit


@dataclass(frozen=True, slots=True)
class RankedRetrievalList:
    """Single ranked hit list emitted by either a dense or sparse query execution."""

    query_id: str
    query_text: str
    retriever_type: RetrieverKind
    hits: list[DenseSearchHit]
    sub_question_id: str | None = None


def reciprocal_rank_fusion(
    ranked_lists: list[RankedRetrievalList],
    *,
    rrf_k: int = 60,
    top_k: int = 30,
    sub_question_rank_cutoff: int = 5,
) -> list[RetrievedCandidate]:
    """Fuse dense and sparse lists by chunk_id using RRF and deterministic tie-breaking."""
    if not ranked_lists or top_k <= 0:
        return []

    by_chunk: dict[str, RetrievedCandidate] = {}
    query_ids_map: dict[str, list[str]] = {}
    query_texts_map: dict[str, list[str]] = {}
    sub_q_map: dict[str, list[str]] = {}
    route_map: dict[str, set[RetrieverKind]] = {}
    best_min_rank: dict[str, int] = {}

    for rlist in ranked_lists:
        seen_in_list: set[str] = set()
        per_doc_subq_count: dict[str, int] = {}
        for rank_idx, hit in enumerate(rlist.hits, start=1):
            if hit.chunk_id in seen_in_list:
                continue
            seen_in_list.add(hit.chunk_id)

            rrf_contrib = 1.0 / (rrf_k + rank_idx)
            cid = hit.chunk_id

            if cid not in by_chunk:
                by_chunk[cid] = RetrievedCandidate(
                    chunk_id=hit.chunk_id,
                    document_id=hit.document_id,
                    user_id=hit.user_id,
                    collection_id=hit.collection_id,
                    source_name=hit.source_name,
                    file_type=hit.file_type,
                    page_number=hit.page_number,
                    section=hit.section,
                    chunk_index=hit.chunk_index,
                    text=hit.text,
                    token_count=hit.token_count,
                    dense_vector=hit.dense_vector,
                    fused_score=0.0,
                )
                query_ids_map[cid] = []
                query_texts_map[cid] = []
                sub_q_map[cid] = []
                route_map[cid] = set()
                best_min_rank[cid] = rank_idx

            cand = by_chunk[cid]
            cand.fused_score += rrf_contrib
            if cand.dense_vector is None and hit.dense_vector is not None:
                cand.dense_vector = hit.dense_vector

            route_map[cid].add(rlist.retriever_type)
            if rlist.query_id not in query_ids_map[cid]:
                query_ids_map[cid].append(rlist.query_id)
            if rlist.query_text not in query_texts_map[cid]:
                query_texts_map[cid].append(rlist.query_text)
            if rlist.sub_question_id:
                doc_seen = per_doc_subq_count.get(hit.document_id, 0)
                qualifies = rank_idx <= sub_question_rank_cutoff or (rank_idx <= 8 and doc_seen < 1)
                if qualifies and rlist.sub_question_id not in sub_q_map[cid]:
                    sub_q_map[cid].append(rlist.sub_question_id)
                per_doc_subq_count[hit.document_id] = doc_seen + 1

            if rank_idx < best_min_rank[cid]:
                best_min_rank[cid] = rank_idx

            if rlist.retriever_type == "dense":
                if cand.dense_rank is None or rank_idx < cand.dense_rank:
                    cand.dense_rank = rank_idx
                if cand.dense_score is None or hit.score > cand.dense_score:
                    cand.dense_score = hit.score
            else:
                if cand.sparse_rank is None or rank_idx < cand.sparse_rank:
                    cand.sparse_rank = rank_idx
                if cand.sparse_score is None or hit.score > cand.sparse_score:
                    cand.sparse_score = hit.score

    candidates: list[RetrievedCandidate] = []
    for cid, cand in by_chunk.items():
        cand.retrieval_query_ids = tuple(query_ids_map[cid])
        cand.query_texts = tuple(query_texts_map[cid])
        cand.matched_sub_question_ids = tuple(sub_q_map[cid])
        cand.retriever_types = frozenset(route_map[cid])
        candidates.append(cand)

    # Deterministic primary global sort
    candidates.sort(
        key=lambda c: (
            -round(c.fused_score, 12),
            -len(c.matched_sub_question_ids),
            best_min_rank[c.chunk_id],
            c.chunk_id,
        )
    )

    # If decomposition produced multiple sub-questions, reserve round-robin coverage first
    # so one sub-question cannot starve another before cutting at top_k.
    distinct_sub_qs: list[str] = []
    for rlist in ranked_lists:
        if rlist.sub_question_id and rlist.sub_question_id not in distinct_sub_qs:
            distinct_sub_qs.append(rlist.sub_question_id)

    if len(distinct_sub_qs) > 1 and len(candidates) > top_k:
        selected: list[RetrievedCandidate] = []
        selected_ids: set[str] = set()
        # Round-robin pick up to balanced quota per sub-question
        per_sub_q_target = max(1, min(3, top_k // len(distinct_sub_qs)))
        for round_num in range(per_sub_q_target):
            del round_num
            for sq_id in distinct_sub_qs:
                if len(selected) >= top_k:
                    break
                for cand in candidates:
                    if cand.chunk_id not in selected_ids and sq_id in cand.matched_sub_question_ids:
                        selected.append(cand)
                        selected_ids.add(cand.chunk_id)
                        break

        for cand in candidates:
            if len(selected) >= top_k:
                break
            if cand.chunk_id not in selected_ids:
                selected.append(cand)
                selected_ids.add(cand.chunk_id)

        selected.sort(
            key=lambda c: (
                -round(c.fused_score, 12),
                -len(c.matched_sub_question_ids),
                best_min_rank[c.chunk_id],
                c.chunk_id,
            )
        )
        return selected

    return candidates[:top_k]
