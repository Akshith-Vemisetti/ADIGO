"""Diversity-aware final Maximal Marginal Relevance (MMR) selection."""

import math
import re
from typing import Literal

from app.services.rag.candidates import RetrievedCandidate

RelevanceSource = Literal["auto", "reranker", "fused"]

_TOC_HEADER_RE = re.compile(r"^\s*(?:table\s+of\s+contents|contents)\s*:?\s*$", re.IGNORECASE)
_TOC_LINE_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s+)?.+?(?:\.{3,}|…|\s{2,})\s*\d{1,4}\s*$")
_TRAILING_PAGE_NUM_RE = re.compile(r"\s+\d{1,4}\s*$")


def is_contents_only_chunk(text: str) -> bool:
    """Conservatively detect table-of-contents-only chunks without penalizing prose.

    A page with a Contents heading plus substantive prose, or a legitimate numbered
    list in main text, remains eligible.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        return False

    has_toc_header = any(
        _TOC_HEADER_RE.match(line)
        or "table of contents" in line.lower()
        or line.lower().startswith("contents")
        for line in lines[:4]
    )
    toc_like_lines = sum(
        1 for line in lines if _TOC_LINE_RE.match(line) or _TRAILING_PAGE_NUM_RE.search(line)
    )
    max_line_len = max((len(line) for line in lines), default=0)
    # Require either an explicit TOC header with no substantive prose (short lines),
    # or a majority of lines formatted with dotted leaders / trailing page numbers.
    if not (
        (has_toc_header and max_line_len < 80)
        or (toc_like_lines >= 4 and toc_like_lines / len(lines) >= 0.6)
    ):
        return False

    # If any line contains substantial prose or a short definition sentence/bullet, keep it.
    for line in lines:
        if (
            _TOC_HEADER_RE.match(line)
            or _TOC_LINE_RE.match(line)
            or _TRAILING_PAGE_NUM_RE.search(line)
        ):
            continue
        if (len(line) >= 80 and "." in line) or (
            line.endswith(".") and (":" in line or len(line.split()) >= 5)
        ):
            return False

    return True


def _cosine_similarity(vec_a: list[float] | None, vec_b: list[float] | None) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(-1.0, min(1.0, sim))


def normalize_candidate_relevance(
    candidates: list[RetrievedCandidate],
    *,
    relevance_source: RelevanceSource = "auto",
) -> dict[str, float]:
    """Normalize reranker logits or fused RRF scores into [0, 1] per candidate set.

    - Handles negative logits (min-max scaling over the candidate shortlist).
    - Handles equal scores cleanly (returns 1.0 when span is zero).
    - Rejects NaN or infinite scores.
    - Falls back to fused_score cleanly when reranking is disabled or degraded.
    """
    if not candidates:
        return {}

    has_all_rerank = all(c.reranker_score is not None for c in candidates)
    use_rerank = relevance_source == "reranker" or (relevance_source == "auto" and has_all_rerank)

    raw_scores: dict[str, float] = {}
    for cand in candidates:
        if use_rerank:
            if cand.reranker_score is None:
                raise ValueError(
                    f"Candidate '{cand.chunk_id}' is missing reranker_score for reranker MMR."
                )
            score = float(cand.reranker_score)
        else:
            score = float(cand.fused_score)
        if not math.isfinite(score):
            raise ValueError(f"Candidate '{cand.chunk_id}' has non-finite relevance score.")
        raw_scores[cand.chunk_id] = score

    max_score = max(raw_scores.values())
    min_score = min(raw_scores.values())
    span = max_score - min_score

    if span <= 1e-12:
        return {cid: 1.0 for cid in raw_scores}

    return {cid: (val - min_score) / span for cid, val in raw_scores.items()}


def select_mmr(
    candidates: list[RetrievedCandidate],
    *,
    lambda_param: float = 0.70,
    top_k: int = 6,
    enabled: bool = True,
    relevance_source: RelevanceSource = "auto",
    min_subquestion_norm_relevance: float = 0.15,
    balance_documents: bool = False,
) -> list[RetrievedCandidate]:
    """Select final diverse, high-relevance candidates from reranked or fused candidates.

    MMR(candidate) = lambda * normalized_relevance - (1 - lambda) * max_similarity_to_selected

    Preserves sub-question coverage and optional document balance on multi-entity /
    comparative queries without forcing low-relevance noise.
    """
    if not candidates or top_k <= 0:
        return []

    rel_map = normalize_candidate_relevance(candidates, relevance_source=relevance_source)

    if not enabled:
        shortlist = candidates[:top_k]
        for idx, cand in enumerate(shortlist, start=1):
            cand.mmr_position = idx
        return shortlist

    use_rerank_scores = relevance_source == "reranker" or (
        relevance_source == "auto" and all(c.reranker_score is not None for c in candidates)
    )
    max_fused = max((c.fused_score for c in candidates), default=0.0)

    def _is_relevant_for_balance(cand: RetrievedCandidate) -> bool:
        min_rel = max(min_subquestion_norm_relevance, 0.25)
        if use_rerank_scores:
            assert cand.reranker_score is not None
            return rel_map[cand.chunk_id] >= min_rel or cand.reranker_score >= -5.0
        if max_fused > 0.0:
            return cand.fused_score >= 0.72 * max_fused
        return rel_map[cand.chunk_id] >= min_rel

    eligible_docs: list[str] = []
    # Avoid displacing relevant evidence when the shortlist already spans documents.
    if balance_documents and len({c.document_id for c in candidates[:top_k]}) == 1:
        for cand in candidates:
            if _is_relevant_for_balance(cand) and cand.document_id not in eligible_docs:
                eligible_docs.append(cand.document_id)

    # Track distinct sub-questions in first-seen deterministic order
    sub_question_order: list[str] = []
    for cand in candidates:
        for sq_id in cand.matched_sub_question_ids:
            if sq_id not in sub_question_order:
                sub_question_order.append(sq_id)

    remaining = list(candidates)
    selected: list[RetrievedCandidate] = []
    selected_docs: set[str] = set()
    doc_selected_counts: dict[str, int] = {}
    covered_sub_qs: set[str] = set()
    target_count = min(top_k, len(remaining))

    def _pick_best(pool_indices: list[int]) -> int:
        best_idx = pool_indices[0]
        best_metrics: tuple[float, float, int] | None = None
        for idx in pool_indices:
            cand = remaining[idx]
            rel = rel_map[cand.chunk_id]
            if not selected:
                metrics = (round(rel, 12), round(cand.fused_score, 12), 1)
            else:
                max_sim = max(
                    _cosine_similarity(cand.dense_vector, sel.dense_vector) for sel in selected
                )
                mmr_val = lambda_param * rel - (1.0 - lambda_param) * max_sim
                unseen_doc = 1 if cand.document_id not in selected_docs else 0
                metrics = (round(mmr_val, 12), round(rel, 12), unseen_doc)

            if (
                best_metrics is None
                or metrics > best_metrics
                or (metrics == best_metrics and cand.chunk_id < remaining[best_idx].chunk_id)
            ):
                best_metrics = metrics
                best_idx = idx
        return best_idx

    def _record_choice(chosen_idx: int) -> None:
        chosen = remaining.pop(chosen_idx)
        chosen.mmr_position = len(selected) + 1
        selected.append(chosen)
        selected_docs.add(chosen.document_id)
        doc_selected_counts[chosen.document_id] = doc_selected_counts.get(chosen.document_id, 0) + 1
        covered_sub_qs.update(chosen.matched_sub_question_ids)

    # Phase A: Cover each supported sub-question while respecting document fairness
    if len(sub_question_order) > 1:
        for sq_id in sub_question_order:
            if len(selected) >= target_count:
                break
            if sq_id in covered_sub_qs:
                continue
            eligible_indices = [
                idx
                for idx, cand in enumerate(remaining)
                if sq_id in cand.matched_sub_question_ids
                and rel_map[cand.chunk_id] >= min_subquestion_norm_relevance
            ]
            if not eligible_indices:
                continue
            substantive_indices = [
                i for i in eligible_indices if not is_contents_only_chunk(remaining[i].text)
            ]
            if substantive_indices:
                eligible_indices = substantive_indices
            if balance_documents and len(eligible_docs) > 1:
                min_doc_cnt = min(
                    doc_selected_counts.get(remaining[i].document_id, 0) for i in eligible_indices
                )
                fair_indices = [
                    i
                    for i in eligible_indices
                    if doc_selected_counts.get(remaining[i].document_id, 0) == min_doc_cnt
                ]
                if fair_indices:
                    eligible_indices = fair_indices
            _record_choice(_pick_best(eligible_indices))

    # Phase A2: On multi-entity/comparative queries, give each eligible doc initial representation
    if balance_documents and len(eligible_docs) > 1:
        for doc_id in eligible_docs:
            if len(selected) >= target_count:
                break
            if doc_selected_counts.get(doc_id, 0) > 0:
                continue
            doc_indices = [
                idx
                for idx, cand in enumerate(remaining)
                if cand.document_id == doc_id and _is_relevant_for_balance(cand)
            ]
            if doc_indices:
                _record_choice(_pick_best(doc_indices))

    # Phase B: Fill remaining slots round-robin across eligible docs when balanced, else pure MMR
    while remaining and len(selected) < target_count:
        pool_indices = list(range(len(remaining)))
        if balance_documents and len(eligible_docs) > 1:
            eligible_rem = [
                idx
                for idx, cand in enumerate(remaining)
                if cand.document_id in eligible_docs and _is_relevant_for_balance(cand)
            ]
            if eligible_rem:
                min_doc_cnt = min(
                    doc_selected_counts.get(remaining[i].document_id, 0) for i in eligible_rem
                )
                pool_indices = [
                    i
                    for i in eligible_rem
                    if doc_selected_counts.get(remaining[i].document_id, 0) == min_doc_cnt
                ]
        substantive_pool = [
            i for i in pool_indices if not is_contents_only_chunk(remaining[i].text)
        ]
        if substantive_pool:
            pool_indices = substantive_pool
        _record_choice(_pick_best(pool_indices))

    return selected
