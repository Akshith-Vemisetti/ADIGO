"""Server-side citation parsing, invalid marker removal, and metadata construction."""

import re
from collections.abc import Mapping

from app.models.message import PersistedCitation
from app.services.rag.context_builder import ContextSourceChunk

_THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FULLWIDTH_CITATION_PATTERN = re.compile(r"【\s*(\d+(?:\s*[,，]\s*\d+)*)\s*】")
_MULTI_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")
_SINGLE_CITATION_PATTERN = re.compile(r"\[(\d+)\]")
_SPACE_BEFORE_PUNCT_PATTERN = re.compile(r"[ \t]+([.,;:!?])")
_DOUBLE_SPACE_PATTERN = re.compile(r"[ \t]{2,}")


def sanitize_visible_answer(text: str) -> str:
    """Strip any accidental reasoning tag blocks from visible model output."""
    return _THINK_TAG_PATTERN.sub("", text).strip()


def validate_and_extract_citations(
    raw_answer: str,
    source_map: Mapping[int, ContextSourceChunk],
) -> tuple[str, list[PersistedCitation]]:
    """Validate inline [n] markers against server source_map and build persisted citations."""
    cleaned = sanitize_visible_answer(raw_answer)
    # Normalize full-width model brackets like 【1】 or 【1, 2】 into ASCII [1] / [1, 2]
    cleaned = _FULLWIDTH_CITATION_PATTERN.sub(
        lambda m: f"[{m.group(1).replace('，', ',')}]",
        cleaned,
    )

    # Expand comma-separated brackets like [1, 2] into [1][2] before per-ID validation
    def _expand_multi(match: re.Match[str]) -> str:
        ids = [part.strip() for part in match.group(1).split(",") if part.strip()]
        valid_parts = [f"[{cid}]" for cid in ids if int(cid) in source_map]
        return "".join(valid_parts)

    normalized = _MULTI_CITATION_PATTERN.sub(_expand_multi, cleaned)

    valid_ids_in_order: list[int] = []
    seen_ids: set[int] = set()
    removed_invalid = False

    def _validate_single(match: re.Match[str]) -> str:
        nonlocal removed_invalid
        cid = int(match.group(1))
        if cid not in source_map:
            removed_invalid = True
            return ""
        if cid not in seen_ids:
            seen_ids.add(cid)
            valid_ids_in_order.append(cid)
        return f"[{cid}]"

    canonical_answer = _SINGLE_CITATION_PATTERN.sub(_validate_single, normalized)

    if removed_invalid:
        canonical_answer = _SPACE_BEFORE_PUNCT_PATTERN.sub(r"\1", canonical_answer)
        canonical_answer = "\n".join(
            _DOUBLE_SPACE_PATTERN.sub(" ", line).rstrip() for line in canonical_answer.splitlines()
        ).strip()

    citations: list[PersistedCitation] = []
    for cid in valid_ids_in_order:
        hit = source_map[cid]
        raw_score = getattr(hit, "score", None)
        if raw_score is None:
            raw_score = getattr(hit, "reranker_score", None)
        if raw_score is None:
            raw_score = getattr(hit, "fused_score", None)
        citations.append(
            PersistedCitation(
                citation_id=cid,
                document_id=hit.document_id,
                document_name=hit.source_name,
                chunk_id=hit.chunk_id,
                page_number=hit.page_number if hit.file_type == "pdf" else None,
                section=hit.section,
                excerpt=hit.text,
                file_type=hit.file_type,
                source_deleted=False,
                score=round(float(raw_score), 4) if isinstance(raw_score, (int, float)) else None,
            )
        )

    return canonical_answer, citations
