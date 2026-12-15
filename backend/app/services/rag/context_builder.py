"""Citation-aware, token-budgeted context block builder."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from xml.sax.saxutils import escape, quoteattr

from app.services.ingestion.chunker import TokenCounter


class ContextSourceChunk(Protocol):
    """Minimal read-only source chunk protocol shared across Phase 4 & Phase 5 chunks."""

    @property
    def chunk_id(self) -> str: ...
    @property
    def document_id(self) -> str: ...
    @property
    def source_name(self) -> str: ...
    @property
    def file_type(self) -> str: ...
    @property
    def page_number(self) -> int | None: ...
    @property
    def section(self) -> str | None: ...
    @property
    def text(self) -> str: ...


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """Delimited evidence prompt string paired with its authoritative server-side source map."""

    context_text: str
    source_map: dict[int, ContextSourceChunk]
    retrieved_count: int
    selected_count: int
    total_tokens: int


def _order_for_subquestion_coverage(
    candidates: Sequence[ContextSourceChunk],
) -> list[ContextSourceChunk]:
    """Ensure multi-sub-question decomposition covers every sub-question when available."""
    all_sub_qs: list[str] = []
    for item in candidates:
        sq_ids = getattr(item, "matched_sub_question_ids", ())
        for sq_id in sq_ids:
            if sq_id not in all_sub_qs:
                all_sub_qs.append(sq_id)

    if len(all_sub_qs) <= 1:
        return list(candidates)

    prioritized: list[ContextSourceChunk] = []
    seen_ids: set[str] = set()
    for sq_id in all_sub_qs:
        for item in candidates:
            if item.chunk_id in seen_ids:
                continue
            if sq_id in getattr(item, "matched_sub_question_ids", ()):
                prioritized.append(item)
                seen_ids.add(item.chunk_id)
                break

    for item in candidates:
        if item.chunk_id not in seen_ids:
            prioritized.append(item)
            seen_ids.add(item.chunk_id)

    return prioritized


def build_citation_context(
    hits: Sequence[ContextSourceChunk],
    *,
    max_chunks: int,
    max_tokens: int,
    token_counter: TokenCounter,
    min_reranker_score: float | None = None,
) -> BuiltContext:
    """Deduplicate chunks, keep sub-question coverage, enforce budgets, and assign 1-based IDs."""
    ordered = _order_for_subquestion_coverage(hits)
    seen_chunks: set[str] = set()
    selected_hits: list[ContextSourceChunk] = []
    source_blocks: list[str] = []
    source_map: dict[int, ContextSourceChunk] = {}
    used_tokens = 0

    for hit in ordered:
        if hit.chunk_id in seen_chunks:
            continue
        seen_chunks.add(hit.chunk_id)

        rerank_score = getattr(hit, "reranker_score", None)
        if (
            min_reranker_score is not None
            and isinstance(rerank_score, (int, float))
            and rerank_score < min_reranker_score
        ):
            continue

        citation_id = len(selected_hits) + 1
        page_attr = (
            str(hit.page_number) if hit.file_type == "pdf" and hit.page_number is not None else ""
        )
        section_attr = hit.section or ""
        safe_body = escape(hit.text)
        block = (
            f'<source id="{citation_id}" '
            f"document={quoteattr(hit.source_name)} "
            f"page={quoteattr(page_attr)} "
            f"section={quoteattr(section_attr)}>\n"
            f"{safe_body}\n"
            "</source>"
        )
        block_tokens = token_counter.count_tokens(block)

        if block_tokens + used_tokens > max_tokens:
            if selected_hits:
                continue
            prefix, _, suffix = block.partition("\n")
            closing = suffix.rsplit("\n", 1)[-1]
            low, high = 0, len(hit.text)
            while low < high:
                mid = (low + high + 1) // 2
                trial = f"{prefix}\n{escape(hit.text[:mid])}\n{closing}"
                if token_counter.count_tokens(trial) <= max_tokens:
                    low = mid
                else:
                    high = mid - 1
            if not low:
                continue
            block = f"{prefix}\n{escape(hit.text[:low])}\n{closing}"
            block_tokens = token_counter.count_tokens(block)

        selected_hits.append(hit)
        source_blocks.append(block)
        source_map[citation_id] = hit
        used_tokens += block_tokens

        if len(selected_hits) >= max_chunks:
            break

    return BuiltContext(
        context_text="\n\n".join(source_blocks),
        source_map=source_map,
        retrieved_count=len(hits),
        selected_count=len(selected_hits),
        total_tokens=used_tokens,
    )
