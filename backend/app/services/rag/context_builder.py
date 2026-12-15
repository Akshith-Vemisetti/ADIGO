"""Citation-aware, token-budgeted context block builder."""

from dataclasses import dataclass
from xml.sax.saxutils import escape, quoteattr

from app.services.ingestion.chunker import TokenCounter
from app.services.vector_store.qdrant_store import DenseSearchHit


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """Delimited evidence prompt string paired with its authoritative server-side source map."""

    context_text: str
    source_map: dict[int, DenseSearchHit]
    retrieved_count: int
    selected_count: int
    total_tokens: int


def build_citation_context(
    hits: list[DenseSearchHit],
    *,
    max_chunks: int,
    max_tokens: int,
    token_counter: TokenCounter,
) -> BuiltContext:
    """Deduplicate retrieved chunks, enforce token/chunk budgets, and assign 1-based IDs."""
    seen_chunks: set[str] = set()
    selected_hits: list[DenseSearchHit] = []
    source_blocks: list[str] = []
    source_map: dict[int, DenseSearchHit] = {}
    used_tokens = 0

    for hit in hits:
        if hit.chunk_id in seen_chunks:
            continue
        seen_chunks.add(hit.chunk_id)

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

        if selected_hits and (
            used_tokens + block_tokens > max_tokens or len(selected_hits) >= max_chunks
        ):
            break
        if not selected_hits and block_tokens > max_tokens:
            # Ensure at least the top hit fits safely within budget
            trimmed_body = escape(hit.text[: max(200, max_tokens * 3)])
            block = (
                f'<source id="{citation_id}" '
                f"document={quoteattr(hit.source_name)} "
                f"page={quoteattr(page_attr)} "
                f"section={quoteattr(section_attr)}>\n"
                f"{trimmed_body}\n"
                "</source>"
            )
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
