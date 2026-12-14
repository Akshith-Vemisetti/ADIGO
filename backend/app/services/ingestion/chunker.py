"""Model-aware, structure-preserving chunker compatible with BAAI/bge-small-en-v1.5."""

import hashlib
import re
import uuid
from datetime import UTC, datetime
from typing import Protocol

from pydantic import BaseModel
from tokenizers import Tokenizer

from app.services.ingestion.parsers import ParsedUnit

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_FALLBACK_RE = re.compile(r"\w+|[^\w\s]")


class TokenCounter(Protocol):
    """Protocol for BGE-compatible token counting and slicing."""

    def count_tokens(self, text: str) -> int:
        """Return model-compatible token count for text."""

    def split_by_tokens(self, text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
        """Split a long text string strictly on token boundaries."""


class HFTokenCounter:
    """Exact HuggingFace tokenizer counter for BAAI/bge-small-en-v1.5."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def split_by_tokens(self, text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        ids = encoded.ids
        if len(ids) <= max_tokens:
            return [text]

        step = max(1, max_tokens - overlap_tokens)
        chunks: list[str] = []
        for start in range(0, len(ids), step):
            window = ids[start : start + max_tokens]
            if not window:
                break
            decoded = self._tokenizer.decode(window, skip_special_tokens=True).strip()
            if decoded:
                chunks.append(decoded)
            if start + max_tokens >= len(ids):
                break
        return chunks


class OfflineFallbackTokenCounter:
    """Deterministic subword-approximating counter when BGE tokenizer files are offline."""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(_WORD_FALLBACK_RE.findall(text))

    def split_by_tokens(self, text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
        tokens = _WORD_FALLBACK_RE.findall(text)
        if len(tokens) <= max_tokens:
            return [text]

        step = max(1, max_tokens - overlap_tokens)
        chunks: list[str] = []
        for start in range(0, len(tokens), step):
            window = tokens[start : start + max_tokens]
            if not window:
                break
            chunks.append(" ".join(window).strip())
            if start + max_tokens >= len(tokens):
                break
        return chunks


class DocumentChunk(BaseModel):
    """Citation-ready chunk produced for embedding and Qdrant indexing."""

    chunk_id: str
    document_id: str
    user_id: str
    collection_id: str
    source_name: str
    file_type: str
    page_number: int | None = None
    section: str | None = None
    chunk_index: int
    text: str
    text_checksum: str
    token_count: int
    created_at: datetime


class StructureAwareChunker:
    """Splits cleaned document units respecting section/page/paragraph/sentence/token hierarchy."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter,
        chunk_size_tokens: int = 400,
        chunk_overlap_tokens: int = 60,
        min_chunk_tokens: int = 20,
        model_max_tokens: int = 512,
    ) -> None:
        self._counter = token_counter
        # Reserve 2 special tokens ([CLS], [SEP]) for BGE encoder safety
        self._hard_limit = min(chunk_size_tokens, max(16, model_max_tokens - 2))
        self._overlap = min(chunk_overlap_tokens, max(0, self._hard_limit - 1))
        self._min_tokens = min_chunk_tokens

    def chunk_units(
        self,
        *,
        units: list[ParsedUnit],
        document_id: str,
        user_id: str,
        collection_id: str,
        source_name: str,
        file_type: str,
    ) -> list[DocumentChunk]:
        """Chunk units without ever spanning across different PDF pages or sections."""
        created_at = datetime.now(UTC)
        chunks: list[DocumentChunk] = []
        chunk_index = 0

        for unit in units:
            unit_segments = self._split_unit(unit.text)
            for segment in unit_segments:
                token_count = self._counter.count_tokens(segment)
                if token_count < self._min_tokens and len(unit_segments) > 1:
                    continue
                if token_count == 0:
                    continue

                text_checksum = hashlib.sha256(segment.encode("utf-8")).hexdigest()
                deterministic_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"adigo:{document_id}:{unit.page_number}:{chunk_index}:{text_checksum}",
                    )
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=deterministic_id,
                        document_id=document_id,
                        user_id=user_id,
                        collection_id=collection_id,
                        source_name=source_name,
                        file_type=file_type,
                        page_number=unit.page_number,
                        section=unit.section,
                        chunk_index=chunk_index,
                        text=segment,
                        text_checksum=text_checksum,
                        token_count=token_count,
                        created_at=created_at,
                    )
                )
                chunk_index += 1

        return chunks

    def _split_unit(self, text: str) -> list[str]:
        """Split a single page/section unit into token-bounded segments with overlap."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return []

        # Break any oversized paragraph into sentences or token windows first
        atomic_pieces: list[str] = []
        for para in paragraphs:
            if self._counter.count_tokens(para) <= self._hard_limit:
                atomic_pieces.append(para)
                continue
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sentence in sentences:
                if self._counter.count_tokens(sentence) <= self._hard_limit:
                    atomic_pieces.append(sentence)
                else:
                    atomic_pieces.extend(
                        self._counter.split_by_tokens(
                            sentence,
                            max_tokens=self._hard_limit,
                            overlap_tokens=self._overlap,
                        )
                    )

        # Greedily pack atomic pieces up to _hard_limit with overlap from prior chunk tail
        packed: list[str] = []
        current_pieces: list[str] = []
        current_tokens = 0

        for piece in atomic_pieces:
            piece_tokens = self._counter.count_tokens(piece)
            separator_cost = 1 if current_pieces else 0

            if current_pieces and current_tokens + separator_cost + piece_tokens > self._hard_limit:
                packed.append("\n\n".join(current_pieces))
                overlap_tail = self._build_overlap_tail(current_pieces, piece_tokens)
                current_pieces = [*overlap_tail, piece]
                current_tokens = self._counter.count_tokens("\n\n".join(current_pieces))
            else:
                current_pieces.append(piece)
                current_tokens = self._counter.count_tokens("\n\n".join(current_pieces))

        if current_pieces:
            packed.append("\n\n".join(current_pieces))

        return packed

    def _build_overlap_tail(self, previous_pieces: list[str], next_piece_tokens: int) -> list[str]:
        """Select trailing pieces up to overlap budget without starving the incoming piece."""
        if self._overlap <= 0:
            return []

        max_tail_budget = min(self._overlap, max(0, self._hard_limit - next_piece_tokens - 2))
        if max_tail_budget <= 0:
            return []

        tail: list[str] = []
        running_tokens = 0
        for piece in reversed(previous_pieces):
            tokens = self._counter.count_tokens(piece)
            if running_tokens + tokens > max_tail_budget:
                break
            tail.insert(0, piece)
            running_tokens += tokens
        return tail
