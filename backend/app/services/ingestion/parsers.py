"""Format-specific local document parsers preserving structure and provenance."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import BinaryIO

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.services.ingestion.errors import IngestionError

_HEADING_STYLE_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True, slots=True)
class ParsedUnit:
    """Normalized structural text unit produced by a document parser."""

    text: str
    page_number: int | None
    section: str | None
    source_type: str
    order: int


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Output of parsing a document stream."""

    units: list[ParsedUnit]
    page_count: int | None


class DocumentParser(ABC):
    """Abstract interface for format-specific document extractors."""

    @abstractmethod
    def parse(self, stream: BinaryIO) -> ParseResult:
        """Extract normalized text units from an open binary stream."""


def _has_meaningful_text(text: str) -> bool:
    alnum_chars = sum(1 for ch in text if ch.isalnum())
    return alnum_chars >= 10


class PDFParser(DocumentParser):
    """Extracts text page-by-page from PDFs while detecting encryption and OCR-only scans."""

    def parse(self, stream: BinaryIO) -> ParseResult:
        stream.seek(0)
        try:
            reader = PdfReader(stream, strict=False)
            if reader.is_encrypted:
                raise IngestionError(
                    "PDF_ENCRYPTED",
                    "Encrypted or password-protected PDFs cannot be processed.",
                    retryable=False,
                )
            total_pages = len(reader.pages)
            if total_pages == 0:
                raise IngestionError(
                    "EMPTY_DOCUMENT",
                    "PDF contains no pages.",
                    retryable=False,
                )

            units: list[ParsedUnit] = []
            meaningful_pages = 0
            for idx, page in enumerate(reader.pages, start=1):
                extracted = page.extract_text() or ""
                if _has_meaningful_text(extracted):
                    meaningful_pages += 1
                    units.append(
                        ParsedUnit(
                            text=extracted,
                            page_number=idx,
                            section=None,
                            source_type="pdf",
                            order=idx - 1,
                        )
                    )
        except IngestionError:
            raise
        except (PdfReadError, Exception) as exc:
            raise IngestionError(
                "CORRUPTED_FILE",
                "Failed to extract text because the PDF file is corrupted or unreadable.",
                retryable=False,
            ) from exc

        if meaningful_pages == 0:
            raise IngestionError(
                "OCR_REQUIRED",
                (
                    "No extractable text was found in this PDF. It appears to be scanned or "
                    "image-only, and OCR is not enabled yet."
                ),
                retryable=False,
            )

        return ParseResult(units=units, page_count=total_pages)


class DOCXParser(DocumentParser):
    """Extracts paragraphs, headings, and tables in order from DOCX files."""

    def parse(self, stream: BinaryIO) -> ParseResult:
        stream.seek(0)
        try:
            doc = DocxDocument(stream)
        except Exception as exc:
            raise IngestionError(
                "CORRUPTED_FILE",
                "Failed to parse DOCX archive.",
                retryable=False,
            ) from exc

        heading_stack: list[tuple[int, str]] = []
        grouped_blocks: list[tuple[str | None, list[str]]] = []
        current_section: str | None = None
        current_lines: list[str] = []

        def flush_section() -> None:
            nonlocal current_lines
            if current_lines:
                grouped_blocks.append((current_section, current_lines))
                current_lines = []

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                style_name = para.style.name if para.style is not None and para.style.name else ""
                heading_level = self._heading_level(style_name)
                if heading_level is not None:
                    flush_section()
                    while heading_stack and heading_stack[-1][0] >= heading_level:
                        heading_stack.pop()
                    heading_stack.append((heading_level, text))
                    current_section = " > ".join(title for _, title in heading_stack)
                    current_lines.append(text)
                else:
                    current_lines.append(text)
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                table_lines = self._extract_table_lines(table)
                if table_lines:
                    current_lines.extend(table_lines)

        flush_section()

        units = [
            ParsedUnit(
                text="\n\n".join(lines),
                page_number=None,
                section=section,
                source_type="docx",
                order=idx,
            )
            for idx, (section, lines) in enumerate(grouped_blocks)
            if _has_meaningful_text("\n".join(lines))
        ]

        if not units:
            raise IngestionError(
                "EMPTY_DOCUMENT",
                "DOCX file contains no extractable text.",
                retryable=False,
            )

        return ParseResult(units=units, page_count=None)

    @staticmethod
    def _heading_level(style_name: str) -> int | None:
        if style_name.lower() == "title":
            return 0
        match = _HEADING_STYLE_RE.match(style_name.strip())
        return int(match.group(1)) if match else None

    @staticmethod
    def _extract_table_lines(table: Table) -> list[str]:
        rows: list[str] = []
        for row in table.rows:
            seen_cells: list[str] = []
            for cell in row.cells:
                cell_text = " ".join(cell.text.split())
                if cell_text and (not seen_cells or seen_cells[-1] != cell_text):
                    seen_cells.append(cell_text)
            if seen_cells:
                rows.append(" | ".join(seen_cells))
        return rows


class MarkdownParser(DocumentParser):
    """Extracts Markdown content while preserving heading hierarchy and code blocks."""

    def parse(self, stream: BinaryIO) -> ParseResult:
        stream.seek(0)
        try:
            content = stream.read().decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise IngestionError(
                "INVALID_TEXT_ENCODING",
                "Markdown file must be valid UTF-8.",
                retryable=False,
            ) from exc

        heading_stack: list[tuple[int, str]] = []
        sections: list[tuple[str | None, list[str]]] = []
        current_section: str | None = None
        current_lines: list[str] = []
        in_fence = False

        for line in content.splitlines():
            if _MD_FENCE_RE.match(line):
                in_fence = not in_fence
                current_lines.append(line)
                continue

            if not in_fence:
                heading_match = _MD_HEADING_RE.match(line)
                if heading_match:
                    if current_lines and any(item.strip() for item in current_lines):
                        sections.append((current_section, current_lines))
                        current_lines = []
                    level = len(heading_match.group(1))
                    title = heading_match.group(2).strip()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))
                    current_section = " > ".join(item for _, item in heading_stack)
                    current_lines.append(line)
                    continue

            current_lines.append(line)

        if current_lines and any(item.strip() for item in current_lines):
            sections.append((current_section, current_lines))

        units = [
            ParsedUnit(
                text="\n".join(lines),
                page_number=None,
                section=section,
                source_type="md",
                order=idx,
            )
            for idx, (section, lines) in enumerate(sections)
            if _has_meaningful_text("\n".join(lines))
        ]

        if not units:
            raise IngestionError(
                "EMPTY_DOCUMENT",
                "Markdown file contains no meaningful text.",
                retryable=False,
            )

        return ParseResult(units=units, page_count=None)


class TXTParser(DocumentParser):
    """Extracts plain UTF-8 text while preserving paragraph boundaries."""

    def parse(self, stream: BinaryIO) -> ParseResult:
        stream.seek(0)
        try:
            content = stream.read().decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise IngestionError(
                "INVALID_TEXT_ENCODING",
                "Text file must be valid UTF-8.",
                retryable=False,
            ) from exc

        if not _has_meaningful_text(content):
            raise IngestionError(
                "EMPTY_DOCUMENT",
                "Text file contains no meaningful text.",
                retryable=False,
            )

        return ParseResult(
            units=[
                ParsedUnit(
                    text=content,
                    page_number=None,
                    section=None,
                    source_type="txt",
                    order=0,
                )
            ],
            page_count=None,
        )


def get_parser_for_extension(extension: str) -> DocumentParser:
    """Return the local parser matching a normalized lowercase file extension."""
    ext = extension.lower()
    if ext == ".pdf":
        return PDFParser()
    if ext == ".docx":
        return DOCXParser()
    if ext == ".md":
        return MarkdownParser()
    if ext == ".txt":
        return TXTParser()
    raise IngestionError(
        "UNSUPPORTED_FILE_TYPE",
        f"Unsupported document extension '{extension}'.",
        retryable=False,
    )
