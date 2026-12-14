"""Conservative text cleaning and normalization preserving document structure."""

import re
from collections import Counter

from app.services.ingestion.parsers import ParsedUnit

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize line endings and whitespace conservatively without altering meaning."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        stripped_end = raw_line.rstrip()
        if not stripped_end.strip():
            cleaned_lines.append("")
            continue
        leading_len = len(stripped_end) - len(stripped_end.lstrip(" \t"))
        leading = stripped_end[:leading_len]
        body = _MULTI_SPACE_RE.sub(" ", stripped_end[leading_len:])
        cleaned_lines.append(f"{leading}{body}")

    joined = "\n".join(cleaned_lines)
    joined = _EXCESS_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def _detect_repeated_pdf_edge_lines(units: list[ParsedUnit]) -> tuple[set[str], set[str]]:
    """Conservatively detect identical short header/footer lines appearing across >=60% of pages."""
    if len(units) < 4:
        return set(), set()

    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()

    for unit in units:
        non_empty = [line.strip() for line in unit.text.splitlines() if line.strip()]
        if len(non_empty) < 3:
            continue
        first_lines[non_empty[0]] += 1
        last_lines[non_empty[-1]] += 1

    threshold = max(3, int(len(units) * 0.6))
    repeated_headers = {
        line for line, count in first_lines.items() if count >= threshold and len(line) <= 80
    }
    repeated_footers = {
        line for line, count in last_lines.items() if count >= threshold and len(line) <= 80
    }
    return repeated_headers, repeated_footers


def clean_parsed_units(units: list[ParsedUnit]) -> list[ParsedUnit]:
    """Apply conservative cleaning across parsed units, preserving pages and sections."""
    if not units:
        return []

    is_pdf = all(unit.source_type == "pdf" for unit in units)
    repeated_headers: set[str] = set()
    repeated_footers: set[str] = set()
    if is_pdf:
        repeated_headers, repeated_footers = _detect_repeated_pdf_edge_lines(units)

    cleaned_units: list[ParsedUnit] = []
    for unit in units:
        text = unit.text
        if is_pdf and (repeated_headers or repeated_footers):
            lines = text.splitlines()
            non_empty_indices = [i for i, line in enumerate(lines) if line.strip()]
            if non_empty_indices:
                first_idx = non_empty_indices[0]
                last_idx = non_empty_indices[-1]
                if lines[first_idx].strip() in repeated_headers:
                    lines[first_idx] = ""
                if last_idx != first_idx and lines[last_idx].strip() in repeated_footers:
                    lines[last_idx] = ""
                text = "\n".join(lines)

        cleaned = clean_text(text)
        if cleaned:
            cleaned_units.append(
                ParsedUnit(
                    text=cleaned,
                    page_number=unit.page_number,
                    section=unit.section,
                    source_type=unit.source_type,
                    order=unit.order,
                )
            )
    return cleaned_units
