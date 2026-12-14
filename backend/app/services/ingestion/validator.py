"""Upload validation for extensions, MIME types, signatures, and structural integrity."""

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from docx import Document as DocxDocument
from pypdf import PdfReader
from pypdf.errors import PdfReadError

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})

# Allowed client-declared MIME types per extension; empty/generic octet-stream is only
# permitted if internal signature & structure checks pass.
_ALLOWED_MIMES_BY_EXT: dict[str, frozenset[str]] = {
    ".pdf": frozenset({"application/pdf", "application/x-pdf", "application/octet-stream"}),
    ".docx": frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
            "application/octet-stream",
        }
    ),
    ".txt": frozenset({"text/plain", "application/octet-stream"}),
    ".md": frozenset(
        {"text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"}
    ),
}

_CANONICAL_MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


class FileValidationError(Exception):
    """Raised when an uploaded file fails security or structural validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ValidatedUploadMeta:
    """Normalized metadata produced after validating an uploaded file."""

    safe_display_name: str
    file_extension: str
    canonical_mime_type: str


def sanitize_original_filename(raw_filename: str | None) -> str:
    """Strip any directory components/control chars while preserving display filename."""
    if not raw_filename:
        return "unnamed"
    base = raw_filename.replace("\\", "/").split("/")[-1]
    cleaned = "".join(ch for ch in base if ord(ch) >= 32 and ch != "\x7f").strip()
    return cleaned[:255] if cleaned else "unnamed"


def validate_upload_metadata(
    *, raw_filename: str | None, declared_mime_type: str | None
) -> ValidatedUploadMeta:
    """Validate file extension and declared MIME type before streaming to disk."""
    display_name = sanitize_original_filename(raw_filename)
    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileValidationError(
            "UNSUPPORTED_FILE_TYPE",
            "Only .pdf, .docx, .txt, and .md files are supported.",
        )

    if declared_mime_type:
        normalized_mime = declared_mime_type.split(";")[0].strip().lower()
        if normalized_mime and normalized_mime not in _ALLOWED_MIMES_BY_EXT[ext]:
            raise FileValidationError(
                "INVALID_MIME_TYPE",
                f"Declared content type '{normalized_mime}' does not match '{ext}'.",
            )

    return ValidatedUploadMeta(
        safe_display_name=display_name,
        file_extension=ext,
        canonical_mime_type=_CANONICAL_MIME_BY_EXT[ext],
    )


def validate_stored_file_structure(
    *,
    stream: BinaryIO,
    extension: str,
    max_docx_uncompressed_bytes: int,
) -> None:
    """Verify file magic signature and internal structure after streaming to storage."""
    stream.seek(0)
    header = stream.read(1024)
    if not header:
        raise FileValidationError("EMPTY_FILE", "Uploaded file is empty.")

    stream.seek(0)
    if extension == ".pdf":
        _validate_pdf_structure(stream, header)
    elif extension == ".docx":
        _validate_docx_structure(stream, header, max_docx_uncompressed_bytes)
    elif extension in {".txt", ".md"}:
        _validate_text_structure(stream)
    else:
        raise FileValidationError("UNSUPPORTED_FILE_TYPE", "Unsupported file extension.")


def _validate_pdf_structure(stream: BinaryIO, header: bytes) -> None:
    if b"%PDF-" not in header:
        raise FileValidationError(
            "INVALID_FILE_SIGNATURE",
            "File content does not have a valid PDF signature.",
        )
    try:
        reader = PdfReader(stream, strict=False)
        if reader.is_encrypted:
            raise FileValidationError(
                "PDF_ENCRYPTED",
                "Encrypted or password-protected PDFs are not supported.",
            )
        if len(reader.pages) == 0:
            raise FileValidationError(
                "EMPTY_FILE",
                "PDF document contains zero pages.",
            )
    except FileValidationError:
        raise
    except (PdfReadError, Exception) as exc:
        raise FileValidationError(
            "CORRUPTED_FILE",
            "PDF file is corrupted or unreadable.",
        ) from exc


def _validate_docx_structure(
    stream: BinaryIO, header: bytes, max_docx_uncompressed_bytes: int
) -> None:
    if not header.startswith(b"PK\x03\x04"):
        raise FileValidationError(
            "INVALID_FILE_SIGNATURE",
            "File content does not have a valid DOCX archive signature.",
        )
    try:
        with zipfile.ZipFile(stream, "r") as archive:
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise FileValidationError(
                    "CORRUPTED_FILE",
                    "DOCX archive is missing required Word document entries.",
                )

            total_uncompressed = 0
            total_compressed = 0
            for info in archive.infolist():
                if info.file_size < 0 or info.compress_size < 0:
                    raise FileValidationError("CORRUPTED_FILE", "Invalid DOCX archive entry sizes.")
                total_uncompressed += info.file_size
                total_compressed += info.compress_size
                if total_uncompressed > max_docx_uncompressed_bytes:
                    raise FileValidationError(
                        "DOCX_ARCHIVE_TOO_LARGE",
                        "Decompressed DOCX content exceeds safe archive limits.",
                    )
            if total_compressed > 0 and total_uncompressed > 10 * 1024 * 1024:
                ratio = total_uncompressed / total_compressed
                if ratio > 100.0:
                    raise FileValidationError(
                        "DOCX_ARCHIVE_TOO_LARGE",
                        "DOCX compression ratio exceeds safe limits.",
                    )

        stream.seek(0)
        DocxDocument(stream)
    except FileValidationError:
        raise
    except (zipfile.BadZipFile, Exception) as exc:
        raise FileValidationError(
            "CORRUPTED_FILE",
            "DOCX file is corrupted or not a valid Word document.",
        ) from exc


def _validate_text_structure(stream: BinaryIO) -> None:
    stream.seek(0)
    try:
        while chunk := stream.read(65536):
            if b"\x00" in chunk:
                raise FileValidationError(
                    "INVALID_FILE_SIGNATURE",
                    "Text file contains binary null bytes.",
                )
        stream.seek(0)
        raw = stream.read()
        raw.decode("utf-8")
    except FileValidationError:
        raise
    except UnicodeDecodeError as exc:
        raise FileValidationError(
            "INVALID_TEXT_ENCODING",
            "Text or Markdown file must be valid UTF-8.",
        ) from exc
