"""Tests for storage, validation, parsing, cleaning, chunking, and ingestion pipeline."""

import io
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from docx import Document as DocxDocument
from pypdf import PdfWriter
from qdrant_client.http import models

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.document import ChunkingConfigSnapshot
from app.repositories.documents import DocumentRepository
from app.repositories.ingestion_jobs import IngestionJobRepository
from app.services.embeddings.base import EmbeddingProvider, SparseVectorData
from app.services.ingestion.chunker import OfflineFallbackTokenCounter, StructureAwareChunker
from app.services.ingestion.cleaner import clean_parsed_units, clean_text
from app.services.ingestion.errors import IngestionError
from app.services.ingestion.parsers import (
    DOCXParser,
    MarkdownParser,
    ParsedUnit,
    PDFParser,
    TXTParser,
)
from app.services.ingestion.pipeline import DocumentIngestionPipeline, RetryableIngestionError
from app.services.ingestion.validator import (
    FileValidationError,
    validate_stored_file_structure,
    validate_upload_metadata,
)
from app.services.storage.local import LocalStorageBackend
from app.services.vector_store.qdrant_store import QdrantVectorStore
from tests.fakes import InMemoryDatabase


def _make_blank_pdf_bytes(page_count: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_text_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a valid minimal PDF containing literal Tj text streams on each page."""
    # Construct a minimal compliant PDF with simple Helvetica Type1 font so pypdf extracts text
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"<< /Type /Catalog /Pages 2 0 R >>")
    assert catalog_id == 1
    pages_placeholder_idx = len(objects)
    add_obj(b"")  # placeholder for /Pages (2 0 R)
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in pages_text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 20 150 Td ({escaped}) Tj ET".encode("latin-1")
        content_id = add_obj(
            b"<< /Length "
            + str(len(stream_data)).encode("ascii")
            + b" >>\nstream\n"
            + stream_data
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode(
                "ascii"
            )
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_placeholder_idx] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for idx, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{idx} 0 obj\n".encode("ascii"))
        out.write(body)
        out.write(b"\nendobj\n")

    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode("ascii"))
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    out.write(trailer.encode("ascii"))
    return out.getvalue()


def _make_docx_bytes(
    paragraphs: list[tuple[str, str | None]], table_rows: list[list[str]] | None = None
) -> bytes:
    doc = DocxDocument()
    for text, style in paragraphs:
        if style:
            doc.add_paragraph(text, style=style)
        else:
            doc.add_paragraph(text)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_val in enumerate(row):
                table.cell(r_idx, c_idx).text = cell_val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic local mock EmbeddingProvider for testing pipeline without ONNX downloads."""

    def __init__(self, *, should_fail: bool = False) -> None:
        self._should_fail = should_fail
        self._counter = OfflineFallbackTokenCounter()

    @property
    def provider_name(self) -> str:
        return "fastembed"

    @property
    def dense_model_name(self) -> str:
        return "BAAI/bge-small-en-v1.5"

    @property
    def sparse_model_name(self) -> str:
        return "Qdrant/bm25"

    @property
    def dense_dimensions(self) -> int:
        return 384

    def get_token_counter(self) -> OfflineFallbackTokenCounter:
        return self._counter

    async def embed_documents(
        self, texts: list[str]
    ) -> tuple[list[list[float]], list[SparseVectorData]]:
        if self._should_fail:
            raise IngestionError("EMBEDDING_FAILED", "Transient embedding failure.", retryable=True)
        dense = [[0.1] * 384 for _ in texts]
        sparse = [SparseVectorData(indices=[1, 2], values=[0.5, 0.25]) for _ in texts]
        return dense, sparse


class TestStorageAndValidation:
    async def test_local_storage_blocks_path_traversal_and_enforces_size(
        self, tmp_path: Path
    ) -> None:
        storage = LocalStorageBackend(tmp_path / "uploads")

        with pytest.raises(AppError) as exc:
            storage.resolve_key("../escape.pdf")
        assert exc.value.code == "INVALID_STORAGE_KEY"

        async def oversized_chunks() -> AsyncIterator[bytes]:
            yield b"a" * 600
            yield b"b" * 600

        with pytest.raises(AppError) as size_exc:
            await storage.save_stream(
                user_id="user1",
                collection_id="col1",
                document_id="doc1",
                extension=".txt",
                chunks=oversized_chunks(),
                max_size_bytes=1024,
            )
        assert size_exc.value.code == "FILE_TOO_LARGE"

        async def valid_chunks() -> AsyncIterator[bytes]:
            yield b"hello "
            yield b"adigo world"

        saved = await storage.save_stream(
            user_id="user1",
            collection_id="col1",
            document_id="doc1",
            extension=".txt",
            chunks=valid_chunks(),
            max_size_bytes=1024,
        )
        assert saved.file_size_bytes == 17
        assert await storage.exists(saved.storage_key)
        assert await storage.compute_checksum(saved.storage_key) == saved.checksum_sha256
        assert await storage.delete(saved.storage_key)
        assert not await storage.exists(saved.storage_key)

    def test_upload_metadata_and_structure_validation(self) -> None:
        with pytest.raises(FileValidationError) as bad_ext:
            validate_upload_metadata(raw_filename="../../malware.exe", declared_mime_type=None)
        assert bad_ext.value.code == "UNSUPPORTED_FILE_TYPE"

        with pytest.raises(FileValidationError) as bad_mime:
            validate_upload_metadata(
                raw_filename="paper.pdf", declared_mime_type="application/x-msdownload"
            )
        assert bad_mime.value.code == "INVALID_MIME_TYPE"

        # Encrypted PDF rejected
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.encrypt("secret")
        enc_buf = io.BytesIO()
        writer.write(enc_buf)
        with pytest.raises(FileValidationError) as enc_exc:
            validate_stored_file_structure(
                stream=enc_buf,
                extension=".pdf",
                max_docx_uncompressed_bytes=10 * 1024 * 1024,
            )
        assert enc_exc.value.code == "PDF_ENCRYPTED"

        # Corrupted DOCX rejected
        with pytest.raises(FileValidationError) as bad_docx:
            validate_stored_file_structure(
                stream=io.BytesIO(b"not a zip archive"),
                extension=".docx",
                max_docx_uncompressed_bytes=10 * 1024 * 1024,
            )
        assert bad_docx.value.code == "INVALID_FILE_SIGNATURE"

        # DOCX exceeding uncompressed limit rejected (zip bomb protection)
        large_docx = _make_docx_bytes([("A " * 5000, None)])
        with pytest.raises(FileValidationError) as bomb_exc:
            validate_stored_file_structure(
                stream=io.BytesIO(large_docx),
                extension=".docx",
                max_docx_uncompressed_bytes=100,
            )
        assert bomb_exc.value.code == "DOCX_ARCHIVE_TOO_LARGE"

        # Null byte in TXT rejected
        with pytest.raises(FileValidationError) as null_exc:
            validate_stored_file_structure(
                stream=io.BytesIO(b"hello\x00world"),
                extension=".txt",
                max_docx_uncompressed_bytes=1024,
            )
        assert null_exc.value.code == "INVALID_FILE_SIGNATURE"


class TestParsingCleaningAndChunking:
    def test_pdf_parser_preserves_page_numbers_and_flags_scanned_pdfs(self) -> None:
        scanned_bytes = _make_blank_pdf_bytes(2)
        with pytest.raises(IngestionError) as ocr_exc:
            PDFParser().parse(io.BytesIO(scanned_bytes))
        assert ocr_exc.value.code == "OCR_REQUIRED"

        pdf_bytes = _make_text_pdf_bytes(
            [
                "Page one introduces hybrid dense and sparse retrieval.",
                "Page two explains reciprocal rank fusion in detail.",
            ]
        )
        result = PDFParser().parse(io.BytesIO(pdf_bytes))
        assert result.page_count == 2
        assert [u.page_number for u in result.units] == [1, 2]
        assert "hybrid dense" in result.units[0].text
        assert "reciprocal rank fusion" in result.units[1].text

    def test_docx_and_markdown_and_txt_preserve_structure_without_fake_pages(self) -> None:
        docx_bytes = _make_docx_bytes(
            [
                ("Architecture", "Heading 1"),
                ("Retrieval", "Heading 2"),
                ("ADIGO combines Qdrant dense and BM25 vectors.", None),
            ],
            table_rows=[["Component", "Role"], ["Qdrant", "Vector DB"]],
        )
        docx_res = DOCXParser().parse(io.BytesIO(docx_bytes))
        assert docx_res.page_count is None
        assert all(u.page_number is None for u in docx_res.units)
        assert any(u.section == "Architecture > Retrieval" for u in docx_res.units)
        assert any("Qdrant | Vector DB" in u.text for u in docx_res.units)

        md_bytes = (
            b"# Intro\n\nWelcome to ADIGO.\n\n```python\n# not a heading\nx = 1\n```\n\n"
            b"## Setup\n\nRun Docker."
        )
        md_res = MarkdownParser().parse(io.BytesIO(md_bytes))
        assert md_res.page_count is None
        assert [u.section for u in md_res.units] == ["Intro", "Intro > Setup"]
        assert "# not a heading" in md_res.units[0].text

        txt_res = TXTParser().parse(
            io.BytesIO(b"First paragraph.\n\nSecond paragraph with detail.")
        )
        assert txt_res.page_count is None
        assert txt_res.units[0].page_number is None

    def test_conservative_cleaning_preserves_meaningful_text(self) -> None:
        raw = "Title:   ADIGO   RAG\r\n\r\n\r\n\r\nParagraph   with\x00   numbers  42.5%.\n"
        cleaned = clean_text(raw)
        assert cleaned == "Title: ADIGO RAG\n\nParagraph with numbers 42.5%."

        pages = [
            ParsedUnit(
                text="Confidential Draft\nBody of page one is long enough.\nPage Footer",
                page_number=1,
                section=None,
                source_type="pdf",
                order=0,
            ),
            ParsedUnit(
                text="Confidential Draft\nBody of page two is long enough.\nPage Footer",
                page_number=2,
                section=None,
                source_type="pdf",
                order=1,
            ),
            ParsedUnit(
                text="Confidential Draft\nBody of page three is long enough.\nPage Footer",
                page_number=3,
                section=None,
                source_type="pdf",
                order=2,
            ),
            ParsedUnit(
                text="Confidential Draft\nBody of page four is long enough.\nPage Footer",
                page_number=4,
                section=None,
                source_type="pdf",
                order=3,
            ),
        ]
        cleaned_pages = clean_parsed_units(pages)
        assert len(cleaned_pages) == 4
        assert "Body of page one" in cleaned_pages[0].text
        assert "Confidential Draft" not in cleaned_pages[0].text

    def test_chunker_respects_page_boundaries_and_token_limits(self) -> None:
        counter = OfflineFallbackTokenCounter()
        chunker = StructureAwareChunker(
            token_counter=counter,
            chunk_size_tokens=40,
            chunk_overlap_tokens=10,
            min_chunk_tokens=5,
            model_max_tokens=50,
        )
        long_p1 = " ".join(f"alpha{i}" for i in range(60))
        long_p2 = " ".join(f"beta{i}" for i in range(30))
        units = [
            ParsedUnit(text=long_p1, page_number=1, section=None, source_type="pdf", order=0),
            ParsedUnit(text=long_p2, page_number=2, section=None, source_type="pdf", order=1),
        ]
        chunks = chunker.chunk_units(
            units=units,
            document_id="doc-1",
            user_id="user-1",
            collection_id="col-1",
            source_name="paper.pdf",
            file_type="pdf",
        )
        assert len(chunks) >= 3
        assert all(c.token_count <= 48 for c in chunks)
        p1_chunks = [c for c in chunks if c.page_number == 1]
        p2_chunks = [c for c in chunks if c.page_number == 2]
        assert p1_chunks and p2_chunks
        assert all("beta" not in c.text for c in p1_chunks)
        assert all("alpha" not in c.text for c in p2_chunks)


class TestIngestionPipeline:
    async def test_pipeline_processes_pdf_and_upserts_qdrant_vectors(
        self, test_settings: Settings, memory_db: InMemoryDatabase, mock_qdrant_client: AsyncMock
    ) -> None:
        storage = LocalStorageBackend(test_settings.STORAGE_LOCAL_ROOT)
        doc_repo = DocumentRepository(memory_db)  # type: ignore[arg-type]
        job_repo = IngestionJobRepository(memory_db)  # type: ignore[arg-type]
        vector_store = QdrantVectorStore(client=mock_qdrant_client)
        embedder = FakeEmbeddingProvider()

        doc_oid = ObjectId()
        pdf_bytes = _make_text_pdf_bytes(
            [
                "ADIGO page one describes grounded retrieval and citation tracking.",
                "ADIGO page two describes local FastEmbed vector indexing.",
            ]
        )

        async def pdf_stream() -> AsyncIterator[bytes]:
            yield pdf_bytes

        saved = await storage.save_stream(
            user_id="user-1",
            collection_id="col-1",
            document_id=str(doc_oid),
            extension=".pdf",
            chunks=pdf_stream(),
            max_size_bytes=test_settings.max_upload_file_size_bytes,
        )
        doc = await doc_repo.create(
            document_id=doc_oid,
            user_id="user-1",
            collection_id="col-1",
            original_filename="research.pdf",
            safe_storage_name=saved.safe_storage_name,
            storage_key=saved.storage_key,
            file_extension=".pdf",
            mime_type="application/pdf",
            file_size_bytes=saved.file_size_bytes,
            checksum_sha256=saved.checksum_sha256,
            embedding_provider="fastembed",
            dense_embedding_model="BAAI/bge-small-en-v1.5",
            sparse_embedding_model="Qdrant/bm25",
            embedding_dimensions=384,
            chunking_config=ChunkingConfigSnapshot(
                chunk_size_tokens=400,
                chunk_overlap_tokens=60,
                min_chunk_tokens=5,
                model_max_tokens=512,
            ),
            initial_status="queued",
        )
        job = await job_repo.create(user_id="user-1", collection_id="col-1", document_id=doc.id)

        pipeline = DocumentIngestionPipeline(
            document_repo=doc_repo,
            job_repo=job_repo,
            storage=storage,
            embedder=embedder,
            vector_store=vector_store,
            settings=test_settings,
        )
        await pipeline.process(document_id=doc.id, job_id=job.id, attempt=1, worker_id="test-w1")

        updated_doc = await doc_repo.get_by_id(doc.id)
        updated_job = await job_repo.get_by_id(job.id)
        assert updated_doc is not None and updated_doc.status == "completed"
        assert updated_doc.page_count == 2
        assert updated_doc.chunk_count == 2
        assert updated_job is not None and updated_job.status == "completed"
        mock_qdrant_client.upsert.assert_awaited()

    async def test_pipeline_cleans_partial_vectors_and_retries_transient_error(
        self, test_settings: Settings, memory_db: InMemoryDatabase, mock_qdrant_client: AsyncMock
    ) -> None:
        storage = LocalStorageBackend(test_settings.STORAGE_LOCAL_ROOT)
        doc_repo = DocumentRepository(memory_db)  # type: ignore[arg-type]
        job_repo = IngestionJobRepository(memory_db)  # type: ignore[arg-type]
        vector_store = QdrantVectorStore(client=mock_qdrant_client)

        doc_oid = ObjectId()

        async def md_stream() -> AsyncIterator[bytes]:
            yield b"# Notes\n\nEnough content words here to form a valid chunk for embedding tests."

        saved = await storage.save_stream(
            user_id="user-1",
            collection_id="col-1",
            document_id=str(doc_oid),
            extension=".md",
            chunks=md_stream(),
            max_size_bytes=test_settings.max_upload_file_size_bytes,
        )
        doc = await doc_repo.create(
            document_id=doc_oid,
            user_id="user-1",
            collection_id="col-1",
            original_filename="notes.md",
            safe_storage_name=saved.safe_storage_name,
            storage_key=saved.storage_key,
            file_extension=".md",
            mime_type="text/markdown",
            file_size_bytes=saved.file_size_bytes,
            checksum_sha256=saved.checksum_sha256,
            embedding_provider="fastembed",
            dense_embedding_model="BAAI/bge-small-en-v1.5",
            sparse_embedding_model="Qdrant/bm25",
            embedding_dimensions=384,
            chunking_config=ChunkingConfigSnapshot(
                chunk_size_tokens=400,
                chunk_overlap_tokens=60,
                min_chunk_tokens=5,
                model_max_tokens=512,
            ),
            initial_status="queued",
        )
        job = await job_repo.create(
            user_id="user-1", collection_id="col-1", document_id=doc.id, max_attempts=2
        )

        pipeline = DocumentIngestionPipeline(
            document_repo=doc_repo,
            job_repo=job_repo,
            storage=storage,
            embedder=FakeEmbeddingProvider(should_fail=True),
            vector_store=vector_store,
            settings=test_settings,
        )

        with pytest.raises(RetryableIngestionError):
            await pipeline.process(document_id=doc.id, job_id=job.id, attempt=1)
        retrying_job = await job_repo.get_by_id(job.id)
        assert retrying_job is not None and retrying_job.status == "retrying"

        # Final attempt exhausts max_attempts and marks failed
        await pipeline.process(document_id=doc.id, job_id=job.id, attempt=2)
        failed_doc = await doc_repo.get_by_id(doc.id)
        failed_job = await job_repo.get_by_id(job.id)
        assert failed_doc is not None and failed_doc.status == "failed"
        assert failed_doc.error_code == "EMBEDDING_FAILED"
        assert failed_job is not None and failed_job.status == "failed"
        mock_qdrant_client.delete.assert_awaited()

    async def test_qdrant_ensure_collection_adds_missing_file_type_index_idempotently(self) -> None:
        client = AsyncMock()
        client.collection_exists = AsyncMock(side_effect=[False, True, True])
        client.create_collection = AsyncMock(return_value=True)
        client.create_payload_index = AsyncMock(return_value=True)
        client.get_collection = AsyncMock(
            side_effect=[
                MagicMock(payload_schema={}),
                MagicMock(
                    payload_schema={
                        "user_id": object(),
                        "collection_id": object(),
                        "document_id": object(),
                    }
                ),
                MagicMock(
                    payload_schema={
                        "user_id": object(),
                        "collection_id": object(),
                        "document_id": object(),
                        "file_type": object(),
                    }
                ),
            ]
        )

        store = QdrantVectorStore(
            client=client, collection_name="adigo_chunks", dense_dimensions=384
        )

        # 1st call: collection does not exist -> creates collection + all 4 keyword indexes
        await store.ensure_collection()
        client.create_collection.assert_awaited_once()
        created_fields = [
            call.kwargs["field_name"] for call in client.create_payload_index.await_args_list
        ]
        assert created_fields == ["user_id", "collection_id", "document_id", "file_type"]
        for call in client.create_payload_index.await_args_list:
            assert call.kwargs["field_schema"] == models.PayloadSchemaType.KEYWORD

        # 2nd call: existing collection missing only file_type -> does NOT recreate collection
        client.create_collection.reset_mock()
        client.create_payload_index.reset_mock()
        await store.ensure_collection()
        client.create_collection.assert_not_called()
        assert [
            call.kwargs["field_name"] for call in client.create_payload_index.await_args_list
        ] == ["file_type"]

        # 3rd call: all 4 indexes present -> completely no-op
        client.create_payload_index.reset_mock()
        await store.ensure_collection()
        client.create_collection.assert_not_called()
        client.create_payload_index.assert_not_called()
