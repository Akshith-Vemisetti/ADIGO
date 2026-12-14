# ADIGO — Advanced Multi-Document RAG Research Assistant

**Current Status:** **Phase 3 — Document Upload & Asynchronous Ingestion** (Completed).  
Phase 3 implements secure multi-file upload (`.pdf`, `.docx`, `.txt`, `.md`), SHA-256 duplicate detection, local filesystem storage abstraction, Redis + ARQ background ingestion workers, conservative normalization, `BAAI/bge-small-en-v1.5` token-aware chunking, local FastEmbed dense (`384`-d Cosine) and sparse (`Qdrant/bm25` with IDF) embeddings, Qdrant `adigo_chunks` indexing, live frontend ingestion status polling, reprocessing, and cascading deletion.

> **Note:** Retrieval APIs, reranking, LangGraph workflows, and conversational RAG chat are **not implemented yet** and arrive in Phases 4–6.

---

## Locked Free Local Ingestion Stack (Phase 3)

- **Dense Embeddings**: `FastEmbed` running locally (`BAAI/bge-small-en-v1.5`, 384 dimensions, Cosine distance)
- **Sparse Embeddings**: `FastEmbed` running locally (`Qdrant/bm25` paired with Qdrant `Modifier.IDF`)
- **Vector Database**: Local Qdrant (`adigo_chunks` collection, keyword payload indexes on `user_id`, `collection_id`, `document_id`)
- **Background Queue**: Redis + `arq` worker (`adigo-worker` container sharing `/data/uploads` and `/data/fastembed_cache`)
- **File Storage**: `LocalStorageBackend` behind `StorageBackend` abstraction (25 MB/file max, 10 files/request max)
- **Parsers**: `pypdf` (PDF with page preservation & `OCR_REQUIRED` scan detection), `python-docx` (DOCX headings + tables), native Python UTF-8 Markdown & TXT

---

## API Endpoints (`/api/v1`)

### Health
- `GET /health/live` — Process liveness (`200 ok`)
- `GET /health/ready` — MongoDB, Qdrant, Redis readiness (`200 ready` / `503 degraded`)

### Authentication
- `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `POST /auth/logout-all`, `GET /auth/me`, `PATCH /auth/me`

### Knowledge Collections (Bearer Required, Strictly User-Scoped)
- `POST /collections`, `GET /collections`, `GET /collections/{collection_id}`, `PATCH /collections/{collection_id}`, `DELETE /collections/{collection_id}` (cascades Qdrant vectors, files, jobs, and documents)

### Documents & Ingestion (Bearer Required, Strictly User-Scoped)
- `POST /collections/{collection_id}/documents` — Multi-file upload (`202 Accepted` with `accepted` and per-file `rejected` items)
- `GET /collections/{collection_id}/documents` — Paginated, sortable, status-filterable document list
- `GET /documents/{document_id}` — Safe document metadata & ingestion status
- `POST /documents/{document_id}/reprocess` — Clean Qdrant vectors & re-enqueue ingestion (`202 Accepted`)
- `DELETE /documents/{document_id}` — Delete Qdrant points, stored file, jobs, document record, and decrement collection count (`204`)

---

## Running with Docker Compose

1. Copy environment template:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start the complete stack (`mongodb`, `qdrant`, `redis`, `backend`, `worker`, `frontend`):
   ```powershell
   docker compose up --build -d
   ```
3. Open `http://localhost:5173`, register/sign in, create a collection, open it, and upload `.pdf`, `.docx`, `.txt`, or `.md` files.

---

## Test, Lint, Type-Check & Build Commands

### Backend
```powershell
cd backend
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run mypy app tests
uv run pytest -v
```

### Frontend
```powershell
cd frontend
npm install
npm run lint
npm run format:check
npm run test
npm run build
npm run test:e2e   # Requires Docker stack running on localhost:5173 & localhost:8000
```

---

## Phase Roadmap

1. **Phase 1 – Project Foundation** *(Completed)*
2. **Phase 2 – Authentication & Collections** *(Completed)*
3. **Phase 3 – Document Upload & Ingestion** *(Completed)*
4. **Phase 4 – Basic Grounded RAG**
5. **Phase 5 – Advanced Retrieval**
6. **Phase 6 – LangGraph Intelligence & Guardrails**
7. **Phase 7 – Evaluation & Observability**
8. **Phase 8 – UI Refinement & Complete Product Experience**
9. **Phase 9 – Testing, Security & Optimization**
10. **Phase 10 – Deployment & Portfolio Preparation**
