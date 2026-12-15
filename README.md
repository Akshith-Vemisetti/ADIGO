# ADIGO — Advanced Multi-Document RAG Research Assistant

**Current Status:** **Phase 4 — Basic Grounded RAG Chat** (Completed).

Phase 4 delivers ADIGO's first end-to-end grounded multi-document question-answering experience using two user-selectable free cloud LLM providers (**Groq `openai/gpt-oss-120b`** and **Google Gemini `gemini-3.5-flash-lite`**), collection-scoped dense vector retrieval in Qdrant, token-budgeted citation-aware context, server-validated inline `[1]` citations, SSE streaming with stop-generation support, and persistent multi-turn conversations in MongoDB.

> **Important Scope Note (Phase 5+ Roadmap):**
> Phase 4 implements **basic dense retrieval only** against the current user question. It does **not** yet include hybrid dense + sparse BM25 query retrieval, Reciprocal Rank Fusion (RRF), MMR diversification, cross-encoder reranking, multi-query generation, query decomposition, follow-up query rewriting, LangGraph workflows, evidence grading, or conversation summarization. Phase 3 sparse `Qdrant/bm25` vectors remain indexed and untouched for Phase 5.

---

## Architecture Summary

### Local Retrieval & Ingestion Stack (Phase 3 + Phase 4)
- **Dense Embeddings**: `FastEmbed` running locally (`BAAI/bge-small-en-v1.5`, `384` dimensions, `Cosine` distance)
- **Sparse Embeddings**: `FastEmbed` running locally (`Qdrant/bm25` with Qdrant `Modifier.IDF`) — indexed during ingestion, reserved for Phase 5 hybrid search
- **Vector Database**: Local Qdrant (`adigo_chunks` collection, keyword payload indexes on `user_id`, `collection_id`, `document_id`, `file_type`)
- **Application Database**: MongoDB (`users`, `refresh_sessions`, `collections`, `documents`, `ingestion_jobs`, `conversations`, `messages`)
- **Background Queue**: Redis + `arq` worker (`adigo-worker`)
- **File Storage**: `LocalStorageBackend` (`25 MB`/file max, `10` files/request max)

### Allowlisted Cloud LLM Providers (Phase 4)
Only these two approved free-tier models are supported via official LangChain adapters (`langchain-core`, `langchain-groq`, `langchain-google-genai`):

| Provider ID | Provider Name | Model ID | Display Name | Default |
| --- | --- | --- | --- | --- |
| `groq` | Groq | `openai/gpt-oss-120b` | GPT-OSS 120B | Yes |
| `gemini` | Google Gemini | `gemini-3.5-flash-lite` | Gemini 3.5 Flash-Lite | No |

**Model Selection & Privacy Rules:**
- **Groq (`openai/gpt-oss-120b`)** is selected by default for new conversations.
- Users may choose **Gemini (`gemini-3.5-flash-lite`)** at creation or switch models later; changes affect **only future responses**, while existing assistant messages preserve their original `provider` and `model` metadata.
- **No automatic provider fallback:** if the chosen provider hits a free-tier rate limit or error, ADIGO reports a normalized safe error and lets the user choose the alternative model explicitly.
- **Cloud processing notice:** only retrieved source excerpts (plus bounded recent conversation turns) are sent to the user's selected cloud LLM provider; never API keys or full unretrieved documents.

---

## Grounded RAG Pipeline & Citations

1. **Tenant & Document Scope:** Queries filter Qdrant strictly by `user_id`, `collection_id`, and `document_id` restricted to `status == "completed"` documents (or the user's selected completed subset).
2. **Dense Retrieval:** Embeds the current question with `BAAI/bge-small-en-v1.5` and searches Qdrant's named `dense` vector (`RETRIEVAL_TOP_K=8`, `MIN_RETRIEVAL_SCORE=0.25`).
3. **Insufficient Evidence Guard:** If no completed documents exist or zero chunks meet `MIN_RETRIEVAL_SCORE`, ADIGO skips calling the cloud LLM and responds directly with `"I couldn't find enough information in the selected documents to answer that question."`.
4. **Context Construction:** Deduplicates chunks and formats XML-escaped `<source id="1" document="..." page="..." section="...">` blocks within `FINAL_CONTEXT_CHUNKS=6` and `MAX_CONTEXT_TOKENS=4500`. Document content is treated strictly as untrusted evidence, never system instructions.
5. **Bounded History:** Includes at most `CHAT_HISTORY_MAX_MESSAGES=8` and `CHAT_HISTORY_MAX_TOKENS=2000` of recent completed messages separately from `<sources>` and `<question>`.
6. **Grounding Prompt & Output Settings:** Versioned prompt (`phase4-v1`) enforces evidence-only answers, inline `[n]` markers, Markdown formatting without raw HTML, and no hidden reasoning traces (`LLM_TEMPERATURE=0.1`, `LLM_MAX_OUTPUT_TOKENS=1200`, `LLM_TIMEOUT_SECONDS=60`).
7. **Server-Side Citation Validation:** Extracts inline `[n]` markers, removes invalid IDs, and builds `PersistedCitation` records strictly from server-owned Qdrant metadata (`page_number` for PDFs only, `section` when available, supporting `excerpt`). Deleting a document scrubs historical citation excerpts (`source_deleted=true`) and removes the document from conversation filters while keeping assistant answer text intact.

---

## Streaming Protocol (`SSE`)

`POST /api/v1/conversations/{conversation_id}/messages/stream` returns `text/event-stream` with `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no`:

- `event: status` — `{"stage": "retrieving"}` or `{"stage": "generating", "provider": "...", "model": "..."}`
- `event: sources` — Safe retrieved source previews
- `event: token` — Incremental text deltas `{"content": "..."}`
- `event: citations` — Validated server-side `CitationResponse[]`
- `event: done` — Canonical validated answer, citations, token usage, latency, and IDs (frontend replaces provisional streamed text with `done.content`)
- `event: error` — Safe normalized codes (`PROVIDER_NOT_CONFIGURED`, `PROVIDER_AUTHENTICATION_FAILED`, `PROVIDER_RATE_LIMITED`, `PROVIDER_UNAVAILABLE`, `PROVIDER_TIMEOUT`, `MODEL_UNAVAILABLE`, `GENERATION_FAILED`)

Clients send a `client_message_id` for idempotent retry handling and may cancel generation mid-stream via `AbortController` (persisting `status="cancelled"`).

---

## API Endpoints (`/api/v1`)

### Health & Auth & Collections & Documents
- `GET /health/live`, `GET /health/ready`
- `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `POST /auth/logout-all`, `GET /auth/me`, `PATCH /auth/me`
- `POST /collections`, `GET /collections`, `GET /collections/{collection_id}`, `PATCH /collections/{collection_id}`, `DELETE /collections/{collection_id}` (cascades vectors, files, jobs, documents, conversations, and messages)
- `POST /collections/{collection_id}/documents`, `GET /collections/{collection_id}/documents`, `GET /documents/{document_id}`, `POST /documents/{document_id}/reprocess`, `DELETE /documents/{document_id}`

### LLM Registry & Conversations & Chat (Phase 4, Bearer Required)
- `GET /llm/models` — Allowlisted models & safe `configured` status (never leaks API keys)
- `GET /conversations` — User's recent conversations across collections
- `GET /collections/{collection_id}/conversations` — Paginated collection conversations
- `POST /collections/{collection_id}/conversations` — Create conversation (validates collection, model, and completed-document filter)
- `GET /conversations/{conversation_id}` — Get conversation metadata
- `PATCH /conversations/{conversation_id}` — Rename, switch model for future responses, or update selected documents
- `DELETE /conversations/{conversation_id}` — Delete conversation and its messages (leaves documents/vectors intact)
- `GET /conversations/{conversation_id}/messages` — Paginated chronological message history with citations
- `POST /conversations/{conversation_id}/messages/stream` — Submit question and stream grounded SSE response

---

## Environment Configuration

Copy `.env.example` to `.env` (never commit `.env`) and add your free-tier API keys:

```env
DEFAULT_LLM_PROVIDER=groq
GROQ_MODEL=openai/gpt-oss-120b
GEMINI_MODEL=gemini-3.5-flash-lite
GROQ_API_KEY=
GEMINI_API_KEY=

LLM_TEMPERATURE=0.1
LLM_MAX_OUTPUT_TOKENS=1200
LLM_TIMEOUT_SECONDS=60

RETRIEVAL_TOP_K=8
FINAL_CONTEXT_CHUNKS=6
MAX_CONTEXT_TOKENS=4500
MIN_RETRIEVAL_SCORE=0.25

CHAT_HISTORY_MAX_MESSAGES=8
CHAT_HISTORY_MAX_TOKENS=2000

RUN_LIVE_LLM_TESTS=false
```

API keys are passed into the `backend` container only at runtime and are never bundled into Docker images or frontend assets.

---

## Running with Docker Compose

1. Copy environment template and configure `GROQ_API_KEY` and/or `GEMINI_API_KEY` in `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Start the full stack (`mongodb`, `qdrant`, `redis`, `backend`, `worker`, `frontend`):
   ```powershell
   docker compose up --build -d
   ```
3. Open `http://localhost:5173`, register/sign in, create a collection, upload documents, wait for `Completed` ingestion, and click **Open Chat**.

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
To run opt-in live provider integration verification against the running Docker backend (consumes minimal free-tier quota):
```powershell
$env:RUN_LIVE_LLM_TESTS="true"
uv run pytest tests/test_live_llm_rag.py -v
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
4. **Phase 4 – Basic Grounded RAG** *(Completed)*
5. **Phase 5 – Advanced Retrieval** *(Next: follow-up query rewriting, classification, multi-query, decomposition, hybrid dense + sparse RRF, MMR, reranking)*
6. **Phase 6 – LangGraph Intelligence & Guardrails**
7. **Phase 7 – Evaluation & Observability**
8. **Phase 8 – UI Refinement & Complete Product Experience**
9. **Phase 9 – Testing, Security & Optimization**
10. **Phase 10 – Deployment & Portfolio Preparation**
