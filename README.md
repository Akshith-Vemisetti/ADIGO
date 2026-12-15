# ADIGO — Advanced Multi-Document RAG Research Assistant

**Current Status:** **Phase 5 — Adaptive Advanced Retrieval & Diversity-Aware Selection** (Completed).

Phase 5 upgrades ADIGO from single-shot dense retrieval to an adaptive, hybrid multi-stage retrieval pipeline: conversation-aware follow-up query rewriting, intent analysis, adaptive strategy selection (`single`, `multi_query`, `decompose`, `no_retrieval`), hybrid Qdrant dense semantic (`BAAI/bge-small-en-v1.5`) + sparse lexical (`Qdrant/bm25` with IDF) retrieval, Reciprocal Rank Fusion (`RRF_K=60`) with sub-question provenance filtering, optional local CPU cross-encoder reranking (`FastEmbed TextCrossEncoder` with `Xenova/ms-marco-MiniLM-L-6-v2`), and Final Diversity-Aware MMR (`FINAL_MMR_LAMBDA=0.70`). Based on a 22-query controlled multi-document benchmark, ADIGO ships **`RERANKER_ENABLED=false`** by default (`RRF -> Final Diversity-Aware MMR`) because it delivers higher `Recall@6` (`0.936` vs `0.897`) and `1.000` sub-question coverage at ~7.5x lower latency (`46.7 ms` vs `353.8 ms`), while keeping the local cross-encoder fully configurable when desired.

> **Important Scope Note (Phase 6+ Roadmap):**
> Phase 5 does **not** yet include LangGraph stateful loops, LLM evidence grading, corrective retrieval retries, hallucination verification loops, long-conversation summarization, or RAGAS evaluation. Those belong to Phase 6+.

---

## Architecture Summary

### Local Retrieval, Ingestion & Reranking Stack (Phases 3–5)
- **Dense Embeddings**: `FastEmbed` running locally (`BAAI/bge-small-en-v1.5`, `384` dimensions, `Cosine` distance)
- **Sparse Embeddings**: `FastEmbed` running locally (`Qdrant/bm25` with Qdrant `Modifier.IDF`) — actively queried during Phase 5 hybrid search
- **Local Cross-Encoder Reranker**: `FastEmbed TextCrossEncoder` (`Xenova/ms-marco-MiniLM-L-6-v2`, Apache 2.0, CPU-only, cached in the persistent FastEmbed Docker volume)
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

## Adaptive RAG Pipeline & Citations (Phase 5)

1. **Tenant & Document Scope:** Queries filter Qdrant strictly by `user_id`, `collection_id`, and `document_id` restricted to `status == "completed"` documents (or the user's selected completed subset).
2. **Query Planning & Follow-Up Rewriting:** Uses one bounded structured-output call on the user's selected model (`QueryPlanner`) with recent turns (stripped of citation markers and external doc context) to detect intent (`factual`, `summarization`, `comparative`, `multi_part`, `follow_up`, `conversational`), rewrite ambiguous follow-ups into `standalone_query` inside internal retrieval metadata (preserving the user's original question verbatim), and choose `single`, `multi_query` (up to `MAX_SEARCH_QUERIES=4`), `decompose` (up to `MAX_SUB_QUESTIONS=4`), or `no_retrieval` (strictly for conversational greetings). Falls back cleanly to single-query retrieval on malformed planner output.
3. **Hybrid Dense + Sparse Search:** Embeds every planned query/sub-question with `BAAI/bge-small-en-v1.5` (`DENSE_TOP_K=20`, `MIN_RETRIEVAL_SCORE=0.25`) and `Qdrant/bm25` (`SPARSE_TOP_K=20`) in parallel against named Qdrant vectors `dense` and `sparse`.
4. **Reciprocal Rank Fusion (RRF) & Deduplication:** Fuses dense and sparse ranked lists by `chunk_id` (`RRF_K=60`, `FUSION_TOP_K=30`) with `sub_question_rank_cutoff=5` so noisy lower-rank matches do not dilute sub-question provenance, plus round-robin sub-question balance.
5. **Corrected Pipeline Order — Optional Cross-Encoder Reranking Before Final MMR:**
   - **Why `RRF -> MMR -> Reranker` was replaced:** Running pure relevance reranking *after* MMR allowed overlapping high-scoring duplicates to re-cluster into top-`K`, destroying MMR diversity (`DupRate` rose from `0.083` to `0.194`) and dropping `Recall@6` (`0.944` -> `0.889`).
   - **Corrected flow when `RERANKER_ENABLED=true`:** `Dense + Sparse -> RRF -> FastEmbed TextCrossEncoder (Xenova/ms-marco-MiniLM-L-6-v2` scoring `RERANKER_CANDIDATES=15`) `-> Final Diversity-Aware MMR (FINAL_MMR_LAMBDA=0.70, selecting FINAL_CONTEXT_CHUNKS=6` using min-max normalized reranker logits for relevance, cosine similarity on stored dense vectors for diversity, unseen-document tie-breaking, and sub-question coverage preservation without forcing `< 0.15` noise) `-> Token-Budgeted Context`.
   - **Default (`RERANKER_ENABLED=false`) & Degraded Mode:** When disabled, reranking is skipped completely, `reranking_evidence` is omitted from SSE status events, and Final MMR uses normalized `fused_score` (`RRF -> Final MMR`). When enabled but local scoring throws an exception and `RERANKER_ALLOW_DEGRADED_FALLBACK=true`, ADIGO degrades safely to `RRF -> Final MMR`, records `reranker_degraded` internally, and displays a dismissible UI notice.
6. **Insufficient Evidence Guard & Grounded Context:** If no completed documents exist or zero candidates survive context budgeting (`FINAL_CONTEXT_CHUNKS=6`, `MAX_CONTEXT_TOKENS=4500`), ADIGO skips answer generation and responds with `"I couldn't find enough information in the selected documents to answer that question."`. Evidence is wrapped in XML-escaped `<source>` blocks separately from bounded conversation history (`CHAT_HISTORY_MAX_MESSAGES=8`, `CHAT_HISTORY_MAX_TOKENS=2000`) under prompt `phase5-v1`.
7. **Server-Side Citation Validation:** Extracts inline `[n]` markers, removes invalid IDs, and builds `PersistedCitation` records strictly from server-owned Qdrant metadata (`page_number` for PDFs only, `section` when available, supporting `excerpt`). Deleting a document scrubs historical citation excerpts (`source_deleted=true`) and removes the document from conversation filters while keeping assistant answer text intact. Internal retrieval diagnostics (counts, timings, standalone query, degraded flags) persist in `messages.retrieval_metadata` and are never exposed as confidence scores or leaked in normal list responses.

---

## Retrieval Evaluation Methodology & Measured Results

**Methodology ([`eval_retrieval_quality.py`](backend/scripts/eval_retrieval_quality.py)):** Evaluated deterministically with real local `BAAI/bge-small-en-v1.5`, `Qdrant/bm25`, and `Xenova/ms-marco-MiniLM-L-6-v2` across **22 manually labelled queries** (`20` answerable + `2` unsupported out-of-domain queries) and **`24` multi-document chunks** (`5` source documents) covering exact keywords, semantic paraphrases, terminology mismatches, single-doc factual questions, summarization, comparative multi-doc queries, multi-part queries, follow-up rewrites, near-duplicates, document diversity, and unsupported queries (`top_k = 6`).

| Variant | Recall@6 | MRR | nDCG@6 | DupRate | DocDiv | SubQ Cov | Ret (ms) | Rerank (ms) | Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_dense_only` | `0.913` | `0.927` | `0.863` | `0.075` | `3.40` | `0.896` | `45.3` | `0.0` | `45.3` |
| `2_dense_sparse_rrf` | `0.934` | `0.808` | `0.818` | `0.117` | `3.55` | `0.938` | `40.5` | `0.0` | `40.5` |
| `3_rrf_mmr` *(Chosen Default)* | **`0.936`** | `0.808` | `0.828` | `0.075` | `3.65` | **`1.000`** | `46.7` | `0.0` | **`46.7`** |
| `4_rrf_rerank` | `0.938` | `0.885` | `0.866` | `0.125` | `3.55` | `1.000` | `40.5` | `307.2` | `347.8` |
| `5_rrf_mmr_then_rerank` *(Rejected)* | `0.938` | `0.885` | `0.866` | `0.100` | `3.60` | `1.000` | `83.8` | `282.2` | `366.0` |
| `6_rrf_rerank_then_mmr` (`N=15, λ=0.70`) | `0.897` | `0.877` | `0.843` | `0.067` | `4.10` | `0.958` | `46.6` | `307.2` | `353.8` |

*Shortlist × Lambda Sweep for `RRF -> Reranker -> Final MMR`:*
- `N=10`: `Rec@6 = 0.919`, `MRR = 0.868`, `nDCG@6 = 0.850`, `SubQ = 0.958`, `RrMs = 76.0 ms` (`Dup 0.058` @ `λ=0.60`, `0.075` @ `λ=0.70/0.80`)
- `N=15`: `Rec@6 = 0.897`, `MRR = 0.877`, `nDCG@6 = 0.842–0.843`, `SubQ = 0.958`, `RrMs = 77.4 ms` (`Dup 0.050 / 0.067 / 0.075`, `Div = 4.10 / 4.10 / 4.05` across `λ=0.60 / 0.70 / 0.80`)
- `N=20`: `Rec@6 = 0.897`, `MRR = 0.877`, `nDCG@6 = 0.840–0.841`, `SubQ = 0.958`, `RrMs = 98.4 ms`

**Default Selection Decision:** We do **not** claim that local MS-MARCO MiniLM reranking improves overall retrieval quality on ADIGO's workload. While corrected `RRF -> Reranker -> Final MMR` improved `MRR` (`0.877` vs `0.808`), `nDCG@6` (`0.843` vs `0.828`), and `DocDiv` (`4.10` vs `3.65`), it reduced `Recall@6` (`0.897` at `N=15`, `0.919` at `N=10` vs `0.936`), dropped sub-question coverage (`0.958` vs `1.000`) because MS-MARCO single-query logits penalize single-subtopic chunks on multi-part queries, and added `76–307 ms` CPU latency. Therefore **`RERANKER_ENABLED=false`** (`RRF -> Final Diversity-Aware MMR`) is the default configuration, with `Xenova/ms-marco-MiniLM-L-6-v2` retained as an evaluated optional pipeline stage.

**Evaluation Limitations:** This controlled fixture (`22` synthetic queries over `24` short chunks) is small and cannot replace large-scale domain evaluation; furthermore, `BAAI/bge-small-en-v1.5` assigns relatively high baseline cosine similarities (`~0.63–0.65`) even on out-of-domain queries, meaning unsupported-question refusal at generation time relies on LLM evidence adherence until dedicated Phase 6 evidence grading is introduced.

---

## Streaming Protocol (`SSE`)

`POST /api/v1/conversations/{conversation_id}/messages/stream` returns `text/event-stream` with `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no`:

- `event: status` — Progressive stage events emitted strictly for executed steps: `understanding_question`, `rewriting_query` *(only when rewritten)*, `searching_documents`, `fusing_results`, `reranking_evidence` *(only when `RERANKER_ENABLED=true`)*, `diversifying_results` *(only when `FINAL_MMR_ENABLED=true`)*, and `generating_answer` (paired with `provider` & `model`)
- `event: sources` — Safe retrieved source previews
- `event: token` — Incremental text deltas `{"content": "..."}`
- `event: citations` — Validated server-side `CitationResponse[]`
- `event: done` — Canonical validated answer, citations, token usage, latency, `degraded` boolean, and IDs (frontend replaces provisional streamed text with `done.content`)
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

# Phase 5 Adaptive Retrieval, Optional Reranking & Final MMR
QUERY_PLANNING_ENABLED=true
MAX_SEARCH_QUERIES=4
MAX_SUB_QUESTIONS=4
QUERY_PLANNER_MAX_TOKENS=400

DENSE_TOP_K=20
SPARSE_TOP_K=20
RRF_K=60
FUSION_TOP_K=30

RERANKER_ENABLED=false
RERANKER_PROVIDER=fastembed
RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RERANKER_CANDIDATES=15
RERANKER_BATCH_SIZE=8
RERANKER_ALLOW_DEGRADED_FALLBACK=true

FINAL_MMR_ENABLED=true
FINAL_MMR_LAMBDA=0.70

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
uv run python scripts/eval_retrieval_quality.py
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
5. **Phase 5 – Advanced Retrieval** *(Completed: follow-up query rewriting, intent classification, multi-query, decomposition, hybrid dense + sparse BM25 + RRF, MMR diversification, local FastEmbed MiniLM reranking)*
6. **Phase 6 – LangGraph Intelligence & Guardrails** *(Completed: corrective agentic RAG, evidence grading, answer verification, bounded revision, citation gating)*
7. **Phase 7 – Free-Tier Optimization, Observability, Security, CI/CD & Deployment Preparation** *(Completed)*
8. **Phase 8 – Cloud Deployment** *(Planned — requires manual approval)*

---

## Phase 7 Architecture & Hardening

See [deploy/README.md](deploy/README.md) for the full production deployment, ARM64 compatibility, backup/restore, upgrade, and rollback guide.

### Adaptive Provider-Call Policy
- Controlled via `LLM_CALL_POLICY`, `QUERY_PLANNER_POLICY`, `EVIDENCE_GRADER_POLICY`, and `ANSWER_VERIFIER_POLICY` (`adaptive` default, `always`, or `disabled` where safe).
- **Planner fast path**: Simple standalone factual questions (no pronouns, no comparisons, no multi-part clauses, no memory dependency) skip the LLM planner call.
- **Grader fast path**: Skipped only when deterministic checks confirm tenant/collection/selected-document scope, non-empty provenance, entity/lexical coverage, no potential numeric conflict, and no prompt-injection signal.
- **Verifier fast path**: Skipped only when deterministic citation validation passes, prose segments are cited with source overlap, and no conflict, partial evidence, corrective retrieval, revision, selected-document filter, or injection signal exists.
- Reduces controlled Phase 6 provider calls from **3.92/turn** (47 calls) to **2.58/turn** (31 calls) while preserving 100% answerability classification, abstention, citation validity, and aspect coverage.

### Redis Retrieval Cache
- Caches only retrieval-stage ranked lists (`RETRIEVAL_CACHE_ENABLED=true`, `RETRIEVAL_CACHE_TTL_SECONDS=300`, `RETRIEVAL_CACHE_VERSION=phase7-v1`) — never generated answers or degraded results.
- Keys are SHA-256 digests of `user_id`, `collection_id`, collection revision token, sorted `selected_document_ids`, normalized queries, and retrieval config (no raw document text or API keys).
- Automatically invalidated via collection revision bump on document ingestion completion, reprocessing, document deletion, and collection deletion. Fails open if Redis is unavailable.

### Public Quota, Rate Limits & Provider Resilience
- Redis-backed rate limits protect `/auth/register`, `/auth/login`, `/auth/refresh`, `/auth/logout-all`, document uploads/reprocessing, and chat streaming, returning HTTP `429` with `Retry-After`.
- Configurable `PUBLIC_REGISTRATION_ENABLED`, `DEMO_MODE_ENABLED`, per-user minute/day chat limits, upload count/byte limits, and per-provider daily call budgets (`GROQ_DAILY_CALL_BUDGET`, `GEMINI_DAILY_CALL_BUDGET`).
- Auth rate limiting uses a bounded in-memory fallback when Redis is unavailable.
- Provider resilience (`ResilientLLMProvider`) adds bounded exponential backoff with jitter, `Retry-After` respect, and per-provider circuit breakers without ever auto-switching between Groq and Gemini.

### Observability & Security
- Cardinality-safe Prometheus metrics at `METRICS_PATH=/metrics` (protected by reverse proxy in production and optional `METRICS_BEARER_TOKEN`).
- Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, HSTS in production) and `TrustedHostMiddleware`.
- Non-root containers (`appuser` for backend/worker, `node` for dev frontend, `nginx-unprivileged` for prod frontend).

### Evaluation & CI/CD
- Deterministic evaluations: `uv run python scripts/eval_retrieval_quality.py`, `uv run python scripts/eval_phase6.py`, and `uv run python scripts/load_test.py`.
- Opt-in custom RAGAS-inspired quality evaluation (`RUN_LLM_QUALITY_EVAL=false` by default, not the official `ragas` package): `uv run python scripts/eval_rag_quality.py` (uses deterministic offline evaluator by default; never runs in CI).
- GitHub Actions CI (`.github/workflows/ci.yml`) runs Ruff, Mypy, Pytest (fake providers), ESLint, Prettier, Vitest, Vite build, secret scan, Compose validation, and multi-arch Docker build checks without live LLM calls.

### Known Limitations
- In-process circuit breakers and fallback auth rate-limit counters are per-worker-process when running multiple Uvicorn workers.
- ARM64 local Docker Buildx verification depends on host QEMU/Buildx availability; CI validates `linux/amd64,linux/arm64` builds.
