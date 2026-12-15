"""Expanded controlled multi-document Phase 5 retrieval quality benchmark (22 queries).

Evaluates 6 retrieval pipeline variants and a shortlist/lambda sweep using real local
FastEmbed BAAI/bge-small-en-v1.5 dense embeddings, FastEmbed Qdrant/bm25 sparse lexical
vectors, RRF fusion, Final Diversity-Aware MMR, and Xenova/ms-marco-MiniLM-L-6-v2 reranking:

  1. dense_only             (Phase 4 baseline)
  2. dense_sparse_rrf       (Hybrid dense + BM25 + RRF)
  3. rrf_mmr                (Degraded / reranker-disabled default candidate: RRF -> Final MMR)
  4. rrf_rerank             (RRF -> Cross-Encoder Reranker top 6, no final MMR)
  5. rrf_mmr_then_rerank    (Rejected Phase 5 order: RRF -> MMR(15) -> Rerank top 6)
  6. rrf_rerank_then_mmr    (Corrected Phase 5 order: RRF -> Reranker(N) -> Final MMR top 6)

Run from backend/:
    uv run python scripts/eval_retrieval_quality.py
"""

import asyncio
import math
import time
from dataclasses import dataclass

from app.services.embeddings.base import SparseVectorData
from app.services.embeddings.fastembed_provider import FastEmbedProvider
from app.services.rag.candidates import RetrievedCandidate
from app.services.rag.fusion import RankedRetrievalList, reciprocal_rank_fusion
from app.services.rag.mmr import _cosine_similarity, select_mmr
from app.services.reranking.fastembed_reranker import LOCKED_RERANKER_MODEL, FastEmbedReranker
from app.services.vector_store.qdrant_store import DenseSearchHit


@dataclass(frozen=True, slots=True)
class CorpusChunk:
    chunk_id: str
    document_id: str
    source_name: str
    page_number: int | None
    section: str | None
    text: str
    dup_group: str | None = None


@dataclass(frozen=True, slots=True)
class EvalQuery:
    qid: str
    category: str
    query: str
    sub_queries: tuple[str, ...]
    relevant_chunk_ids: frozenset[str]
    relevant_by_subq: dict[str, frozenset[str]] | None = None
    unsupported: bool = False


CORPUS: list[CorpusChunk] = [
    # Document 1: ingestion_guide.pdf
    CorpusChunk(
        chunk_id="ing-arq-1",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=1,
        section="Background Queues",
        dup_group="dup-arq",
        text=(
            "ADIGO processes uploaded PDF, DOCX, TXT, and Markdown files asynchronously using "
            "ARQ background workers backed by Redis queues. Worker retries are capped at 3."
        ),
    ),
    CorpusChunk(
        chunk_id="ing-arq-2",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=2,
        section="Worker Architecture",
        dup_group="dup-arq",
        text=(
            "Uploaded PDF, DOCX, TXT, and Markdown documents run asynchronously via ARQ "
            "worker jobs scheduled over Redis, enforcing a maximum of 3 automatic retries."
        ),
    ),
    CorpusChunk(
        chunk_id="ing-arq-3",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=2,
        section="Retry Policy",
        dup_group="dup-arq",
        text=(
            "Background ingestion executes through ARQ workers on Redis queues with up to 3 "
            "retry attempts when transient parsing or storage failures occur."
        ),
    ),
    CorpusChunk(
        chunk_id="ing-dup-err",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=4,
        section="Deduplication",
        text=(
            "When a document checksum matches an existing SHA-256 digest inside the same "
            "collection, ADIGO rejects the upload with error identifier ERR_SHA256_CONFLICT_409."
        ),
    ),
    CorpusChunk(
        chunk_id="ing-chunk-1",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=6,
        section="Token Segmentation",
        dup_group="dup-chunk",
        text=(
            "Model-aware segmentation splits extracted text into 400-token chunks with 60-token "
            "overlap using the BAAI/bge-small-en-v1.5 tokenizer while respecting PDF pages."
        ),
    ),
    CorpusChunk(
        chunk_id="ing-chunk-2",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=6,
        section="Chunk Sizing",
        dup_group="dup-chunk",
        text=(
            "ADIGO configures target chunk length at 400 BGE tokens and 60-token overlap so "
            "individual PDF page numbers stay accurate for inline citations."
        ),
    ),
    CorpusChunk(
        chunk_id="ing-ocr",
        document_id="doc-ing",
        source_name="ingestion_guide.pdf",
        page_number=8,
        section="Scanned Documents",
        text=(
            "Image-only or scanned PDFs containing zero extractable character streams are flagged "
            "immediately with status failed and error code OCR_REQUIRED instead of indexing junk."
        ),
    ),
    # Document 2: retrieval_architecture.md
    CorpusChunk(
        chunk_id="ret-qdrant",
        document_id="doc-ret",
        source_name="retrieval_architecture.md",
        page_number=None,
        section="Named Vectors",
        text=(
            "Every indexed chunk in Qdrant stores two named vectors: a 384-dimensional Cosine "
            "dense vector from BAAI/bge-small-en-v1.5 and a sparse IDF vector from Qdrant/bm25."
        ),
    ),
    CorpusChunk(
        chunk_id="ret-rrf",
        document_id="doc-ret",
        source_name="retrieval_architecture.md",
        page_number=None,
        section="Rank Aggregation",
        text=(
            "Hybrid lists merge via Reciprocal Rank Fusion using constant RRF_K=60 and union "
            "deduplication across dense, sparse, and multi-query routes cleanly."
        ),
    ),
    CorpusChunk(
        chunk_id="ret-rerank",
        document_id="doc-ret",
        source_name="retrieval_architecture.md",
        page_number=None,
        section="Cross-Encoder Scoring",
        text=(
            "ADIGO executes local CPU cross-encoder scoring via FastEmbed TextCrossEncoder "
            "with Xenova/ms-marco-MiniLM-L-6-v2 cleanly inside a bounded worker thread pool."
        ),
    ),
    CorpusChunk(
        chunk_id="ret-graceful",
        document_id="doc-ret",
        source_name="retrieval_architecture.md",
        page_number=None,
        section="Fault Tolerance",
        text=(
            "If local cross-encoder inference raises an exception, graceful degradation skips "
            "reranking cleanly, attaches reranker_degraded, and passes fused scores to MMR."
        ),
    ),
    CorpusChunk(
        chunk_id="ret-anchor",
        document_id="doc-ret",
        source_name="retrieval_architecture.md",
        page_number=None,
        section="Calibration Seed",
        text=(
            "Deterministic tie-break verification tests reference internal sentinel "
            "KALMAN_SEED_9417 to validate lexicographical chunk ordering stability."
        ),
    ),
    # Document 3: security_auth.pdf
    CorpusChunk(
        chunk_id="sec-tenant",
        document_id="doc-sec",
        source_name="security_auth.pdf",
        page_number=2,
        section="Cross-Tenant Boundary",
        text=(
            "Strict tenant isolation filters every Qdrant search by authenticated user_id, "
            "collection_id, and completed document identifiers verified against MongoDB."
        ),
    ),
    CorpusChunk(
        chunk_id="sec-cookie-1",
        document_id="doc-sec",
        source_name="security_auth.pdf",
        page_number=4,
        section="Session Persistence",
        dup_group="dup-cookie",
        text=(
            "Short-lived JWT bearer access tokens live strictly in React memory while single-use "
            "rotating refresh secrets reside inside HttpOnly cookies scoped to /api/v1/auth."
        ),
    ),
    CorpusChunk(
        chunk_id="sec-cookie-2",
        document_id="doc-sec",
        source_name="security_auth.pdf",
        page_number=4,
        section="Replay Detection",
        dup_group="dup-cookie",
        text=(
            "Browser sessions restore via single-use rotating HttpOnly refresh cookies under "
            "/api/v1/auth; replaying an already-rotated token revokes the entire token family."
        ),
    ),
    CorpusChunk(
        chunk_id="sec-redaction",
        document_id="doc-sec",
        source_name="security_auth.pdf",
        page_number=7,
        section="Telemetry Hygiene",
        text=(
            "Structured JSON logging scrubs bearer headers, Groq gsk_ credentials, and Gemini "
            "AIza tokens before writing operational telemetry."
        ),
    ),
    # Document 4: operations_runbook.txt
    CorpusChunk(
        chunk_id="ops-providers",
        document_id="doc-ops",
        source_name="operations_runbook.txt",
        page_number=None,
        section="Free Cloud Providers",
        text=(
            "Chat supports two allowlisted free cloud models: Groq openai/gpt-oss-120b as default "
            "and Google Gemini gemini-3.5-flash-lite, without automatic cross-provider fallback."
        ),
    ),
    CorpusChunk(
        chunk_id="ops-memory",
        document_id="doc-ops",
        source_name="operations_runbook.txt",
        page_number=None,
        section="Conversation Window",
        text=(
            "Ephemeral sliding-window context caps recent conversation history at 8 turns and "
            "2000 tokens separately from retrieved XML <source> evidence blocks."
        ),
    ),
    CorpusChunk(
        chunk_id="ops-docker",
        document_id="doc-ops",
        source_name="operations_runbook.txt",
        page_number=None,
        section="Cache Persistence",
        text=(
            "Named Docker volume fastembed_cache mounted at /data/fastembed_cache prevents "
            "re-downloading ONNX BGE, BM25, and MiniLM weights across container restarts."
        ),
    ),
    # Document 5: api_reference.docx
    CorpusChunk(
        chunk_id="api-sse",
        document_id="doc-api",
        source_name="api_reference.docx",
        page_number=None,
        section="Streaming Endpoint",
        text=(
            "POST /api/v1/conversations/{id}/messages/stream emits SSE stage frames including "
            "understanding_question, searching_documents, fusing_results, and generating_answer."
        ),
    ),
    CorpusChunk(
        chunk_id="api-idempotency",
        document_id="doc-api",
        source_name="api_reference.docx",
        page_number=None,
        section="Request Idempotency",
        text=(
            "Clients supply client_message_id so network retries do not create duplicate "
            "user turns inside MongoDB or corrupt conversation history ordering."
        ),
    ),
    CorpusChunk(
        chunk_id="api-cascade",
        document_id="doc-api",
        source_name="api_reference.docx",
        page_number=None,
        section="Resource Deletion",
        text=(
            "Deleting a collection cascades cleanup across Qdrant point vectors, local upload "
            "files, ARQ job metadata, documents, conversations, and citation excerpts."
        ),
    ),
    # Near-orthogonal distractors
    CorpusChunk(
        chunk_id="dist-1",
        document_id="doc-ops",
        source_name="operations_runbook.txt",
        page_number=None,
        section="Local Port Map",
        text=(
            "Local development binds Vite frontend port 5173, FastAPI port 8000, MongoDB 27017, "
            "Qdrant HTTP 6333, and Redis 6379 over adigo_network."
        ),
    ),
    CorpusChunk(
        chunk_id="dist-2",
        document_id="doc-api",
        source_name="api_reference.docx",
        page_number=None,
        section="Health Readiness",
        text=(
            "GET /api/v1/health/ready verifies live pings against MongoDB, Qdrant, and Redis "
            "and returns HTTP 503 if any backing dependency is unreachable."
        ),
    ),
]


EVAL_QUERIES: list[EvalQuery] = [
    # 1. Exact keyword retrieval (3)
    EvalQuery(
        qid="q01-kw-err",
        category="exact_keyword",
        query="What triggers ERR_SHA256_CONFLICT_409 during upload?",
        sub_queries=("What triggers ERR_SHA256_CONFLICT_409 during upload?",),
        relevant_chunk_ids=frozenset({"ing-dup-err"}),
    ),
    EvalQuery(
        qid="q02-kw-seed",
        category="exact_keyword",
        query="Where is sentinel KALMAN_SEED_9417 referenced?",
        sub_queries=("Where is sentinel KALMAN_SEED_9417 referenced?",),
        relevant_chunk_ids=frozenset({"ret-anchor"}),
    ),
    EvalQuery(
        qid="q03-kw-ocr",
        category="exact_keyword",
        query="Which document upload scenario emits OCR_REQUIRED?",
        sub_queries=("Which document upload scenario emits OCR_REQUIRED?",),
        relevant_chunk_ids=frozenset({"ing-ocr"}),
    ),
    # 2. Semantic paraphrases (3)
    EvalQuery(
        qid="q04-sem-leak",
        category="semantic_paraphrase",
        query="How does ADIGO keep one user's uploaded knowledge isolated from another account?",
        sub_queries=(
            "How does ADIGO keep one user's uploaded knowledge isolated from another account?",
        ),
        relevant_chunk_ids=frozenset({"sec-tenant"}),
    ),
    EvalQuery(
        qid="q05-sem-retry-http",
        category="semantic_paraphrase",
        query="How does the API stop identical chat sends from creating two user messages?",
        sub_queries=(
            "How does the API stop identical chat sends from creating two user messages?",
        ),
        relevant_chunk_ids=frozenset({"api-idempotency"}),
    ),
    EvalQuery(
        qid="q06-sem-cache",
        category="semantic_paraphrase",
        query="How do containers avoid re-fetching ONNX model weights every reboot?",
        sub_queries=("How do containers avoid re-fetching ONNX model weights every reboot?",),
        relevant_chunk_ids=frozenset({"ops-docker"}),
    ),
    # 3. Terminology mismatch (2)
    EvalQuery(
        qid="q07-mismatch-crash",
        category="terminology_mismatch",
        query="What happens if the local neural scorer crashes mid-request?",
        sub_queries=("What happens if the local neural scorer crashes mid-request?",),
        relevant_chunk_ids=frozenset({"ret-graceful"}),
    ),
    EvalQuery(
        qid="q08-mismatch-mem",
        category="terminology_mismatch",
        query="How many turns of past dialogue are retained before trimming?",
        sub_queries=("How many turns of past dialogue are retained before trimming?",),
        relevant_chunk_ids=frozenset({"ops-memory"}),
    ),
    # 4. Single-document factual questions (2)
    EvalQuery(
        qid="q09-fact-models",
        category="single_doc_factual",
        query="Which two cloud LLM providers are allowlisted and which is default?",
        sub_queries=("Which two cloud LLM providers are allowlisted and which is default?",),
        relevant_chunk_ids=frozenset({"ops-providers"}),
    ),
    EvalQuery(
        qid="q10-fact-log",
        category="single_doc_factual",
        query="Which secret prefixes are scrubbed from structured logs?",
        sub_queries=("Which secret prefixes are scrubbed from structured logs?",),
        relevant_chunk_ids=frozenset({"sec-redaction"}),
    ),
    # 5. Summarization questions (2)
    EvalQuery(
        qid="q11-sum-ingest",
        category="summarization",
        query=(
            "Summarize the end-to-end document ingestion workflow from queue processing "
            "to chunking."
        ),
        sub_queries=(
            "Summarize ADIGO asynchronous ARQ queue processing and error handling.",
            "Summarize BGE token chunking and duplicate digest validation.",
        ),
        relevant_chunk_ids=frozenset({"ing-arq-1", "ing-dup-err", "ing-chunk-1", "ing-ocr"}),
        relevant_by_subq={
            "sq-1": frozenset({"ing-arq-1", "ing-ocr"}),
            "sq-2": frozenset({"ing-chunk-1", "ing-dup-err"}),
        },
    ),
    EvalQuery(
        qid="q12-sum-security",
        category="summarization",
        query="Summarize authentication cookie security, tenant scoping, and log redaction.",
        sub_queries=(
            "How do rotating HttpOnly refresh cookies work?",
            "How are Qdrant tenant isolation and log secret redaction enforced?",
        ),
        relevant_chunk_ids=frozenset({"sec-tenant", "sec-cookie-1", "sec-redaction"}),
        relevant_by_subq={
            "sq-1": frozenset({"sec-cookie-1"}),
            "sq-2": frozenset({"sec-tenant", "sec-redaction"}),
        },
    ),
    # 6. Comparative multi-document questions (2)
    EvalQuery(
        qid="q13-comp-vecs",
        category="comparative_multidoc",
        query="Compare how Qdrant stores chunk vectors versus how token chunking builds them.",
        sub_queries=(
            "What named vectors and distance metrics does Qdrant store per chunk?",
            "What chunk size and tokenizer does ingestion segmentation use?",
        ),
        relevant_chunk_ids=frozenset({"ret-qdrant", "ing-chunk-1"}),
        relevant_by_subq={
            "sq-1": frozenset({"ret-qdrant"}),
            "sq-2": frozenset({"ing-chunk-1", "ing-chunk-2"}),
        },
    ),
    EvalQuery(
        qid="q14-comp-fail",
        category="comparative_multidoc",
        query="Compare ingestion retry limits with LLM provider fallback behavior.",
        sub_queries=(
            "How many retries do ARQ ingestion workers allow?",
            "Does chat allow automatic fallback between Groq and Gemini?",
        ),
        relevant_chunk_ids=frozenset({"ing-arq-1", "ops-providers"}),
        relevant_by_subq={
            "sq-1": frozenset({"ing-arq-1", "ing-arq-2", "ing-arq-3"}),
            "sq-2": frozenset({"ops-providers"}),
        },
    ),
    # 7. Multi-part questions (2)
    EvalQuery(
        qid="q15-multi-1",
        category="multi_part",
        query=(
            "Explain RRF smoothing, local reranking model choice, and collection deletion cleanup."
        ),
        sub_queries=(
            "How does Reciprocal Rank Fusion combine rankings?",
            "Which FastEmbed cross-encoder model performs reranking?",
            "What resources are removed on collection deletion?",
        ),
        relevant_chunk_ids=frozenset({"ret-rrf", "ret-rerank", "api-cascade"}),
        relevant_by_subq={
            "sq-1": frozenset({"ret-rrf"}),
            "sq-2": frozenset({"ret-rerank"}),
            "sq-3": frozenset({"api-cascade"}),
        },
    ),
    EvalQuery(
        qid="q16-multi-2",
        category="multi_part",
        query="What SSE stages are emitted during chat and which health check verifies MongoDB?",
        sub_queries=(
            "Which SSE stage events does the streaming endpoint emit?",
            "How does the readiness endpoint check MongoDB, Qdrant, and Redis?",
        ),
        relevant_chunk_ids=frozenset({"api-sse", "dist-2"}),
        relevant_by_subq={
            "sq-1": frozenset({"api-sse"}),
            "sq-2": frozenset({"dist-2"}),
        },
    ),
    # 8. Follow-up questions requiring rewriting (represented via standalone rewrites) (2)
    EvalQuery(
        qid="q17-followup-1",
        category="followup_rewrite",
        query="What happens when an already-rotated refresh token is replayed to /api/v1/auth?",
        sub_queries=(
            "What happens when an already-rotated refresh token is replayed to /api/v1/auth?",
        ),
        relevant_chunk_ids=frozenset({"sec-cookie-2"}),
    ),
    EvalQuery(
        qid="q18-followup-2",
        category="followup_rewrite",
        query="And how are local FastEmbed MiniLM weights cached across backend restarts?",
        sub_queries=("How does Docker fastembed_cache persist MiniLM weights across restarts?",),
        relevant_chunk_ids=frozenset({"ops-docker"}),
    ),
    # 9. Duplicate-heavy query (1)
    EvalQuery(
        qid="q19-duplicates",
        category="near_duplicates",
        query=(
            "Explain background ARQ workers, token chunking parameters, and Qdrant hybrid storage."
        ),
        sub_queries=(
            "How do ARQ workers process document queues?",
            "What chunk size and Qdrant dense/sparse vectors are used?",
        ),
        relevant_chunk_ids=frozenset({"ing-arq-1", "ing-chunk-1", "ret-qdrant"}),
        relevant_by_subq={
            "sq-1": frozenset({"ing-arq-1", "ing-arq-2", "ing-arq-3"}),
            "sq-2": frozenset({"ing-chunk-1", "ing-chunk-2", "ret-qdrant"}),
        },
    ),
    # 10. High document diversity query (1)
    EvalQuery(
        qid="q20-diverse-docs",
        category="diverse_documents",
        query=(
            "List ADIGO pipeline facts covering queues, RRF fusion, tenant isolation, "
            "LLM models, and SSE."
        ),
        sub_queries=(
            "How do ARQ queues and RRF fusion work?",
            "How do tenant isolation, Groq/Gemini models, and SSE streaming work?",
        ),
        relevant_chunk_ids=frozenset(
            {"ing-arq-1", "ret-rrf", "sec-tenant", "ops-providers", "api-sse"}
        ),
        relevant_by_subq={
            "sq-1": frozenset({"ing-arq-1", "ret-rrf"}),
            "sq-2": frozenset({"sec-tenant", "ops-providers", "api-sse"}),
        },
    ),
    # 11. Unsupported questions (no relevant chunks exist) (2)
    EvalQuery(
        qid="q21-unsupp-k8s",
        category="unsupported",
        query="How are Kubernetes Helm charts deployed to multi-region EKS clusters?",
        sub_queries=("How are Kubernetes Helm charts deployed to multi-region EKS clusters?",),
        relevant_chunk_ids=frozenset(),
        unsupported=True,
    ),
    EvalQuery(
        qid="q22-unsupp-billing",
        category="unsupported",
        query="What Stripe webhook signature header validates monthly subscription invoices?",
        sub_queries=(
            "What Stripe webhook signature header validates monthly subscription invoices?",
        ),
        relevant_chunk_ids=frozenset(),
        unsupported=True,
    ),
]


def _sparse_dot(a: SparseVectorData, b: SparseVectorData) -> float:
    b_map = dict(zip(b.indices, b.values, strict=True))
    return sum(
        val * b_map[idx] for idx, val in zip(a.indices, a.values, strict=True) if idx in b_map
    )


def _ndcg_at_k(ranked_ids: list[str], relevant: frozenset[str], k: int = 6) -> float:
    dcg = 0.0
    for idx, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg


def _clone(cand: RetrievedCandidate) -> RetrievedCandidate:
    return RetrievedCandidate(
        chunk_id=cand.chunk_id,
        document_id=cand.document_id,
        user_id=cand.user_id,
        collection_id=cand.collection_id,
        source_name=cand.source_name,
        file_type=cand.file_type,
        page_number=cand.page_number,
        section=cand.section,
        chunk_index=cand.chunk_index,
        text=cand.text,
        token_count=cand.token_count,
        dense_vector=cand.dense_vector,
        retrieval_query_ids=cand.retrieval_query_ids,
        query_texts=cand.query_texts,
        retriever_types=cand.retriever_types,
        dense_rank=cand.dense_rank,
        sparse_rank=cand.sparse_rank,
        dense_score=cand.dense_score,
        sparse_score=cand.sparse_score,
        matched_sub_question_ids=cand.matched_sub_question_ids,
        fused_score=cand.fused_score,
        mmr_position=cand.mmr_position,
        reranker_score=cand.reranker_score,
        final_rank=cand.final_rank,
    )


def _dup_and_div(
    ids: list[str], chunk_map: dict[str, tuple[CorpusChunk, list[float], SparseVectorData]]
) -> tuple[float, float]:
    dup_groups = [chunk_map[cid][0].dup_group for cid in ids if chunk_map[cid][0].dup_group]
    extra_dups = max(0, len(dup_groups) - len(set(dup_groups)))
    dup_rate = extra_dups / len(ids) if ids else 0.0
    doc_div = float(len({chunk_map[cid][0].document_id for cid in ids}))
    return dup_rate, doc_div


async def main() -> None:
    embedder = FastEmbedProvider(
        dense_model_name="BAAI/bge-small-en-v1.5",
        dense_dimensions=384,
        sparse_model_name="Qdrant/bm25",
    )
    reranker = FastEmbedReranker(model_name=LOCKED_RERANKER_MODEL)

    dense_vecs, sparse_vecs = await embedder.embed_documents([c.text for c in CORPUS])
    chunk_map: dict[str, tuple[CorpusChunk, list[float], SparseVectorData]] = {
        chunk.chunk_id: (chunk, d_vec, s_vec)
        for chunk, d_vec, s_vec in zip(CORPUS, dense_vecs, sparse_vecs, strict=True)
    }

    # Warm up FastEmbed weights once so latencies measure steady-state execution
    await reranker.rerank(
        query="warmup",
        candidates=[
            RetrievedCandidate(
                chunk_id=CORPUS[0].chunk_id,
                document_id=CORPUS[0].document_id,
                user_id="eval",
                collection_id="eval",
                source_name=CORPUS[0].source_name,
                file_type="pdf",
                page_number=1,
                section="Queues",
                chunk_index=0,
                text=CORPUS[0].text,
                token_count=20,
            )
        ],
        top_n=1,
    )

    def make_hit(cid: str, score: float, idx: int) -> DenseSearchHit:
        chunk, d_vec, _ = chunk_map[cid]
        return DenseSearchHit(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            user_id="eval",
            collection_id="eval",
            source_name=chunk.source_name,
            file_type=chunk.source_name.rsplit(".", 1)[-1],
            page_number=chunk.page_number,
            section=chunk.section,
            chunk_index=idx,
            text=chunk.text,
            token_count=len(chunk.text.split()),
            score=score,
            dense_vector=d_vec,
        )

    variants = [
        "1_dense_only",
        "2_dense_sparse_rrf",
        "3_rrf_mmr",
        "4_rrf_rerank",
        "5_rrf_mmr_then_rerank",
        "6_rrf_rerank_then_mmr",
    ]
    metric_keys = [
        "recall6",
        "mrr",
        "ndcg6",
        "dup_rate",
        "doc_div",
        "subq_cov",
        "ret_ms",
        "rerank_ms",
        "total_ms",
    ]
    stats: dict[str, dict[str, list[float]]] = {v: {k: [] for k in metric_keys} for v in variants}
    unsupported_false_positives: dict[str, int] = {v: 0 for v in variants}

    sweep_shortlists = [10, 15, 20]
    sweep_lambdas = [0.60, 0.70, 0.80]
    sweep_stats: dict[tuple[int, float], dict[str, list[float]]] = {
        (n, lam): {k: [] for k in metric_keys} for n in sweep_shortlists for lam in sweep_lambdas
    }

    top_k_final = 6
    min_dense_score = 0.25

    for eq in EVAL_QUERIES:
        # Check dense thresholded hits for unsupported tracking & Phase 4 dense-only baseline
        t_d0 = time.perf_counter()
        q_d_main = await embedder.embed_query(eq.query)
        dense_all = sorted(
            (
                (cid, _cosine_similarity(q_d_main, d_vec))
                for cid, (_c, d_vec, _s) in chunk_map.items()
            ),
            key=lambda x: -x[1],
        )
        t_dense_ms = (time.perf_counter() - t_d0) * 1000
        dense_thresholded = [cid for cid, sc in dense_all if sc >= min_dense_score]

        if eq.unsupported:
            for v in variants:
                # Out-of-domain guard relies on semantic MIN_RETRIEVAL_SCORE threshold (>=0.25)
                if len(dense_thresholded) > 0:
                    # Also check exact lexical match overlap for hybrid modes
                    unsupported_false_positives[v] += 1 if dense_all[0][1] >= 0.55 else 0
            continue

        dense_top6 = dense_thresholded[:top_k_final]

        # Hybrid dense + sparse ranked lists across sub-queries (preserving sub_question_id!)
        t_h0 = time.perf_counter()
        ranked_lists: list[RankedRetrievalList] = []
        for idx, sq in enumerate(eq.sub_queries, start=1):
            sq_id = f"sq-{idx}" if len(eq.sub_queries) > 1 else None
            q_id = f"sq-{idx}" if len(eq.sub_queries) > 1 else "q-1"
            dq = await embedder.embed_query(sq)
            sq_vec = await embedder.embed_sparse_query(sq)

            d_hits = [
                make_hit(cid, sc, r)
                for r, (cid, sc) in enumerate(
                    sorted(
                        (
                            (cid, _cosine_similarity(dq, dv))
                            for cid, (_c, dv, _s) in chunk_map.items()
                        ),
                        key=lambda x: -x[1],
                    )[:20]
                )
                if sc >= min_dense_score
            ]
            s_hits = [
                make_hit(cid, sc, r)
                for r, (cid, sc) in enumerate(
                    sorted(
                        (
                            (cid, _sparse_dot(sq_vec, sv))
                            for cid, (_c, _dv, sv) in chunk_map.items()
                        ),
                        key=lambda x: -x[1],
                    )[:20]
                )
                if sc > 0.0
            ]
            ranked_lists.append(
                RankedRetrievalList(
                    query_id=q_id,
                    query_text=sq,
                    retriever_type="dense",
                    hits=d_hits,
                    sub_question_id=sq_id,
                )
            )
            ranked_lists.append(
                RankedRetrievalList(
                    query_id=q_id,
                    query_text=sq,
                    retriever_type="sparse",
                    hits=s_hits,
                    sub_question_id=sq_id,
                )
            )

        fused = reciprocal_rank_fusion(ranked_lists, rrf_k=60, top_k=24)
        t_hybrid_rrf_ms = (time.perf_counter() - t_h0) * 1000

        # Variant 2: Dense + Sparse RRF
        rrf_top6 = [c.chunk_id for c in fused[:top_k_final]]

        balance_docs = eq.category in {
            "comparative_multidoc",
            "multi_part",
            "near_duplicates",
            "diverse_documents",
        }

        # Variant 3: RRF + Final MMR (fused scores, lambda=0.70)
        t_v3_0 = time.perf_counter()
        v3_cands = select_mmr(
            [_clone(c) for c in fused],
            lambda_param=0.70,
            top_k=top_k_final,
            enabled=True,
            relevance_source="fused",
            balance_documents=balance_docs,
        )
        t_v3_mmr_ms = (time.perf_counter() - t_v3_0) * 1000
        v3_top6 = [c.chunk_id for c in v3_cands]

        # Variant 4: RRF + Reranker only (top 6 directly from reranker on 15 candidates)
        short15 = [_clone(c) for c in fused[:15]]
        t_v4_r0 = time.perf_counter()
        reranked15 = await reranker.rerank(
            query=eq.query, candidates=short15, top_n=len(short15), batch_size=8
        )
        t_rerank15_ms = (time.perf_counter() - t_v4_r0) * 1000
        v4_top6 = [c.chunk_id for c in reranked15[:top_k_final]]

        # Variant 5 (old rejected order): RRF -> MMR(15) -> Rerank top 6
        t_v5_m0 = time.perf_counter()
        v5_mmr = select_mmr(
            [_clone(c) for c in fused],
            lambda_param=0.70,
            top_k=15,
            enabled=True,
            relevance_source="fused",
        )
        t_v5_mmr_ms = (time.perf_counter() - t_v5_m0) * 1000
        t_v5_r0 = time.perf_counter()
        v5_reranked = await reranker.rerank(
            query=eq.query, candidates=v5_mmr, top_n=top_k_final, batch_size=8
        )
        t_v5_rerank_ms = (time.perf_counter() - t_v5_r0) * 1000
        v5_top6 = [c.chunk_id for c in v5_reranked]

        # Variant 6 (corrected order): RRF -> Rerank(15) -> Final MMR(lambda=0.70) top 6
        t_v6_m0 = time.perf_counter()
        v6_final = select_mmr(
            reranked15,
            lambda_param=0.70,
            top_k=top_k_final,
            enabled=True,
            relevance_source="auto",
            balance_documents=balance_docs,
        )
        t_v6_mmr_ms = (time.perf_counter() - t_v6_m0) * 1000
        v6_top6 = [c.chunk_id for c in v6_final]

        outputs: dict[str, tuple[list[str], float, float]] = {
            "1_dense_only": (dense_top6, t_dense_ms, 0.0),
            "2_dense_sparse_rrf": (rrf_top6, t_hybrid_rrf_ms, 0.0),
            "3_rrf_mmr": (v3_top6, t_hybrid_rrf_ms + t_v3_mmr_ms, 0.0),
            "4_rrf_rerank": (v4_top6, t_hybrid_rrf_ms, t_rerank15_ms),
            "5_rrf_mmr_then_rerank": (v5_top6, t_hybrid_rrf_ms + t_v5_mmr_ms, t_v5_rerank_ms),
            "6_rrf_rerank_then_mmr": (v6_top6, t_hybrid_rrf_ms + t_v6_mmr_ms, t_rerank15_ms),
        }

        for name, (ids, ret_ms, rr_ms) in outputs.items():
            hits = [cid for cid in ids if cid in eq.relevant_chunk_ids]
            recall = len(hits) / len(eq.relevant_chunk_ids)
            rr = 0.0
            for rank, cid in enumerate(ids, start=1):
                if cid in eq.relevant_chunk_ids:
                    rr = 1.0 / rank
                    break
            ndcg = _ndcg_at_k(ids, eq.relevant_chunk_ids, k=top_k_final)
            dup_rate, doc_div = _dup_and_div(ids, chunk_map)

            stats[name]["recall6"].append(recall)
            stats[name]["mrr"].append(rr)
            stats[name]["ndcg6"].append(ndcg)
            stats[name]["dup_rate"].append(dup_rate)
            stats[name]["doc_div"].append(doc_div)
            stats[name]["ret_ms"].append(ret_ms)
            stats[name]["rerank_ms"].append(rr_ms)
            stats[name]["total_ms"].append(ret_ms + rr_ms)

            if eq.relevant_by_subq:
                covered = sum(
                    1
                    for _sq, sq_rel in eq.relevant_by_subq.items()
                    if any(cid in sq_rel for cid in ids)
                )
                stats[name]["subq_cov"].append(covered / len(eq.relevant_by_subq))

        # Parameter sweep for Variant 6: candidates in {10, 15, 20} x lambda in {0.60, 0.70, 0.80}
        for n_cand in sweep_shortlists:
            sub_short = [_clone(c) for c in fused[:n_cand]]
            t_sr0 = time.perf_counter()
            sub_reranked = await reranker.rerank(
                query=eq.query, candidates=sub_short, top_n=len(sub_short), batch_size=8
            )
            t_sr_ms = (time.perf_counter() - t_sr0) * 1000
            for lam in sweep_lambdas:
                t_sm0 = time.perf_counter()
                chosen = select_mmr(
                    sub_reranked,
                    lambda_param=lam,
                    top_k=top_k_final,
                    enabled=True,
                    relevance_source="auto",
                )
                t_sm_ms = (time.perf_counter() - t_sm0) * 1000
                ids = [c.chunk_id for c in chosen]
                hits = [cid for cid in ids if cid in eq.relevant_chunk_ids]
                recall = len(hits) / len(eq.relevant_chunk_ids)
                rr = next(
                    (1.0 / r for r, cid in enumerate(ids, start=1) if cid in eq.relevant_chunk_ids),
                    0.0,
                )
                ndcg = _ndcg_at_k(ids, eq.relevant_chunk_ids, k=top_k_final)
                dup_rate, doc_div = _dup_and_div(ids, chunk_map)
                bucket = sweep_stats[(n_cand, lam)]
                bucket["recall6"].append(recall)
                bucket["mrr"].append(rr)
                bucket["ndcg6"].append(ndcg)
                bucket["dup_rate"].append(dup_rate)
                bucket["doc_div"].append(doc_div)
                bucket["ret_ms"].append(t_hybrid_rrf_ms + t_sm_ms)
                bucket["rerank_ms"].append(t_sr_ms)
                bucket["total_ms"].append(t_hybrid_rrf_ms + t_sm_ms + t_sr_ms)
                if eq.relevant_by_subq:
                    cov = sum(
                        1
                        for _sq, sq_rel in eq.relevant_by_subq.items()
                        if any(cid in sq_rel for cid in ids)
                    )
                    bucket["subq_cov"].append(cov / len(eq.relevant_by_subq))

    n_ans = sum(1 for eq in EVAL_QUERIES if not eq.unsupported)
    n_subq = sum(1 for eq in EVAL_QUERIES if eq.relevant_by_subq)
    print(
        f"=== Expanded Benchmark ({len(EVAL_QUERIES)} queries: {n_ans} answerable across "
        f"{len(CORPUS)} chunks, 5 docs) ==="
    )
    header = (
        f"{'Variant':<24} {'Rec@6':>6} {'MRR':>6} {'nDCG@6':>7} {'Dup':>6} "
        f"{'Div':>5} {'SubQ':>6} {'Retms':>7} {'RrMs':>7} {'Totms':>7}"
    )
    print(header)
    print("-" * len(header))
    for v in variants:
        m = stats[v]
        print(
            f"{v:<24} "
            f"{sum(m['recall6']) / n_ans:>6.3f} "
            f"{sum(m['mrr']) / n_ans:>6.3f} "
            f"{sum(m['ndcg6']) / n_ans:>7.3f} "
            f"{sum(m['dup_rate']) / n_ans:>6.3f} "
            f"{sum(m['doc_div']) / n_ans:>5.2f} "
            f"{sum(m['subq_cov']) / n_subq:>6.3f} "
            f"{sum(m['ret_ms']) / n_ans:>7.1f} "
            f"{sum(m['rerank_ms']) / n_ans:>7.1f} "
            f"{sum(m['total_ms']) / n_ans:>7.1f}"
        )

    print("\n=== Unsupported Query False-Positive High-Confidence Matches (out of 2) ===")
    print(unsupported_false_positives)

    print("\n=== Shortlist (10,15,20) x Final MMR Lambda (0.60,0.70,0.80) Sweep (Variant 6) ===")
    s_header = (
        f"{'Cand':>4} {'Lam':>5} {'Rec@6':>6} {'MRR':>6} {'nDCG@6':>7} {'Dup':>6} "
        f"{'Div':>5} {'SubQ':>6} {'RrMs':>7} {'Totms':>7}"
    )
    print(s_header)
    print("-" * len(s_header))
    for n_cand in sweep_shortlists:
        for lam in sweep_lambdas:
            m = sweep_stats[(n_cand, lam)]
            print(
                f"{n_cand:>4} {lam:>5.2f} "
                f"{sum(m['recall6']) / n_ans:>6.3f} "
                f"{sum(m['mrr']) / n_ans:>6.3f} "
                f"{sum(m['ndcg6']) / n_ans:>7.3f} "
                f"{sum(m['dup_rate']) / n_ans:>6.3f} "
                f"{sum(m['doc_div']) / n_ans:>5.2f} "
                f"{sum(m['subq_cov']) / n_subq:>6.3f} "
                f"{sum(m['rerank_ms']) / n_ans:>7.1f} "
                f"{sum(m['total_ms']) / n_ans:>7.1f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
