"""MongoDB persistence models for Phase 4 chat messages and server-owned citations."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.conversation import LLMProviderId
from app.models.user import ensure_utc

MessageRole = Literal["user", "assistant"]
MessageStatus = Literal["pending", "streaming", "completed", "failed", "cancelled"]


class PersistedCitation(BaseModel):
    """Validated citation persisted alongside an assistant message."""

    citation_id: int
    document_id: str
    document_name: str
    chunk_id: str
    page_number: int | None = None
    section: str | None = None
    excerpt: str
    file_type: str
    source_deleted: bool = False
    score: float | None = None


class RetrievalMetadata(BaseModel):
    """Internal retrieval diagnostics attached to assistant messages (never confidence scores)."""

    graph_version: str | None = None
    final_decision: str | None = None
    evidence_grade: str | None = None
    conflict_detected: bool = False
    corrective_attempts: int = 0
    revision_attempts: int = 0
    missing_aspect_count: int = 0
    citation_validation_passed: bool | None = None
    answer_verification_result: str | None = None
    stage_latencies: dict[str, float] = Field(default_factory=dict)
    retrieved_count: int = 0
    selected_count: int = 0
    insufficient_evidence: bool = False
    selected_document_ids: list[str] = Field(default_factory=list)
    intent: str | None = None
    strategy: str | None = None
    standalone_query: str | None = None
    generated_query_count: int = 0
    sub_question_count: int = 0
    dense_candidate_count: int = 0
    sparse_candidate_count: int = 0
    fused_candidate_count: int = 0
    mmr_candidate_count: int = 0
    reranked_candidate_count: int = 0
    final_context_count: int = 0
    planning_latency_ms: float | None = None
    dense_retrieval_latency_ms: float | None = None
    sparse_retrieval_latency_ms: float | None = None
    fusion_latency_ms: float | None = None
    mmr_latency_ms: float | None = None
    reranking_latency_ms: float | None = None
    total_retrieval_latency_ms: float | None = None
    degraded_flags: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """Normalized LLM token usage metadata when reported by the provider."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class MessageDocument(BaseModel):
    """Persisted MongoDB representation of a chat message."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    conversation_id: str
    user_id: str
    role: MessageRole
    content: str
    status: MessageStatus
    provider: LLMProviderId | None = None
    model: str | None = None
    client_message_id: str | None = None
    citations: list[PersistedCitation] = Field(default_factory=list)
    retrieval_metadata: RetrievalMetadata | None = None
    token_usage: TokenUsage | None = None
    latency_ms: float | None = None
    error_code: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

    @classmethod
    def from_mongo(cls, doc: dict[str, Any]) -> "MessageDocument":
        """Convert a raw MongoDB document dictionary into MessageDocument."""
        completed_raw = doc.get("completed_at")
        retrieval_raw = doc.get("retrieval_metadata")
        usage_raw = doc.get("token_usage")
        return cls(
            id=str(doc["_id"]),
            conversation_id=str(doc["conversation_id"]),
            user_id=str(doc["user_id"]),
            role=doc["role"],
            content=str(doc.get("content", "")),
            status=doc["status"],
            provider=doc.get("provider"),
            model=doc.get("model"),
            client_message_id=doc.get("client_message_id"),
            citations=[PersistedCitation.model_validate(item) for item in doc.get("citations", [])],
            retrieval_metadata=(
                RetrievalMetadata.model_validate(retrieval_raw)
                if isinstance(retrieval_raw, dict)
                else None
            ),
            token_usage=(
                TokenUsage.model_validate(usage_raw) if isinstance(usage_raw, dict) else None
            ),
            latency_ms=float(doc["latency_ms"]) if doc.get("latency_ms") is not None else None,
            error_code=doc.get("error_code"),
            created_at=ensure_utc(doc["created_at"]),
            completed_at=ensure_utc(completed_raw) if completed_raw is not None else None,
        )
