"""Request and response schemas for grounded chat messages and server-validated citations."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.conversation import LLMProviderId
from app.models.message import MessageRole, MessageStatus
from app.schemas.common import PaginationMeta


class CitationResponse(BaseModel):
    """Server-owned citation attached to an assistant answer."""

    model_config = ConfigDict(from_attributes=True)

    citation_id: int
    document_id: str
    document_name: str
    chunk_id: str
    page_number: int | None = None
    section: str | None = None
    excerpt: str
    file_type: str
    source_deleted: bool = False


class TokenUsageResponse(BaseModel):
    """Token consumption summary for an assistant response."""

    model_config = ConfigDict(from_attributes=True)

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class MessageResponse(BaseModel):
    """Safe chat message returned by conversation message listing."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str
    role: MessageRole
    content: str
    status: MessageStatus
    provider: LLMProviderId | None = None
    model: str | None = None
    client_message_id: str | None = None
    citations: list[CitationResponse] = Field(default_factory=list)
    token_usage: TokenUsageResponse | None = None
    latency_ms: float | None = None
    error_code: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class MessageListResponse(BaseModel):
    """Paginated chronological list of messages inside a conversation."""

    items: list[MessageResponse]
    pagination: PaginationMeta


class StreamMessageRequest(BaseModel):
    """User question payload submitted to the SSE streaming endpoint."""

    content: str = Field(..., min_length=1, max_length=4000)
    client_message_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question content cannot be empty.")
        return cleaned

    @field_validator("client_message_id")
    @classmethod
    def normalize_client_message_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("client_message_id cannot be blank when provided.")
        return cleaned
