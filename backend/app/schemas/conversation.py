"""Request and response schemas for collection-scoped chat conversations."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.models.conversation import LLMProviderId
from app.schemas.common import PaginationMeta


class CreateConversationRequest(BaseModel):
    """Payload to start a new conversation in a knowledge collection."""

    title: str | None = Field(default=None, max_length=120)
    provider: LLMProviderId | None = None
    model: str | None = Field(default=None, max_length=120)
    selected_document_ids: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Conversation title cannot be empty.")
        return cleaned

    @field_validator("selected_document_ids")
    @classmethod
    def deduplicate_doc_ids(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for raw in values:
            cleaned = raw.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result


class UpdateConversationRequest(BaseModel):
    """Allowed mutable fields for updating an existing conversation."""

    title: str | None = Field(default=None, max_length=120)
    provider: LLMProviderId | None = None
    model: str | None = Field(default=None, max_length=120)
    selected_document_ids: list[str] | None = Field(default=None, max_length=100)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Conversation title cannot be empty.")
        return cleaned

    @field_validator("selected_document_ids")
    @classmethod
    def deduplicate_doc_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        seen: set[str] = set()
        result: list[str] = []
        for raw in values:
            cleaned = raw.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result

    @model_validator(mode="after")
    def reject_empty_patch(self) -> "UpdateConversationRequest":
        if not self.model_fields_set:
            raise ValueError("At least one updatable field must be provided.")
        if ("provider" in self.model_fields_set) != ("model" in self.model_fields_set):
            raise ValueError("Both provider and model must be provided together.")
        return self


class ConversationResponse(BaseModel):
    """Public representation of a persisted chat conversation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    collection_id: str
    title: str
    provider: LLMProviderId
    model: str
    selected_document_ids: list[str]
    message_count: int
    last_message_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """Paginated list of conversations."""

    items: list[ConversationResponse]
    pagination: PaginationMeta
