"""Knowledge collection request and response schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.common import PaginationMeta


def _clean_name(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Collection name cannot be empty or whitespace only.")
    return cleaned


def _clean_description(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class CreateCollectionRequest(BaseModel):
    """Request payload for creating a knowledge collection."""

    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _clean_name(value)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        return _clean_description(value)


class UpdateCollectionRequest(BaseModel):
    """Request payload for updating a knowledge collection."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_name(value)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str | None) -> str | None:
        return _clean_description(value)

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "UpdateCollectionRequest":
        """Reject empty PATCH payloads."""
        if "name" not in self.model_fields_set and "description" not in self.model_fields_set:
            raise ValueError("At least one field ('name' or 'description') must be provided.")
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("Collection name cannot be null.")
        return self


class CollectionResponse(BaseModel):
    """Public knowledge collection representation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    user_id: str
    name: str
    description: str | None
    document_count: int
    created_at: datetime
    updated_at: datetime


class CollectionListResponse(BaseModel):
    """Paginated list of user-owned knowledge collections."""

    items: list[CollectionResponse]
    pagination: PaginationMeta
