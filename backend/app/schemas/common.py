"""Shared pagination and generic response schemas."""

from pydantic import BaseModel, Field


class PaginationMeta(BaseModel):
    """Pagination metadata returned with list endpoints."""

    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total: int = Field(ge=0)
    total_pages: int = Field(ge=0)
    has_next: bool
    has_prev: bool


class MessageResponse(BaseModel):
    """Simple confirmation message response."""

    message: str
