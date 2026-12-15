"""Pydantic response schemas for allowlisted cloud LLM models."""

from typing import Literal

from pydantic import BaseModel

from app.models.conversation import LLMProviderId


class LLMModelInfo(BaseModel):
    """Safe model metadata exposed to authenticated clients (never secrets)."""

    provider: LLMProviderId
    provider_name: str
    model: str
    display_name: str
    description: str
    configured: bool
    is_default: bool
    processing: Literal["cloud"] = "cloud"
