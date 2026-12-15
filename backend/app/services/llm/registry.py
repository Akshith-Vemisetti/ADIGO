"""Centralized allowlisted LLM model registry for Phase 4."""

from dataclasses import dataclass

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.conversation import LLMProviderId
from app.schemas.llm import LLMModelInfo


@dataclass(frozen=True, slots=True)
class RegisteredModelSpec:
    """Allowlisted cloud provider and model specification."""

    provider: LLMProviderId
    provider_name: str
    model: str
    display_name: str
    description: str


def get_registered_models(settings: Settings) -> tuple[RegisteredModelSpec, ...]:
    """Return the strictly allowlisted Phase 4 provider/model entries."""
    return (
        RegisteredModelSpec(
            provider="groq",
            provider_name="Groq",
            model=settings.GROQ_MODEL,
            display_name="GPT-OSS 120B",
            description="Fast, strong general answer generation",
        ),
        RegisteredModelSpec(
            provider="gemini",
            provider_name="Google Gemini",
            model=settings.GEMINI_MODEL,
            display_name="Gemini 3.5 Flash-Lite",
            description="Efficient alternative model",
        ),
    )


def list_model_info(settings: Settings) -> list[LLMModelInfo]:
    """Build safe model metadata list with configured flags (never secrets)."""
    items: list[LLMModelInfo] = []
    for spec in get_registered_models(settings):
        items.append(
            LLMModelInfo(
                provider=spec.provider,
                provider_name=spec.provider_name,
                model=spec.model,
                display_name=spec.display_name,
                description=spec.description,
                configured=settings.is_provider_configured(spec.provider),
                is_default=spec.provider == settings.DEFAULT_LLM_PROVIDER,
                processing="cloud",
            )
        )
    return items


def resolve_default_selection(settings: Settings) -> tuple[LLMProviderId, str]:
    """Return the default allowlisted (provider, model) pair."""
    for spec in get_registered_models(settings):
        if spec.provider == settings.DEFAULT_LLM_PROVIDER:
            return spec.provider, spec.model
    first = get_registered_models(settings)[0]
    return first.provider, first.model


def validate_model_selection(
    *,
    settings: Settings,
    provider: str | None,
    model: str | None,
) -> RegisteredModelSpec:
    """Validate that (provider, model) exactly matches an allowlisted entry."""
    if provider is None and model is None:
        default_provider, default_model = resolve_default_selection(settings)
        return validate_model_selection(
            settings=settings,
            provider=default_provider,
            model=default_model,
        )

    for spec in get_registered_models(settings):
        if spec.provider == provider and spec.model == model:
            return spec

    raise AppError(
        code="INVALID_MODEL_SELECTION",
        message="The selected provider and model combination is not supported.",
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
    )
