"""Factory resolving allowlisted LLMProvider adapters without automatic fallback."""

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.llm.base import LLMProvider
from app.services.llm.gemini_provider import GeminiProvider
from app.services.llm.groq_provider import GroqProvider
from app.services.llm.registry import validate_model_selection


class LLMProviderFactory:
    """Creates validated LLMProvider instances for exact user-selected models."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def get_provider(self, *, provider: str, model: str) -> LLMProvider:
        """Validate selection and return the exact adapter (never falls back across providers)."""
        spec = validate_model_selection(
            settings=self._settings,
            provider=provider,
            model=model,
        )
        adapter: LLMProvider
        if spec.provider == "groq":
            adapter = GroqProvider(self._settings, model_override=spec.model)
        else:
            adapter = GeminiProvider(self._settings, model_override=spec.model)

        if not adapter.is_configured:
            raise AppError(
                code="PROVIDER_NOT_CONFIGURED",
                message=(
                    f"{spec.provider_name} is not configured on this server. "
                    "Please select another configured model."
                ),
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return adapter
