"""Groq cloud LLM adapter using official ChatGroq streaming."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from app.core.config import Settings
from app.models.conversation import LLMProviderId
from app.models.message import TokenUsage
from app.services.llm.base import (
    LLMProvider,
    LLMStreamChunk,
    extract_text_from_chunk_content,
    extract_token_usage,
)
from app.services.llm.errors import NormalizedLLMError, normalize_provider_exception


class GroqProvider(LLMProvider):
    """Adapter for Groq free-tier cloud inference (openai/gpt-oss-120b)."""

    def __init__(self, settings: Settings, *, model_override: str | None = None) -> None:
        self._settings = settings
        self._model_id = model_override or settings.GROQ_MODEL
        self._api_key = (
            settings.GROQ_API_KEY.get_secret_value().strip()
            if settings.GROQ_API_KEY is not None
            else ""
        )

    @property
    def provider_id(self) -> LLMProviderId:
        return "groq"

    @property
    def provider_name(self) -> str:
        return "Groq"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def display_name(self) -> str:
        return "GPT-OSS 120B"

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _build_client(self, *, max_tokens_override: int | None = None) -> ChatGroq:
        is_gpt_oss = "gpt-oss" in self._model_id.lower()
        return ChatGroq(
            model_name=self._model_id,
            api_key=self._api_key,
            temperature=self._settings.LLM_TEMPERATURE,
            max_tokens=max_tokens_override or self._settings.LLM_MAX_OUTPUT_TOKENS,
            reasoning_effort="low" if (max_tokens_override is not None and is_gpt_oss) else None,
            timeout=self._settings.LLM_TIMEOUT_SECONDS,
            max_retries=0,
            streaming=True,
        )

    async def complete_chat(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int | None = None,
    ) -> tuple[str, TokenUsage | None]:
        if not self.is_configured:
            raise NormalizedLLMError(
                code="PROVIDER_NOT_CONFIGURED",
                message="Groq is not configured on this server.",
                status_code=503,
            )
        client = self._build_client(max_tokens_override=max_tokens)
        try:
            async with asyncio.timeout(self._settings.LLM_TIMEOUT_SECONDS):
                response: Any = await client.ainvoke(messages)
            text = extract_text_from_chunk_content(getattr(response, "content", ""))
            usage = extract_token_usage(getattr(response, "usage_metadata", None))
            return text, usage
        except Exception as exc:
            raise normalize_provider_exception(
                exc,
                provider_name=self.provider_name,
                secret_values=(self._api_key,) if self._api_key else (),
            ) from exc

    async def stream_chat(
        self,
        messages: list[BaseMessage],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        if not self.is_configured:
            raise NormalizedLLMError(
                code="PROVIDER_NOT_CONFIGURED",
                message="Groq is not configured on this server.",
                status_code=503,
            )

        client = self._build_client()
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            emitted_any = False
            try:
                async with asyncio.timeout(self._settings.LLM_TIMEOUT_SECONDS):
                    stream: Any = client.astream(messages)
                    async for chunk in stream:
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        delta = extract_text_from_chunk_content(getattr(chunk, "content", ""))
                        usage = extract_token_usage(getattr(chunk, "usage_metadata", None))
                        if delta or usage is not None:
                            if delta:
                                emitted_any = True
                            yield LLMStreamChunk(text_delta=delta, token_usage=usage)
                return
            except Exception as exc:
                normalized = normalize_provider_exception(
                    exc,
                    provider_name=self.provider_name,
                    secret_values=(self._api_key,) if self._api_key else (),
                )
                if normalized.retryable and not emitted_any and attempt < max_attempts:
                    await asyncio.sleep(0.5 * attempt)
                    continue
                raise normalized from exc
