"""Abstract LLM provider adapter interface and normalized streaming chunk types."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from langchain_core.messages import BaseMessage

from app.models.conversation import LLMProviderId
from app.models.message import TokenUsage


@dataclass(frozen=True, slots=True)
class LLMStreamChunk:
    """Normalized incremental chunk emitted by a cloud LLM provider adapter."""

    text_delta: str = ""
    token_usage: TokenUsage | None = None


def extract_text_from_chunk_content(content: object) -> str:
    """Safely extract plain text from string or structured block content (no reasoning blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val:
                    parts.append(text_val)
        return "".join(parts)
    return ""


def extract_token_usage(usage_obj: object) -> TokenUsage | None:
    """Extract normalized TokenUsage from LangChain usage_metadata when present."""
    if not isinstance(usage_obj, dict):
        return None
    input_tokens = usage_obj.get("input_tokens")
    output_tokens = usage_obj.get("output_tokens")
    total_tokens = usage_obj.get("total_tokens")
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    in_int = int(input_tokens) if isinstance(input_tokens, (int, float)) else None
    out_int = int(output_tokens) if isinstance(output_tokens, (int, float)) else None
    tot_int = int(total_tokens) if isinstance(total_tokens, (int, float)) else None
    if tot_int == 0 and in_int == 0 and out_int == 0:
        return None
    return TokenUsage(
        input_tokens=in_int,
        output_tokens=out_int,
        total_tokens=tot_int,
    )


class LLMProvider(ABC):
    """Provider-agnostic streaming chat interface implemented per cloud LLM backend."""

    @property
    @abstractmethod
    def provider_id(self) -> LLMProviderId:
        """Canonical provider identifier ('groq' or 'gemini')."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Exact allowlisted cloud model ID."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable model display name."""

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Return True when required provider credentials are present."""

    @abstractmethod
    def stream_chat(
        self,
        messages: list[BaseMessage],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream normalized text deltas and optional token usage for the prompt messages."""

    async def complete_chat(
        self,
        messages: list[BaseMessage],
        *,
        max_tokens: int | None = None,
    ) -> tuple[str, TokenUsage | None]:
        """Collect a complete bounded response using stream_chat by default."""
        del max_tokens
        parts: list[str] = []
        latest_usage: TokenUsage | None = None
        async for chunk in self.stream_chat(messages):
            if chunk.text_delta:
                parts.append(chunk.text_delta)
            if chunk.token_usage is not None:
                latest_usage = chunk.token_usage
        return "".join(parts), latest_usage
