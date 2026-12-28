"""OpenAI-compatible LLM gateway client factory."""

from __future__ import annotations

from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.llm.gateway import (
    LLMClient,
    LLMResponse,
    OpenAICompatibleClient,
    StreamChunk,
    ToolCallRequest,
    empty_usage,
)


def create_llm_client(settings: Settings | None = None) -> LLMClient:
    """Create a live OpenAI-compatible LLM client from `Settings`."""
    return OpenAICompatibleClient(settings or get_settings())


__all__ = [
    "LLMClient",
    "LLMResponse",
    "OpenAICompatibleClient",
    "StreamChunk",
    "ToolCallRequest",
    "create_llm_client",
    "empty_usage",
]
