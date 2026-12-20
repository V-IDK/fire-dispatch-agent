"""OpenAI-compatible LLM gateway, call ledger, and deterministic offline replay provider."""

from __future__ import annotations

from typing import Any

from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.llm.gateway import (
    LLMClient,
    LLMResponse,
    OpenAICompatibleClient,
    ToolCallRequest,
)
from fire_dispatch_agent.llm.ledger import CallLedger
from fire_dispatch_agent.llm.replay import OfflineReplayLLMClient


def create_llm_client(
    settings: Settings | None = None,
    *,
    ledger: CallLedger | None = None,
    scripted_responses: dict[str, Any] | None = None,
) -> LLMClient:
    """Create the appropriate LLM client for `settings.mode` (`offline` or `live`)."""
    cfg = settings or get_settings()
    if cfg.is_offline:
        return OfflineReplayLLMClient(ledger=ledger, scripted_responses=scripted_responses)
    return OpenAICompatibleClient(cfg, ledger=ledger)


__all__ = [
    "CallLedger",
    "LLMClient",
    "LLMResponse",
    "OfflineReplayLLMClient",
    "OpenAICompatibleClient",
    "ToolCallRequest",
    "create_llm_client",
]
