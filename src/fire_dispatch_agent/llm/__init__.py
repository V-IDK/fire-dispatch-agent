"""OpenAI-compatible LLM gateway, call ledger, and deterministic offline replay provider."""

from __future__ import annotations

from typing import Any

from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.llm.gateway import (
    LLMClient,
    LLMResponse,
    OpenAICompatibleClient,
    StreamChunk,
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
    resolved_ledger = ledger
    if resolved_ledger is None and cfg.resolved_llm_ledger_path is not None:
        resolved_ledger = CallLedger(cfg.resolved_llm_ledger_path)
    if cfg.is_offline:
        return OfflineReplayLLMClient(
            ledger=resolved_ledger, scripted_responses=scripted_responses
        )
    return OpenAICompatibleClient(cfg, ledger=resolved_ledger)


__all__ = [
    "CallLedger",
    "LLMClient",
    "LLMResponse",
    "OfflineReplayLLMClient",
    "OpenAICompatibleClient",
    "StreamChunk",
    "ToolCallRequest",
    "create_llm_client",
]
