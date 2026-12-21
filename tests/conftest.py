"""Shared pytest fixtures isolating unit/integration tests from local `.env` and `./runs/`."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from fire_dispatch_agent.config import clear_settings_cache
from fire_dispatch_agent.observability import reset_tracer


@pytest.fixture(autouse=True)
def _isolate_tests_from_local_dotenv(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure local `.env` live settings never leak into offline pytest runs or `./runs/`."""
    monkeypatch.setenv("FDA_MODE", "offline")
    monkeypatch.setenv("FDA_LLM_API_KEY", "")
    monkeypatch.setenv("FDA_LLM_LEDGER_PATH", "")
    monkeypatch.setenv("FDA_LLM_REASONING_EFFORT", "")
    monkeypatch.setenv("FDA_EMBEDDING_BASE_URL", "")
    monkeypatch.setenv("FDA_EMBEDDING_API_KEY", "")
    monkeypatch.setenv("FDA_EMBEDDING_MODEL", "")
    monkeypatch.setenv("FDA_EMBEDDING_CACHE_PATH", "")
    monkeypatch.setenv("FDA_TRACE_PATH", "")
    monkeypatch.setenv("FDA_TRACE_ENABLED", "true")
    monkeypatch.setenv("FDA_TRACE_OTEL_ENABLED", "false")
    monkeypatch.setenv("FDA_TRACE_CAPTURE_CONTENT", "false")
    clear_settings_cache()
    reset_tracer()
    try:
        yield
    finally:
        clear_settings_cache()
        reset_tracer()
