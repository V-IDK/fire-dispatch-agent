"""Shared pytest fixtures isolating settings cache and tracer state."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from fire_dispatch_agent.config import clear_settings_cache
from fire_dispatch_agent.observability import reset_tracer


@pytest.fixture(autouse=True)
def _isolate_runtime_globals() -> Iterator[None]:
    clear_settings_cache()
    reset_tracer()
    try:
        yield
    finally:
        clear_settings_cache()
        reset_tracer()
