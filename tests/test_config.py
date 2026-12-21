"""Unit tests for typed configuration (`config.py`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from fire_dispatch_agent.config import (
    Settings,
    clear_settings_cache,
    detect_project_root,
    get_settings,
)


def test_default_settings_are_offline() -> None:
    clear_settings_cache()
    settings = Settings(_env_file=None)
    assert settings.mode == "offline"
    assert settings.is_offline is True
    assert settings.embeddings_enabled is False
    assert settings.llm_api_key == ""
    assert settings.resolved_configs_dir.is_dir()
    assert settings.resolved_schemas_dir.is_dir()


def test_env_overrides_mode_and_strips_trailing_slash(monkeypatch) -> None:
    clear_settings_cache()
    monkeypatch.setenv("FDA_MODE", "live")
    monkeypatch.setenv("FDA_LLM_BASE_URL", "https://example.invalid/v1///")
    monkeypatch.setenv("FDA_EMBEDDING_BASE_URL", "https://embed.invalid/v1/")
    monkeypatch.setenv("FDA_EMBEDDING_MODEL", "text-embedding-3-small")

    settings = get_settings()
    assert settings.mode == "live"
    assert settings.is_offline is False
    assert settings.llm_base_url == "https://example.invalid/v1"
    assert settings.embeddings_enabled is True
    clear_settings_cache()


def test_resolve_path_handles_relative_and_absolute(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, project_root=tmp_path)
    assert (
        settings.resolve_path(Path("runs/db.sqlite3")) == (tmp_path / "runs/db.sqlite3").resolve()
    )
    absolute = (tmp_path / "other" / "file.json").resolve()
    assert settings.resolve_path(absolute) == absolute


def test_settings_hides_api_keys_validates_live_urls_and_project_root_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://example.invalid/v1",
        llm_api_key="sk-secret-do-not-print",
        embedding_api_key="sk-embed-secret",
    )
    assert "sk-secret-do-not-print" not in repr(settings)
    assert "sk-embed-secret" not in repr(settings)
    safe = settings.safe_dump()
    assert safe["llm_api_key"] == "[REDACTED]"
    assert safe["embedding_api_key"] == "[REDACTED]"

    with pytest.raises(ValidationError, match="http:// or https://"):
        Settings(_env_file=None, mode="live", llm_base_url="")

    with pytest.raises(ValidationError, match="http:// or https://"):
        Settings(_env_file=None, mode="offline", embedding_base_url="ftp://bad.local")

    monkeypatch.setenv("FDA_PROJECT_ROOT", str(tmp_path))
    assert detect_project_root() == tmp_path.resolve()

    blank_paths = Settings(
        _env_file=None,
        llm_ledger_path="",
        embedding_cache_path="  ",
        trace_path="",
    )
    assert blank_paths.llm_ledger_path is None
    assert blank_paths.embedding_cache_path is None
    assert blank_paths.trace_path is None


def test_layer1_modules_do_not_import_upper_layers() -> None:
    code = (
        "import sys;"
        "import fire_dispatch_agent.config, fire_dispatch_agent.json_utils, "
        "fire_dispatch_agent.llm, fire_dispatch_agent.knowledge, "
        "fire_dispatch_agent.observability;"
        "leaked = [m for m in sys.modules if m.startswith(("
        "'fire_dispatch_agent.storage', 'fire_dispatch_agent.admission', "
        "'fire_dispatch_agent.intake', 'fire_dispatch_agent.reporting', "
        "'fire_dispatch_agent.command', 'fire_dispatch_agent.api'))];"
        "assert not leaked, f'Layer 1 leaked upper modules: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
