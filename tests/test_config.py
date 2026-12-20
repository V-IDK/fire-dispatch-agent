"""Unit tests for typed configuration (`config.py`)."""

from __future__ import annotations

from pathlib import Path

from fire_dispatch_agent.config import Settings, clear_settings_cache, get_settings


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
