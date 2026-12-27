"""Typed runtime configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from weakref import WeakValueDictionary

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: WeakValueDictionary[str, threading.RLock] = WeakValueDictionary()


def lock_for_path(path: Path | None) -> threading.RLock:
    """Return a shared re-entrant lock keyed by resolved file path (GC-safe via weak refs)."""
    if path is None:
        return threading.RLock()
    key = str(path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def detect_project_root() -> Path:
    """Resolve the repository root containing `configs/` and `schemas/`."""
    env_root = os.environ.get("FDA_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() or (candidate / "configs").is_dir():
        return candidate
    cwd = Path.cwd().resolve()
    for parent in (cwd, *cwd.parents):
        if (parent / "pyproject.toml").is_file() or (
            (parent / "configs").is_dir() and (parent / "schemas").is_dir()
        ):
            return parent
    return cwd


class Settings(BaseSettings):
    """Unified settings for Fire Dispatch Agent (offline & live modes)."""

    model_config = SettingsConfigDict(
        env_prefix="FDA_",
        env_file=(detect_project_root() / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mode: Literal["offline", "live"] = "offline"

    # OpenAI-compatible Chat Completions settings
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = Field(default="", repr=False)
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    llm_max_tokens: int = Field(default=4096, ge=1)
    llm_reasoning_effort: Literal["", "low", "medium", "high", "max"] = ""
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_retry_base_delay: float = Field(default=0.5, ge=0.0, le=30.0)
    llm_json_mode: Literal["auto", "json_schema", "json_object", "none"] = "auto"
    llm_json_repair_retries: int = Field(default=1, ge=0, le=5)
    llm_ledger_path: Path | None = None

    # Optional OpenAI-compatible Embeddings settings (omitted -> local BM25/lexical hybrid)
    embedding_base_url: str = ""
    embedding_api_key: str = Field(default="", repr=False)
    embedding_model: str = ""
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    embedding_cache_path: Path | None = None

    # Workspace & artifact paths
    project_root: Path = Field(default_factory=detect_project_root)
    data_dir: Path = Path("./data")
    configs_dir: Path = Path("./configs")
    schemas_dir: Path = Path("./schemas")
    sandbox_db: Path = Path("./runs/sandbox.sqlite3")
    web_dist_dir: Path = Path("./web/dist")
    cors_origins: str = "*"

    # Optional ASR settings
    asr_backend: Literal["none", "faster-whisper"] = "none"
    whisper_model: str = "small"

    # Downstream command agent guardrails
    max_sql_rows: int = Field(default=500, ge=1, le=10000)
    agent_max_steps: int = Field(default=10, ge=1, le=50)
    demo_max_steps: int = Field(default=6, ge=1, le=20)
    memory_max_turns: int = Field(default=5, ge=1, le=50)
    router_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    group_chat_max_messages: int = Field(default=200, ge=1, le=1000)

    # Pi-inspired session tree compaction & oversized tool payload guardrails
    context_compaction_enabled: bool = True
    context_compact_trigger_tokens: int = Field(default=16000, ge=200, le=900000)
    context_keep_recent_turns: int = Field(default=2, ge=1, le=20)
    context_keep_recent_tokens: int = Field(default=6000, ge=200, le=200000)
    tool_output_max_chars: int = Field(default=6000, ge=200, le=200000)
    historical_tool_output_max_chars: int = Field(default=1500, ge=100, le=50000)
    tool_args_max_chars: int = Field(default=2000, ge=100, le=50000)

    # Cross-cutting observability & span tracing
    trace_enabled: bool = True
    trace_path: Path | None = None
    trace_otel_enabled: bool = False
    trace_max_traces: int = Field(default=200, ge=10, le=5000)
    trace_capture_content: bool = False

    @field_validator("llm_ledger_path", "embedding_cache_path", "trace_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("llm_base_url", "embedding_base_url", mode="before")
    @classmethod
    def _strip_trailing_slash(cls, value: str | None) -> str:
        return "" if value is None else str(value).strip().rstrip("/")

    @model_validator(mode="after")
    def _validate_live_endpoints(self) -> Settings:
        if self.mode == "live":
            if not self.llm_base_url.startswith(("http://", "https://")):
                raise ValueError(
                    "FDA_LLM_BASE_URL must be an http:// or https:// URL when FDA_MODE=live"
                )
            if not self.llm_model.strip():
                raise ValueError("FDA_LLM_MODEL must not be empty when FDA_MODE=live")
        if self.embedding_base_url and not self.embedding_base_url.startswith(
            ("http://", "https://")
        ):
            raise ValueError("FDA_EMBEDDING_BASE_URL must be an http:// or https:// URL")
        return self

    def safe_dump(self) -> dict[str, Any]:
        """Return a serializable settings dict with API keys redacted."""
        data = self.model_dump()
        for key in ("llm_api_key", "embedding_api_key"):
            if data.get(key):
                data[key] = "[REDACTED]"
        return data

    def resolve_path(self, path: Path) -> Path:
        """Resolve a possibly relative path against `project_root`."""
        return path if path.is_absolute() else (self.project_root / path).resolve()

    def _opt_path(self, path: Path | None) -> Path | None:
        return None if path is None else self.resolve_path(path)

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_configs_dir(self) -> Path:
        return self.resolve_path(self.configs_dir)

    @property
    def resolved_schemas_dir(self) -> Path:
        return self.resolve_path(self.schemas_dir)

    @property
    def resolved_sandbox_db(self) -> Path:
        return self.resolve_path(self.sandbox_db)

    @property
    def resolved_web_dist_dir(self) -> Path:
        return self.resolve_path(self.web_dist_dir)

    @property
    def parsed_cors_origins(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or ["*"]

    @property
    def resolved_llm_ledger_path(self) -> Path | None:
        return self._opt_path(self.llm_ledger_path)

    @property
    def resolved_embedding_cache_path(self) -> Path | None:
        return self._opt_path(self.embedding_cache_path)

    @property
    def resolved_trace_path(self) -> Path | None:
        return self._opt_path(self.trace_path)

    @property
    def is_offline(self) -> bool:
        return self.mode == "offline"

    @property
    def embeddings_enabled(self) -> bool:
        return not self.is_offline and bool(self.embedding_base_url) and bool(self.embedding_model)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached default settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached settings (useful in tests after mutating env vars)."""
    get_settings.cache_clear()
