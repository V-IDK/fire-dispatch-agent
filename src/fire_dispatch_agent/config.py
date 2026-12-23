"""Typed runtime configuration loaded from environment variables and `.env`."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def detect_project_root() -> Path:
    """Resolve the repository root containing `configs/` and `schemas/`.

    Search order:
    1. Explicit `FDA_PROJECT_ROOT` environment variable (supports non-editable installs).
    2. Editable source tree parent containing `pyproject.toml` or `configs/`.
    3. Current working directory or ancestors containing `pyproject.toml` or `configs/+schemas/`.
    """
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

    mode: Literal["offline", "live"] = Field(
        default="offline",
        description="Runtime mode: 'offline' replay or 'live' OpenAI-compatible API.",
    )

    # OpenAI-compatible Chat Completions settings
    llm_base_url: str = Field(default="https://api.openai.com/v1")
    llm_api_key: str = Field(default="", repr=False)
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    llm_max_tokens: int = Field(default=4096, ge=1)
    llm_reasoning_effort: Literal["", "low", "medium", "high", "max"] = Field(
        default="",
        description=(
            "Optional OpenAI-compatible reasoning_effort hint for reasoning models "
            "(e.g. 'low', 'medium', 'high', 'max'; empty omits the parameter)."
        ),
    )
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_retry_base_delay: float = Field(default=0.5, ge=0.0, le=30.0)
    llm_json_mode: Literal["auto", "json_schema", "json_object", "none"] = Field(
        default="auto",
        description=(
            "Structured JSON output strategy: 'auto' tries json_schema then falls back "
            "to json_object -> none on provider 400/422 errors."
        ),
    )
    llm_json_repair_retries: int = Field(default=1, ge=0, le=5)
    llm_ledger_path: Path | None = Field(
        default=None,
        description=(
            "Optional JSONL file path for persisting CallLedger records "
            "(e.g. ./runs/llm_ledger.jsonl). None keeps ledger in-memory."
        ),
    )

    # Optional OpenAI-compatible Embeddings settings (omitted -> local BM25/lexical hybrid)
    embedding_base_url: str = Field(default="")
    embedding_api_key: str = Field(default="", repr=False)
    embedding_model: str = Field(default="")
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    embedding_cache_path: Path | None = Field(
        default=None,
        description=(
            "Optional JSON file path for persisting card embeddings across restarts "
            "(e.g. ./runs/embedding_cache.json)."
        ),
    )

    # Workspace & artifact paths
    project_root: Path = Field(default_factory=detect_project_root)
    data_dir: Path = Field(default=Path("./data"))
    configs_dir: Path = Field(default=Path("./configs"))
    schemas_dir: Path = Field(default=Path("./schemas"))
    runs_dir: Path = Field(default=Path("./runs"))
    sandbox_db: Path = Field(default=Path("./runs/sandbox.sqlite3"))

    # Optional ASR settings
    asr_backend: Literal["none", "faster-whisper"] = Field(default="none")
    whisper_model: str = Field(default="small")

    # Downstream command agent guardrails
    max_sql_rows: int = Field(default=500, ge=1, le=10000)
    agent_max_steps: int = Field(default=10, ge=1, le=50)
    demo_max_steps: int = Field(default=6, ge=1, le=20)
    memory_max_turns: int = Field(default=5, ge=1, le=50)
    router_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    group_chat_max_messages: int = Field(default=200, ge=1, le=1000)

    # Pi-inspired session tree compaction & oversized tool payload guardrails
    context_compaction_enabled: bool = Field(
        default=True,
        description="Enable append-only session tree compaction (summary + recent tail).",
    )
    context_window_tokens: int = Field(default=32768, ge=1024, le=1000000)
    context_compact_trigger_tokens: int = Field(
        default=16000,
        ge=200,
        le=900000,
        description="Estimated active-context token threshold triggering automatic compaction.",
    )
    context_keep_recent_turns: int = Field(
        default=2,
        ge=1,
        le=20,
        description="Minimum number of recent turns retained verbatim past firstKeptEntryId.",
    )
    context_keep_recent_tokens: int = Field(
        default=6000,
        ge=200,
        le=200000,
        description="Token budget for recent tail entries kept verbatim past firstKeptEntryId.",
    )
    tool_output_max_chars: int = Field(
        default=6000,
        ge=200,
        le=200000,
        description="Max chars of an active in-turn tool output sent to LLM (raw stays in DB).",
    )
    historical_tool_output_max_chars: int = Field(
        default=1500,
        ge=100,
        le=50000,
        description="Max chars of historical tool outputs projected from earlier kept turns.",
    )
    tool_args_max_chars: int = Field(
        default=2000,
        ge=100,
        le=50000,
        description="Max chars of historical assistant tool_call arguments projected to LLM.",
    )

    # Cross-cutting observability & span tracing
    trace_enabled: bool = Field(
        default=True,
        description="Enable in-process span tracing across intake, admission, RAG, LLM & tools.",
    )
    trace_path: Path | None = Field(
        default=None,
        description=(
            "Optional JSONL file path for persisting finished spans (e.g. ./runs/traces.jsonl)."
        ),
    )
    trace_otel_enabled: bool = Field(
        default=False,
        description="Bridge spans to OpenTelemetry if `fire-dispatch-agent[otel]` is installed.",
    )
    trace_max_traces: int = Field(default=200, ge=10, le=5000)
    trace_capture_content: bool = Field(
        default=False,
        description="Capture truncated query/answer/prompt previews in span attributes.",
    )

    @field_validator("llm_ledger_path", "embedding_cache_path", "trace_path", mode="before")
    @classmethod
    def _empty_path_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("llm_base_url", "embedding_base_url", mode="before")
    @classmethod
    def _strip_trailing_slash(cls, value: str | None) -> str:
        if value is None:
            return ""
        return str(value).strip().rstrip("/")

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
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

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
    def resolved_runs_dir(self) -> Path:
        return self.resolve_path(self.runs_dir)

    @property
    def resolved_sandbox_db(self) -> Path:
        return self.resolve_path(self.sandbox_db)

    @property
    def resolved_llm_ledger_path(self) -> Path | None:
        if self.llm_ledger_path is None:
            return None
        return self.resolve_path(self.llm_ledger_path)

    @property
    def resolved_embedding_cache_path(self) -> Path | None:
        if self.embedding_cache_path is None:
            return None
        return self.resolve_path(self.embedding_cache_path)

    @property
    def resolved_trace_path(self) -> Path | None:
        if self.trace_path is None:
            return None
        return self.resolve_path(self.trace_path)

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
