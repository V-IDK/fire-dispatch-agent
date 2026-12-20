"""Deterministic, idempotent synthetic firefighting sandbox seeder."""

from __future__ import annotations

from pathlib import Path

from fire_dispatch_agent.config import detect_project_root
from fire_dispatch_agent.storage.db import get_connection, init_database

DEFAULT_SEED_SQL = detect_project_root() / "data" / "sandbox" / "seed_sandbox.sql"


def seed_sandbox(
    db_path: str | Path,
    *,
    seed_sql_path: str | Path | None = None,
) -> Path:
    """Initialize unified SQLite schema and apply synthetic sandbox seed idempotently."""
    target = init_database(db_path)
    sql_file = Path(seed_sql_path).resolve() if seed_sql_path is not None else DEFAULT_SEED_SQL
    if not sql_file.is_file():
        raise FileNotFoundError(f"Sandbox seed SQL not found: {sql_file}")
    sql_script = sql_file.read_text(encoding="utf-8")
    with get_connection(target) as conn:
        conn.executescript(sql_script)
        conn.commit()
    return target
