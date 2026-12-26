"""SQLite connection helpers (read-write & strict read-only URI mode)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fire_dispatch_agent.storage.schema import UNIFIED_SCHEMA_DDL


def ensure_db_parent(db_path: str | Path) -> Path:
    """Create parent directory for a file-backed SQLite DB and return resolved Path."""
    path = Path(db_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Apply lightweight idempotent column migrations for existing SQLite databases."""
    conv_cols = {row[1] for row in conn.execute("PRAGMA table_info(conversations)").fetchall()}
    if conv_cols and "active_leaf_id" not in conv_cols:
        conn.execute("ALTER TABLE conversations ADD COLUMN active_leaf_id TEXT")
    msg_cols = {row[1] for row in conn.execute("PRAGMA table_info(chat_messages)").fetchall()}
    if msg_cols and "turn_id" not in msg_cols:
        conn.execute("ALTER TABLE chat_messages ADD COLUMN turn_id TEXT")


def init_database(db_path: str | Path) -> Path:
    """Initialize the unified Fire Dispatch Agent SQLite schema idempotently."""
    path = ensure_db_parent(db_path)
    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(UNIFIED_SCHEMA_DDL)
        _migrate_schema(conn)
        conn.commit()
    finally:
        conn.close()
    return path


@contextmanager
def get_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a read-write SQLite connection with row access by column name."""
    path = ensure_db_parent(db_path)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
    finally:
        conn.close()


@contextmanager
def get_readonly_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a strictly read-only SQLite URI connection (`mode=ro` + `query_only=ON`)."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database does not exist: {path}")
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON;")
        yield conn
    finally:
        conn.close()
