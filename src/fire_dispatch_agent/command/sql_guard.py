"""AST-enforced single-statement read-only SQL guard (`sqlglot`) + read-only SQLite executor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from fire_dispatch_agent.command.sql_catalog import strip_leading_comments
from fire_dispatch_agent.storage.db import get_readonly_connection


class UnsafeSQLError(ValueError):
    """Raised whenever a SQL statement fails AST read-only single-statement enforcement."""


# AST node types forbidden anywhere in the parsed tree (defense-in-depth over root check)
_FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = tuple(
    cls
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "AlterTable",
        "TruncateTable",
        "Command",
        "Pragma",
        "Transaction",
        "Commit",
        "Rollback",
        "Attach",
        "Detach",
        "Copy",
        "LoadData",
        "Set",
        "Grant",
        "Revoke",
        "Use",
        "Analyze",
        "Explain",
        "Cache",
        "Refresh",
    )
    if (cls := getattr(exp, name, None)) is not None
)

# Forbidden SQLite dangerous functions (e.g. arbitrary DLL loading or write extensions)
_FORBIDDEN_FUNCTIONS = frozenset({"load_extension", "sqlite_load_extension", "fts3_tokenizer"})

# Allowed top-level read-only AST root types (`WITH ... SELECT` parses as Select/Union with `with_`)
_ALLOWED_ROOTS: tuple[type[exp.Expression], ...] = tuple(
    cls
    for name in ("Select", "Union", "Intersect", "Except", "Subquery")
    if (cls := getattr(exp, name, None)) is not None
)


# Domain tables explicitly permitted for command Q&A read-only SQL.
# Excludes internal/private tables (`conversations`, `chat_messages`, `session_entries`,
# `pipeline_checkpoints`, `admission_events`, `admission_batches`, `sqlite_*`).
DEFAULT_ALLOWED_SQL_TABLES: frozenset[str] = frozenset(
    {
        "incidents",
        "dispatched_units",
        "field_updates",
        "fire_stations",
        "hydrants",
        "key_units",
        "fire_stats",
        "group_messages",
        "incident_views",
        "incident_reports",
    }
)


@dataclass(frozen=True)
class SQLQueryResult:
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    referenced_tables: tuple[str, ...]


def validate_readonly_sql(
    sql: str,
    *,
    allowed_tables: frozenset[str] | set[str] | None = DEFAULT_ALLOWED_SQL_TABLES,
) -> tuple[exp.Expression, tuple[str, ...]]:
    """Parse `sql` with `sqlglot` (SQLite dialect) and verify single-statement read-only AST.

    Enforces:
    - Exactly one read-only `SELECT` / `WITH ... SELECT` / set-op statement
    - Zero write/DDL/admin/extension nodes anywhere in the AST
    - Table allowlist (blocking private conversation, session-tree, and internal tables)

    Returns `(parsed_ast, referenced_table_names)` or raises `UnsafeSQLError`.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSQLError("SQL statement cannot be empty")

    cleaned = strip_leading_comments(sql).strip()
    if not cleaned:
        raise UnsafeSQLError("SQL contains only comments")

    # Parse and drop pure trailing comment-carrying Semicolon artifacts (e.g. `SELECT 1; -- note`)
    try:
        parsed_list = [
            stmt
            for stmt in sqlglot.parse(cleaned, read="sqlite")
            if stmt is not None and not isinstance(stmt, exp.Semicolon)
        ]
    except ParseError as exc:
        raise UnsafeSQLError(f"SQL failed AST parsing: {exc}") from exc

    if len(parsed_list) != 1:
        raise UnsafeSQLError(
            f"Only a single SQL statement is permitted (found {len(parsed_list)} statements)"
        )

    stmt = parsed_list[0]
    if not isinstance(stmt, _ALLOWED_ROOTS):
        raise UnsafeSQLError(
            f"Only read-only SELECT / WITH queries are permitted (got {type(stmt).__name__})"
        )

    cte_names = {
        cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE) if cte.alias_or_name
    }
    normalized_allowed = (
        frozenset(t.lower() for t in allowed_tables) if allowed_tables is not None else None
    )

    tables: list[str] = []
    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_EXPRESSIONS):
            raise UnsafeSQLError(
                f"Forbidden write/DDL/admin SQL node detected: {type(node).__name__}"
            )
        if isinstance(node, exp.Anonymous) and node.name.lower() in _FORBIDDEN_FUNCTIONS:
            raise UnsafeSQLError(f"Forbidden SQLite function detected: {node.name}")
        if isinstance(node, exp.Table) and node.name:
            tname = node.name.lower()
            if tname not in cte_names:
                if normalized_allowed is not None and tname not in normalized_allowed:
                    raise UnsafeSQLError(
                        f"Access to table '{node.name}' is not permitted by read-only SQL policy"
                    )
                if tname not in tables:
                    tables.append(tname)

    return stmt, tuple(tables)


def execute_readonly_sql(
    db_path: str | Path,
    sql: str,
    *,
    params: tuple[Any, ...] = (),
    max_rows: int = 500,
    allowed_tables: frozenset[str] | set[str] | None = DEFAULT_ALLOWED_SQL_TABLES,
) -> SQLQueryResult:
    """Validate SQL via `sqlglot` AST and execute over a read-only SQLite URI connection."""
    _, referenced_tables = validate_readonly_sql(sql, allowed_tables=allowed_tables)

    with get_readonly_connection(db_path) as conn:
        # Ensure `SQRT` is always available across all SQLite build configurations
        conn.create_function("sqrt", 1, lambda x: None if x is None else math.sqrt(float(x)))
        cursor = conn.execute(sql, params)
        raw_cols = [desc[0] for desc in (cursor.description or [])]
        # Disambiguate duplicate column labels deterministically
        columns: list[str] = []
        seen: dict[str, int] = {}
        for col in raw_cols:
            if col in seen:
                seen[col] += 1
                columns.append(f"{col}_{seen[col]}")
            else:
                seen[col] = 1
                columns.append(col)

        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        limited = fetched[:max_rows]
        rows = [{col: row[idx] for idx, col in enumerate(columns)} for row in limited]

    return SQLQueryResult(
        sql=sql,
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=truncated,
        referenced_tables=referenced_tables,
    )


def inspect_readonly_schema(
    db_path: str | Path,
    table_names: list[str] | None = None,
    *,
    allowed_tables: frozenset[str] | set[str] | None = DEFAULT_ALLOWED_SQL_TABLES,
) -> dict[str, Any]:
    """Read-only table catalog or column metadata inspection (restricted to allowed tables)."""
    normalized_allowed = (
        frozenset(t.lower() for t in allowed_tables) if allowed_tables is not None else None
    )
    with get_readonly_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        all_tables = [
            r["name"]
            for r in rows
            if normalized_allowed is None or r["name"].lower() in normalized_allowed
        ]
        if not table_names:
            return {"tables": all_tables}
        details: dict[str, list[dict[str, Any]]] = {}
        for tname in table_names:
            clean = tname.strip()
            if clean not in all_tables:
                continue
            cols = conn.execute(f'PRAGMA table_info("{clean}")').fetchall()
            details[clean] = [
                {
                    "name": c["name"],
                    "type": c["type"],
                    "notnull": bool(c["notnull"]),
                    "pk": bool(c["pk"]),
                }
                for c in cols
            ]
        return {"tables": list(details), "columns": details}
