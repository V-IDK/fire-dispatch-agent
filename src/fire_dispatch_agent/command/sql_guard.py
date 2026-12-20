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


@dataclass(frozen=True)
class SQLQueryResult:
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    referenced_tables: tuple[str, ...]


def validate_readonly_sql(sql: str) -> tuple[exp.Expression, tuple[str, ...]]:
    """Parse `sql` with `sqlglot` (SQLite dialect) and verify single-statement read-only AST.

    Returns `(parsed_ast, referenced_table_names)` or raises `UnsafeSQLError`.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSQLError("SQL statement cannot be empty")

    cleaned = strip_leading_comments(sql).strip()
    if not cleaned:
        raise UnsafeSQLError("SQL contains only comments")

    # Strip at most one trailing semicolon before AST parsing; embedded semicolons fail below
    try:
        parsed_list = [stmt for stmt in sqlglot.parse(cleaned, read="sqlite") if stmt is not None]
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
            if tname not in tables:
                tables.append(tname)

    return stmt, tuple(tables)


def execute_readonly_sql(
    db_path: str | Path,
    sql: str,
    *,
    params: tuple[Any, ...] = (),
    max_rows: int = 500,
) -> SQLQueryResult:
    """Validate SQL via `sqlglot` AST and execute over a read-only SQLite URI connection."""
    _, referenced_tables = validate_readonly_sql(sql)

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
) -> dict[str, Any]:
    """Read-only table catalog or column metadata inspection (internal safe helper)."""
    with get_readonly_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        all_tables = [r["name"] for r in rows]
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
