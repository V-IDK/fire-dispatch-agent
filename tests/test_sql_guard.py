"""Adversarial SQL-injection and AST read-only guard test suite (`command/sql_guard.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fire_dispatch_agent.command.sql_guard import (
    UnsafeSQLError,
    execute_readonly_sql,
    inspect_readonly_schema,
    validate_readonly_sql,
)
from fire_dispatch_agent.storage import seed_sandbox


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "",
        "   -- only a comment",
        "DROP TABLE incidents",
        "DELETE FROM incidents WHERE 1=1",
        "INSERT INTO incidents (incident_id) VALUES ('HACK')",
        "UPDATE incidents SET status = 'closed'",
        "REPLACE INTO incidents (incident_id) VALUES ('HACK')",
        "ALTER TABLE incidents ADD COLUMN pwn TEXT",
        "CREATE TABLE pwn (id INT)",
        "ATTACH DATABASE ':memory:' AS pwn",
        "DETACH DATABASE main",
        "PRAGMA table_info(incidents)",
        "PRAGMA writable_schema = ON",
        "VACUUM",
        "BEGIN TRANSACTION",
        "COMMIT",
        "ROLLBACK",
        "SELECT * FROM incidents; DROP TABLE incidents;",
        "SELECT 1; DELETE FROM fire_stations;",
        "/* leading comment */ DELETE FROM hydrants",
        "WITH cte AS (SELECT 1) DELETE FROM incidents",
        "SELECT load_extension('/tmp/evil.so')",
        "SELECT sqlite_load_extension('/tmp/evil.so')",
        "SET @x = 1; SELECT @x;",
    ],
)
def test_ast_guard_blocks_all_unsafe_sql_vectors(unsafe_sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(unsafe_sql)


def test_ast_guard_allows_valid_select_cte_union_and_tracks_tables(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "sandbox.sqlite3")

    # Simple SELECT with leading comment
    res = execute_readonly_sql(
        db,
        "-- sqlId: test-1\nSELECT incident_id, district FROM incidents ORDER BY incident_id",
    )
    assert res.row_count >= 5
    assert "incidents" in res.referenced_tables
    assert res.truncated is False

    # WITH CTE + JOIN
    cte_sql = """
    WITH active_inc AS (
        SELECT incident_id, district FROM incidents WHERE status = '处置中'
    )
    SELECT a.incident_id, d.station_name
    FROM active_inc a
    JOIN dispatched_units d ON d.incident_id = a.incident_id
    """
    cte_res = execute_readonly_sql(db, cte_sql)
    assert cte_res.row_count >= 3
    assert "incidents" in cte_res.referenced_tables
    assert "dispatched_units" in cte_res.referenced_tables

    # UNION query
    union_res = execute_readonly_sql(
        db,
        "SELECT district FROM incidents UNION SELECT district FROM fire_stations",
    )
    assert union_res.row_count == 6

    # Row limit cap sets truncated=True
    capped = execute_readonly_sql(db, "SELECT * FROM fire_stats", max_rows=3)
    assert capped.row_count == 3
    assert capped.truncated is True

    # Controlled read-only schema introspection
    catalog = inspect_readonly_schema(db)
    assert "incidents" in catalog["tables"]
    cols = inspect_readonly_schema(db, ["incidents"])
    assert any(c["name"] == "incident_id" for c in cols["columns"]["incidents"])
