"""Parameterized `sqlId` template catalog extracted from `SKILL.md` SQL blocks.

Ported cleanly from `GuideSqlCatalog.java` with an upgrade to true parameterized
SQLite binding (`?`) instead of raw string interpolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

LABEL_PREFIX = "-- sqlId: "
_SQL_FENCE_RE = re.compile(r"^\s*```\s*sql\b.*", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"@[A-Za-z_][A-Za-z0-9_]*")
_INCIDENT_PLACEHOLDER_RE = re.compile(r"@incident_id\b")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


@dataclass(frozen=True)
class AnnotatedGuide:
    text: str
    sqls: dict[str, str]


def strip_leading_comments(sql: str) -> str:
    """Remove leading whitespace, `--` line comments, and `/* ... */` block comments."""
    s = (sql or "").lstrip()
    while True:
        if s.startswith("--"):
            eol = s.find("\n")
            s = "" if eol < 0 else s[eol + 1 :].lstrip()
        elif s.startswith("/*"):
            end = s.find("*/", 2)
            s = "" if end < 0 else s[end + 2 :].lstrip()
        else:
            return s


def _skip_quoted(text: str, idx: int, quote: str) -> int:
    j = idx + 1
    n = len(text)
    while j < n:
        ch = text[j]
        if ch == "\\" and quote != "`":
            j += 2
        elif ch == quote:
            if j + 1 < n and text[j + 1] == quote:
                j += 2
            else:
                return j + 1
        else:
            j += 1
    return n


def statement_spans(sql: str) -> list[tuple[int, int]]:
    """Split SQL into statement spans `[start, end)` by top-level semicolons."""
    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`"):
            i = _skip_quoted(sql, i, ch)
        elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
            eol = sql.find("\n", i)
            i = n if eol < 0 else eol + 1
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            end = sql.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif ch == ";":
            spans.append((start, i))
            i += 1
            start = i
        else:
            i += 1
    if start < n:
        spans.append((start, n))
    return spans


def _only_incident_placeholders(sql: str) -> bool:
    for match in _PLACEHOLDER_RE.finditer(sql):
        if match.group(0) != "@incident_id":
            return False
    return True


def _heading_prefix(title: str, stop_pattern: str) -> str:
    head = re.split(stop_pattern, title.strip(), maxsplit=1)[0]
    head = re.sub(r"\s+", "", head)
    if not head:
        head = "SQL"
    return head[:20]


def _annotate_block(
    content: str,
    base: str,
    counters: dict[str, int],
    sqls: dict[str, str],
) -> str:
    parts: list[str] = []
    copied = 0
    for span_start, span_end in statement_spans(content):
        start = span_start
        while start < span_end and content[start].isspace():
            start += 1
        executable = strip_leading_comments(content[start:span_end]).strip()
        if not executable:
            continue
        counters[base] = counters.get(base, 0) + 1
        sql_id = f"{base}-{counters[base]}"
        if not _only_incident_placeholders(executable):
            continue
        existing = sqls.get(sql_id)
        if existing is not None and existing != executable:
            suffix = 2
            while f"{sql_id}_{suffix}" in sqls and sqls[f"{sql_id}_{suffix}"] != executable:
                suffix += 1
            sql_id = f"{sql_id}_{suffix}"
        sqls[sql_id] = executable
        line_start = content.rfind("\n", 0, start) + 1
        indent = content[line_start:start]
        parts.append(content[copied:start])
        parts.append(f"{LABEL_PREFIX}{sql_id}\n")
        parts.append(indent if indent.isspace() else "")
        copied = start
    parts.append(content[copied:])
    return "".join(parts)


def annotate_guide_sqls(guide_markdown: str) -> AnnotatedGuide:
    """Insert `-- sqlId: <id>` before eligible SQL blocks and return `(annotated_text, sql_map)`."""
    if not guide_markdown:
        return AnnotatedGuide(text="", sqls={})

    sqls: dict[str, str] = {}
    counters: dict[str, int] = {}
    out_parts: list[str] = []
    block_lines: list[str] = []
    base = "指南"
    in_fence = False
    is_sql_fence = False

    lines = guide_markdown.split("\n")
    for idx, line in enumerate(lines):
        eol = "\n" if idx < len(lines) - 1 else ""
        if in_fence:
            if not line.strip().startswith("```"):
                block_lines.append(line + "\n")
                continue
            block_text = "".join(block_lines)
            out_parts.append(
                _annotate_block(block_text, base, counters, sqls) if is_sql_fence else block_text
            )
            in_fence = False
            is_sql_fence = False
            block_lines = []
        elif line.strip().startswith("```"):
            in_fence = True
            is_sql_fence = bool(_SQL_FENCE_RE.match(line))
            block_lines = []
        elif line.startswith("## "):
            base = _heading_prefix(line[3:], r"[（(：:]")
            counters[base] = 0
        elif line.startswith("### "):
            base = _heading_prefix(line[4:], r"[：:]")
            counters[base] = 0
        out_parts.append(line + eol)

    if in_fence:
        raw_block = "".join(block_lines)
        out_parts.append(raw_block[:-1] if raw_block.endswith("\n") else raw_block)

    return AnnotatedGuide(text="".join(out_parts), sqls=sqls)


def bind_incident_parameters(
    sql: str,
    incident_id: str | None,
) -> tuple[str, tuple[Any, ...]]:
    """Safely convert `@incident_id` placeholders into SQLite `?` bound parameters."""
    matches = list(_INCIDENT_PLACEHOLDER_RE.finditer(sql))
    if not matches:
        return sql, ()
    if not incident_id or not incident_id.strip():
        raise ValueError("This SQL template requires an active incident_id")
    clean_id = incident_id.strip()
    if not SAFE_ID_RE.fullmatch(clean_id):
        raise ValueError(f"Unsafe incident_id format: {clean_id!r}")
    bound_sql = _INCIDENT_PLACEHOLDER_RE.sub("?", sql)
    params = tuple(clean_id for _ in matches)
    return bound_sql, params
