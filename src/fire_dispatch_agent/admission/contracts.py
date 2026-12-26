"""A_v2 `task_input` intake contract validator (JSON Schema + turn/time/cutoff checks)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from fire_dispatch_agent.admission.errors import ContractValidationError
from fire_dispatch_agent.config import detect_project_root
from fire_dispatch_agent.json_utils import (
    STRICT_TYPES,
    StrictValidator,
    canonical_hash,
    json_dumps_canonical,
    strict_json_loads,
)

VERSION = "A_v2_candidate.1"
DEFAULT_ROOT = detect_project_root()
KINDS = frozenset({"task_input"})

__all__ = [
    "ContractValidationError",
    "DEFAULT_ROOT",
    "KINDS",
    "STRICT_TYPES",
    "StrictValidator",
    "VERSION",
    "assert_valid",
    "canonical_hash",
    "json_dumps_canonical",
    "strict_json_loads",
    "validate_document",
]


@lru_cache(maxsize=16)
def _compiled_task_schema(bundle_path_str: str, mtime_ns: int, size: int) -> Any:
    del mtime_ns, size
    base = json.loads(Path(bundle_path_str).read_bytes())
    defs = base.get("$defs")
    if not isinstance(defs, dict) or "task_input" not in defs:
        raise ValueError("Schema bundle missing $defs/task_input")
    schema = {
        **base,
        "$id": f"urn:fire119:{VERSION}:task_input",
        "title": "task_input",
        "$ref": "#/$defs/task_input",
    }
    return StrictValidator(schema)


def _pointer(*parts: Any) -> str:
    if not parts:
        return ""
    return "/" + "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def validate_document(
    document: Any,
    context: Mapping[str, Any] | None = None,
    *,
    project_root: str | Path = DEFAULT_ROOT,
) -> list[dict[str, str]]:
    """Validate an A_v2 `task_input` document and return a list of structured errors."""
    del context
    if not isinstance(document, Mapping):
        return [{"code": "schema_type", "path": "", "message": "Contract must be a JSON object"}]
    if document.get("object_type") != "task_input":
        return [
            {
                "code": "object_type",
                "path": "/object_type",
                "message": "Unknown contract object type (expected 'task_input')",
            }
        ]

    bundle_path = Path(project_root).resolve() / "schemas" / "A_v2" / "bundle.schema.json"
    try:
        stat = bundle_path.stat()
        validator = _compiled_task_schema(str(bundle_path), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError) as exc:
        return [
            {
                "code": "schema_unavailable",
                "path": "",
                "message": f"Local contract schema cannot be loaded: {type(exc).__name__}",
            }
        ]

    errors: list[dict[str, str]] = []
    for err in validator.iter_errors(document):
        errors.append(
            {
                "code": f"schema_{err.validator}",
                "path": _pointer(*err.absolute_path),
                "message": f"Schema constraint failed: {err.validator}",
            }
        )
    if errors:
        return errors

    turns = document["turns"]
    case = document["case"]
    limit = case["cutoff_turn"]

    seen_turn_ids: set[str] = set()
    for idx, turn in enumerate(turns):
        tid = turn["turn_id"]
        if tid in seen_turn_ids:
            errors.append(
                {
                    "code": "duplicate_id",
                    "path": f"/turns/{idx}/turn_id",
                    "message": f"Duplicate turn_id: {tid}",
                }
            )
        seen_turn_ids.add(tid)

        start, end = turn["start_time"], turn["end_time"]
        if (start is None) != (end is None) or (start is not None and end < start):
            errors.append(
                {
                    "code": "segment_time",
                    "path": f"/turns/{idx}",
                    "message": "Segment times must be an ordered pair or both null",
                }
            )

    indices = [t["turn_index"] for t in turns]
    if indices != sorted(set(indices)) or indices[-1] > limit:
        errors.append(
            {
                "code": "turn_order",
                "path": "/turns",
                "message": "Segments must have unique increasing indices within the cutoff",
            }
        )
    if case["cutoff_id"] == "end" and indices[-1] != limit:
        errors.append(
            {
                "code": "cutoff_boundary",
                "path": "/case/cutoff_turn",
                "message": "End cutoff must equal the last visible segment",
            }
        )
    source_indices = [t["source_segment_index"] for t in turns]
    if source_indices != sorted(set(source_indices)):
        errors.append(
            {
                "code": "source_segment_order",
                "path": "/turns",
                "message": "Source segment order must be unique and increasing",
            }
        )
    return errors


def assert_valid(
    document: Any,
    context: Mapping[str, Any] | None = None,
    *,
    project_root: str | Path = DEFAULT_ROOT,
) -> None:
    """Validate an A_v2 `task_input` document, raising `ContractValidationError` on failure."""
    errors = validate_document(document, context, project_root=project_root)
    if errors:
        raise ContractValidationError(errors)
