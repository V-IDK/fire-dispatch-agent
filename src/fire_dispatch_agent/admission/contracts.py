"""A_v2 `task_input` external entry contract validator (JSON Schema + turn/time/cutoff checks)."""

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

__all__ = [
    "ContractValidationError",
    "DEFAULT_ROOT",
    "STRICT_TYPES",
    "StrictValidator",
    "VERSION",
    "assert_valid",
    "canonical_hash",
    "json_dumps_canonical",
    "strict_json_loads",
    "validate_document",
]


@lru_cache(maxsize=8)
def _compiled_task_schema(bundle_path: str, mtime_ns: int, size: int) -> Any:
    del mtime_ns, size
    base = json.loads(Path(bundle_path).read_bytes())
    if not isinstance(base.get("$defs"), dict) or "task_input" not in base["$defs"]:
        raise ValueError("Schema bundle missing $defs/task_input")
    return StrictValidator(
        {
            **base,
            "$id": f"urn:fire119:{VERSION}:task_input",
            "title": "task_input",
            "$ref": "#/$defs/task_input",
        }
    )


def validate_document(
    document: Any,
    *,
    project_root: str | Path = DEFAULT_ROOT,
) -> list[dict[str, str]]:
    """Validate an incoming A_v2 `task_input` payload once at the system entry boundary."""
    if not isinstance(document, Mapping):
        return [{"code": "schema_type", "path": "", "message": "Contract must be a JSON object"}]
    if document.get("object_type") != "task_input":
        return [
            {
                "code": "object_type",
                "path": "/object_type",
                "message": "Expected object_type='task_input'",
            }
        ]

    bundle_path = Path(project_root).resolve() / "schemas" / "A_v2" / "bundle.schema.json"
    stat = bundle_path.stat()
    validator = _compiled_task_schema(str(bundle_path), stat.st_mtime_ns, stat.st_size)
    errors = [
        {
            "code": f"schema_{err.validator}",
            "path": "/"
            + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in err.absolute_path)
            if err.absolute_path
            else "",
            "message": f"Schema constraint failed: {err.validator}",
        }
        for err in validator.iter_errors(document)
    ]
    if errors:
        return errors

    turns, case = document["turns"], document["case"]
    limit = case["cutoff_turn"]
    seen_ids: set[str] = set()
    for idx, turn in enumerate(turns):
        tid = turn["turn_id"]
        if tid in seen_ids:
            errors.append(
                {
                    "code": "duplicate_id",
                    "path": f"/turns/{idx}/turn_id",
                    "message": f"Duplicate turn_id: {tid}",
                }
            )
        seen_ids.add(tid)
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
                "message": "Segments must have unique increasing indices within cutoff",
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
    src_indices = [t["source_segment_index"] for t in turns]
    if src_indices != sorted(set(src_indices)):
        errors.append(
            {
                "code": "source_segment_order",
                "path": "/turns",
                "message": "Source segment indices must be unique and increasing",
            }
        )
    return errors


def assert_valid(document: Any, *, project_root: str | Path = DEFAULT_ROOT) -> None:
    if errors := validate_document(document, project_root=project_root):
        raise ContractValidationError(errors)
