"""Layer 1 canonical JSON serialization, strict parsing, and strict JSON Schema validation.

Kept dependency-free of upper layers (`storage/`, `admission/`, `intake/`, `command/`)
so Layer 1 modules (`llm/`, `knowledge/`, `observability/`) never depend upward.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from jsonschema import Draft202012Validator, validators

STRICT_TYPES = Draft202012Validator.TYPE_CHECKER.redefine(
    "integer", lambda checker, value: type(value) is int
).redefine(
    "number",
    lambda checker, value: (
        type(value) in (int, float) and (type(value) is int or math.isfinite(value))
    ),
)
StrictValidator = validators.extend(Draft202012Validator, type_checker=STRICT_TYPES)


def json_dumps_canonical(value: Any) -> str:
    """Serialize to deterministic UTF-8 JSON (sorted keys, compact, finite numbers only)."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_hash(value: Any) -> str:
    """Compute SHA-256 hex digest of deterministic canonical JSON."""
    return hashlib.sha256(json_dumps_canonical(value).encode("utf-8")).hexdigest()


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = item
    return result


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON number: {token}")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON number: {token}")
    return val


def strict_json_loads(text: str) -> Any:
    """Parse JSON strictly: reject duplicate keys, NaN/Infinity, and overflowing floats."""
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicates,
        parse_constant=_reject_constant,
        parse_float=_parse_finite_float,
    )


__all__ = [
    "STRICT_TYPES",
    "StrictValidator",
    "canonical_hash",
    "json_dumps_canonical",
    "strict_json_loads",
]
