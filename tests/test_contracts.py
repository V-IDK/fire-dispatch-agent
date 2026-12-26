"""Unit tests for A_v2 `task_input` contract schema & boundary validation."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from fire_dispatch_agent.admission.contracts import (
    DEFAULT_ROOT,
    ContractValidationError,
    assert_valid,
    strict_json_loads,
    validate_document,
)


def _synthetic_task_input() -> dict[str, Any]:
    return {
        "schema_version": "A_v2_candidate.1",
        "object_type": "task_input",
        "case": {
            "incident_id": "INC_SYN_01",
            "call_id": "CALL_SYN_01",
            "text_version": "text_v1_synthetic",
            "content_hash": "a" * 64,
            "cutoff_id": "end",
            "cutoff_turn": 3,
        },
        "turn_unit_kind": "segment",
        "turns": [
            {
                "turn_id": "T1",
                "turn_index": 1,
                "source_segment_index": 1,
                "role": "dispatcher",
                "text": "哪里？有人被困吗？",
                "start_time": None,
                "end_time": None,
            },
            {
                "turn_id": "T2",
                "turn_index": 2,
                "source_segment_index": 2,
                "role": "caller",
                "text": "青松小区，好像有人困在4楼。",
                "start_time": None,
                "end_time": None,
            },
            {
                "turn_id": "T3",
                "turn_index": 3,
                "source_segment_index": 3,
                "role": "caller",
                "text": "不是4楼，是5楼。",
                "start_time": None,
                "end_time": None,
            },
        ],
        "source_refs": ["SYNTHETIC_SOURCE"],
        "normalization_version": "normalize_v1.0.0",
        "anonymization_version": "not_applied",
        "role_status": "synthetic_fixture_only",
        "knowledge_release_ref": None,
        "metadata": {},
        "quality": {
            "full_call_completeness": "not_fully_verified",
            "role_mapping_status": "synthetic_fixture_only",
            "true_turn_boundaries_verified": False,
            "scope": "pilot_development",
            "formal_outer_test_eligible": False,
        },
    }


def test_valid_task_input_passes_contract_validation() -> None:
    assert_valid(_synthetic_task_input())


def test_task_input_rejects_bad_order_duplicate_ids_and_reversed_times() -> None:
    base = _synthetic_task_input()

    dup = deepcopy(base)
    dup["turns"][1]["turn_id"] = "T1"
    assert any(e["code"] == "duplicate_id" for e in validate_document(dup))

    bad_time = deepcopy(base)
    bad_time["turns"][0]["start_time"] = 5.0
    bad_time["turns"][0]["end_time"] = 2.0
    assert any(e["code"] == "segment_time" for e in validate_document(bad_time))

    bad_cutoff = deepcopy(base)
    bad_cutoff["case"]["cutoff_turn"] = 9
    assert any(e["code"] == "cutoff_boundary" for e in validate_document(bad_cutoff))

    with pytest.raises(ContractValidationError):
        assert_valid({"object_type": "unknown"})


def test_strict_types_reject_bool_as_integer_and_duplicate_json_keys() -> None:
    bad_task = _synthetic_task_input()
    bad_task["case"]["cutoff_turn"] = True
    errors = validate_document(bad_task)
    assert any(e["code"] == "schema_type" for e in errors)

    with pytest.raises(ValueError, match="Duplicate JSON key"):
        strict_json_loads('{"a": 1, "a": 2}')

    with pytest.raises(ValueError, match="Non-finite"):
        strict_json_loads('{"x": NaN}')


def test_task_input_schema_compiles_from_bundle() -> None:
    from fire_dispatch_agent.admission.contracts import _compiled_task_schema

    bundle_path = DEFAULT_ROOT / "schemas" / "A_v2" / "bundle.schema.json"
    stat = bundle_path.stat()
    validator = _compiled_task_schema(str(bundle_path), stat.st_mtime_ns, stat.st_size)
    assert validator.schema["$ref"] == "#/$defs/task_input"
