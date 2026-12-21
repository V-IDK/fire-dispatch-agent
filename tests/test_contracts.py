"""Unit tests for A_v2 contract schema & provenance validation (`admission/contracts.py`)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from fire_dispatch_agent.admission.contracts import (
    ContractValidationError,
    assert_valid,
    canonical_hash,
    strict_json_loads,
    validate_document,
)


def _synthetic_case() -> dict[str, Any]:
    return {
        "incident_id": "INC_SYN_01",
        "call_id": "CALL_SYN_01",
        "text_version": "text_v1_synthetic",
        "content_hash": "a" * 64,
        "cutoff_id": "end",
        "cutoff_turn": 3,
    }


def _synthetic_task_input() -> dict[str, Any]:
    return {
        "schema_version": "A_v2_candidate.1",
        "object_type": "task_input",
        "case": _synthetic_case(),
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


def _synthetic_evidence() -> dict[str, Any]:
    return {
        "schema_version": "A_v2_candidate.1",
        "object_type": "evidence",
        "case": _synthetic_case(),
        "evidence_id": "EVI_2",
        "turn_id": "T2",
        "turn_index": 2,
        "start": 0,
        "end": 14,
        "quote": "青松小区，好像有人困在4楼。",
        "source_kind": "caller",
        "observed_turn": 2,
        "coordinate_system": "unicode_codepoint",
    }


def test_valid_task_input_and_evidence_pass_contract_validation() -> None:
    task = _synthetic_task_input()
    assert_valid(task)

    evidence = _synthetic_evidence()
    assert_valid(evidence, context={"task_input": task})


def test_evidence_bad_slice_and_role_mismatch_rejected() -> None:
    task = _synthetic_task_input()
    bad_slice = _synthetic_evidence()
    bad_slice["quote"] = "青松小区，好像有人困在5楼。"
    errors = validate_document(bad_slice, context={"task_input": task})
    assert any(e["code"] == "quote_mismatch" for e in errors)

    bad_role = _synthetic_evidence()
    bad_role["source_kind"] = "dispatcher"
    errors = validate_document(bad_role, context={"task_input": task})
    assert any(e["code"] == "evidence_source_kind" for e in errors)


def test_gold_namespace_blocked_outside_annotation() -> None:
    task = _synthetic_task_input()
    ev = _synthetic_evidence()
    ev["evidence_id"] = "GOLD_EVI_1"
    with pytest.raises(ContractValidationError) as exc_info:
        assert_valid(ev, context={"task_input": task})
    assert any(e["code"] == "gold_access" for e in exc_info.value.errors)


def test_strict_types_reject_bool_as_integer_and_duplicate_json_keys() -> None:
    task = _synthetic_task_input()
    bad_task = deepcopy(task)
    bad_task["case"]["cutoff_turn"] = True
    errors = validate_document(bad_task)
    assert any(e["code"] == "schema_type" for e in errors)

    with pytest.raises(ValueError, match="Duplicate JSON key"):
        strict_json_loads('{"a": 1, "a": 2}')

    with pytest.raises(ValueError, match="Non-finite"):
        strict_json_loads('{"x": NaN}')


def test_state_hash_tampering_detected() -> None:
    task = _synthetic_task_input()
    ev = _synthetic_evidence()
    subject = {
        "schema_version": "A_v2_candidate.1",
        "object_type": "subject",
        "case": _synthetic_case(),
        "subject_id": "SUBJ_1",
        "subject_type": "incident_building",
        "label": "青松小区",
        "parent_subject_ref": None,
        "evidence_refs": ["EVI_2"],
    }
    fact = {
        "schema_version": "A_v2_candidate.1",
        "object_type": "fact",
        "case": _synthetic_case(),
        "fact_id": "FACT_1",
        "subject_ref": "SUBJ_1",
        "slot": "incident_address",
        "scope": "scene",
        "raw_value": "青松小区",
        "normalized_value": "青松小区",
        "normalization_refs": [],
        "polarity": "positive",
        "epistemic": "asserted",
        "speech_act": "statement",
        "source_kind": "caller",
        "observed_turn": 2,
        "valid_time_status": "unspecified",
        "valid_time_text": None,
        "evidence_refs": ["EVI_2"],
        "context_required": False,
        "lifecycle": "active",
        "origin_candidate_ref": None,
    }
    op = {
        "schema_version": "A_v2_candidate.1",
        "object_type": "operation",
        "case": _synthetic_case(),
        "operation_id": "OP_1",
        "operation_type": "ADD",
        "observed_turn": 2,
        "target_fact_ids": [],
        "new_fact_id": "FACT_1",
        "evidence_refs": ["EVI_2"],
        "depends_on": [],
        "time_relation": "not_applicable",
        "status": "accepted",
        "reason": None,
    }
    state_body = {
        "schema_version": "A_v2_candidate.1",
        "object_type": "state",
        "case": _synthetic_case(),
        "state_id": "STATE_1",
        "state_version": 1,
        "observed_turn": 3,
        "subjects": [subject],
        "evidence": [ev],
        "facts": [fact],
        "operations": [op],
        "active_fact_refs": ["FACT_1"],
        "relations": [],
        "slot_coverage": [],
        "previous_state_ref": None,
    }
    state = {**state_body, "state_hash": canonical_hash(state_body)}
    assert_valid(state, context={"task_input": task})

    tampered = deepcopy(state)
    tampered["state_hash"] = "0" * 64
    errors = validate_document(tampered, context={"task_input": task})
    assert any(e["code"] == "state_hash" for e in errors)


def test_all_contract_kinds_compile_from_shared_bundle() -> None:
    from fire_dispatch_agent.admission.contracts import DEFAULT_ROOT, KINDS, _compiled_schema

    bundle_raw = (DEFAULT_ROOT / "schemas" / "A_v2" / "bundle.schema.json").read_bytes()
    for kind in sorted(KINDS):
        validator = _compiled_schema(bundle_raw, kind)
        assert validator.schema["$ref"] == f"#/$defs/{kind}"

