"""Unit tests for the 7-operation DAG admission engine, citations, replay & append-only ledger."""

from __future__ import annotations

import sqlite3
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from fire_dispatch_agent.admission.contracts import canonical_hash
from fire_dispatch_agent.admission.engine import admit_proposal, topological_order
from fire_dispatch_agent.admission.errors import AdmissionError, StateConflictError
from fire_dispatch_agent.admission.evidence import use_turn_ids
from fire_dispatch_agent.storage.repository import StorageRepository


def _base_task_input() -> dict[str, Any]:
    turns = [
        {
            "turn_id": "T1",
            "turn_index": 1,
            "source_segment_index": 1,
            "role": "dispatcher",
            "text": "您好，119指挥中心，请问哪里发生警情？",
        },
        {
            "turn_id": "T2",
            "turn_index": 2,
            "source_segment_index": 2,
            "role": "caller",
            "text": "明湖市东城区梧桐路88号青松小区3栋4楼冒烟，好像有3个人被困。",
        },
        {
            "turn_id": "T3",
            "turn_index": 3,
            "source_segment_index": 3,
            "role": "caller",
            "text": "刚才看错了，是5楼，不是4楼。",
        },
        {
            "turn_id": "T4",
            "turn_index": 4,
            "source_segment_index": 4,
            "role": "caller",
            "text": "对，就是青松小区3栋5楼。",
        },
        {
            "turn_id": "T5",
            "turn_index": 5,
            "source_segment_index": 5,
            "role": "caller",
            "text": "10点15分现在窗户已经看到明火了。",
        },
        {
            "turn_id": "T6",
            "turn_index": 6,
            "source_segment_index": 6,
            "role": "caller",
            "text": "刚才说3个人被困不确定，先别算3个，我也不清楚里面几个人。",
        },
        {
            "turn_id": "T7",
            "turn_index": 7,
            "source_segment_index": 7,
            "role": "third_party",
            "text": "不对，5楼其实没人，刚才4楼和5楼说法对不上。",
        },
    ]
    return {
        "schema_version": "A_v2_candidate.1",
        "object_type": "task_input",
        "case": {
            "incident_id": "INC_TEST_001",
            "call_id": "CALL_TEST_001",
            "text_version": "text_v1_test",
            "content_hash": canonical_hash(turns),
            "cutoff_id": "end",
            "cutoff_turn": 7,
        },
        "turns": turns,
    }


def _empty_knowledge() -> dict[str, Any]:
    return {"policy_rules": [], "knowledge_refs": []}


def _make_evidence(temp_id: str, turn: dict[str, Any], quote: str | None = None) -> dict[str, Any]:
    text = turn["text"]
    q = text if quote is None else quote
    start = text.find(q)
    end = start + len(q) if start >= 0 else len(q)
    return {
        "temp_id": temp_id,
        "turn_id": turn["turn_id"],
        "quote": q,
        "start": start,
        "end": end,
        "location_status": "located",
        "match_spans": [{"start": start, "end": end}],
        "turn_index": turn["turn_index"],
        "source_kind": turn["role"],
        "coordinate_system": "unicode_codepoint",
    }


def _make_candidate(
    temp_id: str,
    subject_ref: str,
    relation: str,
    raw_value: str,
    proposed_value: Any,
    evidence_refs: list[str],
    observed_turn: int,
    *,
    epistemic: str = "asserted",
    polarity: str = "positive",
    source_kind: str = "caller",
    valid_time_status: str = "unspecified",
    valid_time_text: str | None = None,
) -> dict[str, Any]:
    basis = (
        {"kind": "none", "refs": [], "explanation": None}
        if proposed_value is None
        else {"kind": "literal", "refs": [], "explanation": "直接来自原话"}
    )
    return {
        "temp_id": temp_id,
        "subject_ref": subject_ref,
        "relation": relation,
        "scope": "scene",
        "raw_value": raw_value,
        "proposed_value": proposed_value,
        "unit": None,
        "normalization_basis": basis,
        "knowledge_rule_refs": [],
        "normalization_candidates": [],
        "polarity": polarity,
        "epistemic": epistemic,
        "speech_act": "statement",
        "source_kind": source_kind,
        "source_context": None,
        "valid_time_status": valid_time_status,
        "valid_time_text": valid_time_text,
        "context_required": False,
        "evidence_refs": evidence_refs,
        "observed_turn": observed_turn,
        "observed_turn_basis": "max_evidence_turn",
        "proposal_status": "proposed",
        "review_status": "pending_admission",
    }


def _all_seven_ops_proposal(task_input: dict[str, Any]) -> dict[str, Any]:
    turns = {t["turn_id"]: t for t in task_input["turns"]}
    ev2 = _make_evidence("e2", turns["T2"])
    ev3 = _make_evidence("e3", turns["T3"])
    ev4 = _make_evidence("e4", turns["T4"])
    ev5 = _make_evidence("e5", turns["T5"])
    ev6 = _make_evidence("e6", turns["T6"])
    ev7 = _make_evidence("e7", turns["T7"])

    return {
        "schema_version": "extraction_proposal.1",
        "status": "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": deepcopy(task_input["case"]),
        "extraction_status": "complete",
        "completion_reason": None,
        "subjects": [
            {
                "temp_id": "s1",
                "subject_type": "incident_building",
                "label": "青松小区3栋",
                "parent_ref": None,
                "evidence_refs": ["e2"],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            },
            {
                "temp_id": "s2",
                "subject_type": "trapped_person",
                "label": "可能被困人员",
                "parent_ref": "s1",
                "evidence_refs": ["e2"],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            },
        ],
        "evidence": [ev2, ev3, ev4, ev5, ev6, ev7],
        "candidates": [
            _make_candidate("c_floor4", "s1", "incident_floor", turns["T2"]["text"], 4, ["e2"], 2),
            _make_candidate("c_floor5", "s1", "incident_floor", turns["T3"]["text"], 5, ["e3"], 3),
            _make_candidate(
                "c_phenom_smoke",
                "s1",
                "observed_phenomenon",
                turns["T2"]["text"],
                "冒烟",
                ["e2"],
                2,
            ),
            _make_candidate(
                "c_phenom_fire",
                "s1",
                "observed_phenomenon",
                turns["T5"]["text"],
                "窗户已经看到明火",
                ["e5"],
                5,
                valid_time_status="explicit_text",
                valid_time_text="10点15分",
            ),
            _make_candidate(
                "c_trapped3",
                "s2",
                "trapped_count",
                turns["T2"]["text"],
                3,
                ["e2"],
                2,
                epistemic="uncertain",
            ),
            _make_candidate(
                "c_occ_a",
                "s2",
                "initial.occupancy",
                turns["T2"]["text"],
                "好像有3个人被困",
                ["e2"],
                2,
                epistemic="uncertain",
            ),
            _make_candidate(
                "c_occ_b",
                "s2",
                "initial.occupancy",
                turns["T7"]["text"],
                "5楼其实没人",
                ["e7"],
                7,
                source_kind="third_party",
            ),
        ],
        "operations": [
            {
                "temp_id": "op_add_floor4",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_floor4",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "首次报出4楼",
                "observed_turn": 2,
            },
            {
                "temp_id": "op_add_smoke",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_phenom_smoke",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "首次报出冒烟",
                "observed_turn": 2,
            },
            {
                "temp_id": "op_add_trapped3",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_trapped3",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "首次提及3人",
                "observed_turn": 2,
            },
            {
                "temp_id": "op_add_occ_a",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_occ_a",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "人员在场陈述A",
                "observed_turn": 2,
            },
            {
                "temp_id": "op_correct_floor5",
                "operation_type": "CORRECT",
                "target_refs": ["c_floor4"],
                "new_candidate_ref": "c_floor5",
                "evidence_refs": ["e3"],
                "depends_on": ["op_add_floor4"],
                "time_relation": "same_scope",
                "reason": "报警人更正为5楼",
                "observed_turn": 3,
            },
            {
                "temp_id": "op_confirm_floor5",
                "operation_type": "CONFIRM",
                "target_refs": ["c_floor5"],
                "new_candidate_ref": None,
                "evidence_refs": ["e4"],
                "depends_on": ["op_correct_floor5"],
                "time_relation": "not_applicable",
                "reason": "再次确认5楼",
                "observed_turn": 4,
            },
            {
                "temp_id": "op_update_fire",
                "operation_type": "UPDATE_EVENT_STATE",
                "target_refs": ["c_phenom_smoke"],
                "new_candidate_ref": "c_phenom_fire",
                "evidence_refs": ["e5"],
                "depends_on": ["op_add_smoke"],
                "time_relation": "later_state",
                "reason": "10点15分出现明火",
                "observed_turn": 5,
            },
            {
                "temp_id": "op_retract_trapped3",
                "operation_type": "RETRACT",
                "target_refs": ["c_trapped3"],
                "new_candidate_ref": None,
                "evidence_refs": ["e6"],
                "depends_on": ["op_add_trapped3"],
                "time_relation": "not_applicable",
                "reason": "报警人撤回3人估计",
                "observed_turn": 6,
            },
            {
                "temp_id": "op_add_occ_b",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_occ_b",
                "evidence_refs": ["e7"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "第三方称无人",
                "observed_turn": 7,
            },
            {
                "temp_id": "op_conflict_occ",
                "operation_type": "LINK_CONFLICT",
                "target_refs": ["c_occ_a", "c_occ_b"],
                "new_candidate_ref": None,
                "evidence_refs": ["e7"],
                "depends_on": ["op_add_occ_a", "op_add_occ_b"],
                "time_relation": "same_scope",
                "reason": "在场人员说法冲突",
                "observed_turn": 7,
            },
            {
                "temp_id": "op_noop",
                "operation_type": "NO_OP",
                "target_refs": [],
                "new_candidate_ref": None,
                "evidence_refs": ["e7"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "记录无额外变更",
                "observed_turn": 7,
            },
        ],
        "issues": [],
    }


def test_all_seven_ops_commit_replay_and_three_column_view(tmp_path: Path) -> None:
    task = _base_task_input()
    proposal = _all_seven_ops_proposal(task)
    db_path = tmp_path / "ledger.sqlite3"

    # Also test extraction_proposal.2 round-trip via use_turn_ids -> materialize_for_admission
    compact = use_turn_ids(proposal, task)
    assert compact["schema_version"] == "extraction_proposal.2"

    result = admit_proposal(
        task_input=task,
        proposal=compact,
        knowledge=_empty_knowledge(),
        db_path=db_path,
        batch_id="batch-001",
    )

    assert result["execution"]["status"] == "applied"
    assert len(result["execution"]["applied_operations"]) == 11

    view = result["view"]
    current_relations = {f["relation"]: f["proposed_value"] for f in view["current_facts"]}
    assert current_relations["incident_floor"] == 5
    assert current_relations["observed_phenomenon"] == "窗户已经看到明火"
    # Retracted trapped_count and superseded/corrected old facts MUST NOT appear in current
    assert "trapped_count" not in current_relations
    # Conflicting occupancy claims MUST land in disputed_facts
    assert len(view["disputed_facts"]) == 2
    assert len(view["unresolved_conflicts"]) == 1

    # Confirm persisted incident_views keyed by incident_id
    repo = StorageRepository(db_path)
    saved_views = repo.get_incident_views("INC_TEST_001")
    assert len(saved_views) == 1
    assert saved_views[0]["view"] == view

    # Idempotent repeat with same batch_id and same content succeeds
    repeat = admit_proposal(
        task_input=task,
        proposal=compact,
        knowledge=_empty_knowledge(),
        db_path=db_path,
        batch_id="batch-001",
    )
    assert repeat["state"] == result["state"]


def test_append_only_sqlite_triggers_forbid_update_and_delete(tmp_path: Path) -> None:
    task = _base_task_input()
    proposal = _all_seven_ops_proposal(task)
    db_path = tmp_path / "append_only.sqlite3"

    admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge=_empty_knowledge(),
        db_path=db_path,
        batch_id="batch-001",
    )

    conn = sqlite3.connect(str(db_path))
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE admission_events SET event_json = '{}' WHERE sequence = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM admission_events WHERE sequence = 1")
    finally:
        conn.close()


def test_bad_slice_and_cross_role_citations_quarantine_candidates(tmp_path: Path) -> None:
    task = _base_task_input()
    turns = {t["turn_id"]: t for t in task["turns"]}
    bad_ev = _make_evidence("e_bad_slice", turns["T2"])
    bad_ev["quote"] = "篡改的引文"
    cross_role_ev = _make_evidence("e_bad_role", turns["T2"])
    cross_role_ev["source_kind"] = "dispatcher"

    proposal = {
        "schema_version": "extraction_proposal.1",
        "status": "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": deepcopy(task["case"]),
        "extraction_status": "complete",
        "completion_reason": None,
        "subjects": [
            {
                "temp_id": "s1",
                "subject_type": "incident_building",
                "label": "建筑",
                "parent_ref": None,
                "evidence_refs": [],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            }
        ],
        "evidence": [bad_ev, cross_role_ev],
        "candidates": [
            _make_candidate(
                "c1", "s1", "incident_address", "篡改的引文", "篡改的引文", ["e_bad_slice"], 2
            ),
            _make_candidate(
                "c2", "s1", "incident_address", turns["T2"]["text"], "青松小区", ["e_bad_role"], 2
            ),
        ],
        "operations": [
            {
                "temp_id": "op1",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c1",
                "evidence_refs": ["e_bad_slice"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "bad slice",
                "observed_turn": 2,
            },
            {
                "temp_id": "op2",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c2",
                "evidence_refs": ["e_bad_role"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "cross role",
                "observed_turn": 2,
            },
        ],
        "issues": [],
    }

    result = admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge=_empty_knowledge(),
        db_path=tmp_path / "bad_ev.sqlite3",
        batch_id="batch-bad",
    )
    assert result["view"]["current_facts"] == []
    assert len(result["view"]["pending_candidates"]) == 2
    assert "quote_slice_mismatch" in result["receipt"]["evidence_problems"]["e_bad_slice"]
    assert "source_kind_mismatch" in result["receipt"]["evidence_problems"]["e_bad_role"]


def test_cyclic_dag_fails_hard() -> None:
    cyclic_ops = [
        {"temp_id": "op1", "depends_on": ["op2"], "observed_turn": 1},
        {"temp_id": "op2", "depends_on": ["op1"], "observed_turn": 2},
    ]
    with pytest.raises(AdmissionError) as exc_info:
        topological_order(cyclic_ops)
    assert exc_info.value.code == "operation_cycle"


def test_batch_conflict_raises_state_conflict_error(tmp_path: Path) -> None:
    task = _base_task_input()
    proposal = _all_seven_ops_proposal(task)
    db_path = tmp_path / "conflict.sqlite3"
    admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge=_empty_knowledge(),
        db_path=db_path,
        batch_id="batch-dup",
    )
    modified = deepcopy(proposal)
    modified["operations"][-1]["reason"] = "不同的原因"
    with pytest.raises(StateConflictError):
        admit_proposal(
            task_input=task,
            proposal=modified,
            knowledge=_empty_knowledge(),
            db_path=db_path,
            batch_id="batch-dup",
        )


def test_slot_redline_blocks_unfounded_zero_in_admission(tmp_path: Path) -> None:
    task = _base_task_input()
    turns = {t["turn_id"]: t for t in task["turns"]}
    ev3 = _make_evidence("e3", turns["T3"])
    proposal = {
        "schema_version": "extraction_proposal.1",
        "status": "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": deepcopy(task["case"]),
        "extraction_status": "complete",
        "completion_reason": None,
        "subjects": [
            {
                "temp_id": "s1",
                "subject_type": "civilian",
                "label": "群众",
                "parent_ref": None,
                "evidence_refs": ["e3"],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            }
        ],
        "evidence": [ev3],
        "candidates": [
            _make_candidate(
                "c_zero", "s1", "civilian_injured_count", turns["T3"]["text"], 0, ["e3"], 3
            ),
        ],
        "operations": [
            {
                "temp_id": "op_zero",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_zero",
                "evidence_refs": ["e3"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "hallucinated zero",
                "observed_turn": 3,
            }
        ],
        "issues": [],
    }
    res = admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge=_empty_knowledge(),
        db_path=tmp_path / "redline.sqlite3",
        batch_id="batch-redline",
    )
    assert res["view"]["current_facts"] == []
    assert any(
        "slot_redline:unfounded_zero_count" in p["reasons"]
        for p in res["view"]["pending_candidates"]
    )


def test_initial_relation_aliases_enforce_slot_redlines(tmp_path: Path) -> None:
    task = _base_task_input()
    turns = {t["turn_id"]: t for t in task["turns"]}
    ev2 = _make_evidence("e2", turns["T2"])  # smoke only, no zero casualties/trapped stated
    proposal = {
        "schema_version": "extraction_proposal.1",
        "status": "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": deepcopy(task["case"]),
        "extraction_status": "complete",
        "completion_reason": None,
        "subjects": [
            {
                "temp_id": "s_evt",
                "subject_type": "event",
                "label": "事件",
                "parent_ref": None,
                "evidence_refs": ["e2"],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            },
            {
                "temp_id": "s_person",
                "subject_type": "trapped_person",
                "label": "人员",
                "parent_ref": "s_evt",
                "evidence_refs": ["e2"],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            },
        ],
        "evidence": [ev2],
        "candidates": [
            _make_candidate(
                "c_init_trap_zero",
                "s_person",
                "initial.trapped_count",
                turns["T2"]["text"],
                0,
                ["e2"],
                2,
            ),
            _make_candidate(
                "c_init_inj_zero",
                "s_person",
                "initial.injured_count",
                turns["T2"]["text"],
                0,
                ["e2"],
                2,
            ),
            _make_candidate(
                "c_init_smoke_fire",
                "s_evt",
                "initial.incident",
                turns["T2"]["text"],
                "已确认火灾",
                ["e2"],
                2,
            ),
        ],
        "operations": [
            {
                "temp_id": "op_1",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_init_trap_zero",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "bogus zero trapped",
                "observed_turn": 2,
            },
            {
                "temp_id": "op_2",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_init_inj_zero",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "bogus zero injured",
                "observed_turn": 2,
            },
            {
                "temp_id": "op_3",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_init_smoke_fire",
                "evidence_refs": ["e2"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "smoke promoted to confirmed fire",
                "observed_turn": 2,
            },
        ],
        "issues": [],
    }
    res = admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge=_empty_knowledge(),
        db_path=tmp_path / "initial_redline.sqlite3",
        batch_id="batch-init-redline",
    )
    assert res["view"]["current_facts"] == []
    reasons_by_key = {
        p["candidate"]["temp_id"]: p["reasons"] for p in res["view"]["pending_candidates"]
    }
    assert "slot_redline:unfounded_zero_count" in reasons_by_key["c_init_trap_zero"]
    assert "slot_redline:unfounded_zero_count" in reasons_by_key["c_init_inj_zero"]
    assert "slot_redline:inferred_confirmed_fire_from_smoke" in reasons_by_key["c_init_smoke_fire"]


def test_unverified_bad_slice_evidence_never_leaks_into_view_or_timeline(tmp_path: Path) -> None:
    task = _base_task_input()
    turns = {t["turn_id"]: t for t in task["turns"]}
    good_ev = _make_evidence("e_good", turns["T2"])
    forged_ev = _make_evidence("e_forged", turns["T2"])
    forged_ev["quote"] = "伪造引文：现场爆炸死亡10人"

    proposal = {
        "schema_version": "extraction_proposal.1",
        "status": "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": deepcopy(task["case"]),
        "extraction_status": "complete",
        "completion_reason": None,
        "subjects": [
            {
                "temp_id": "s1",
                "subject_type": "incident_building",
                "label": "青松小区3栋",
                "parent_ref": None,
                "evidence_refs": ["e_good"],
                "proposal_status": "proposed",
                "review_status": "pending_admission",
            }
        ],
        "evidence": [good_ev, forged_ev],
        "candidates": [
            _make_candidate(
                "c_floor", "s1", "incident_floor", turns["T2"]["text"], 4, ["e_good"], 2
            )
        ],
        "operations": [
            {
                "temp_id": "op_good",
                "operation_type": "ADD",
                "target_refs": [],
                "new_candidate_ref": "c_floor",
                "evidence_refs": ["e_good"],
                "depends_on": [],
                "time_relation": "not_applicable",
                "reason": "valid floor",
                "observed_turn": 2,
            }
        ],
        "issues": [],
    }
    db_path = tmp_path / "forged_ev.sqlite3"
    res = admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge=_empty_knowledge(),
        db_path=db_path,
        batch_id="batch-forged",
    )
    assert all(ev["location_status"] == "located" for ev in res["view"]["evidence"])
    assert all("伪造引文" not in ev["quote"] for ev in res["view"]["evidence"])

    repo = StorageRepository(db_path)
    tl = repo.build_incident_timeline(task["case"]["incident_id"])
    quotes = [q["quote"] for q in tl["timeline"][0]["details"]["quotes"]]
    assert all("伪造引文" not in q for q in quotes)
