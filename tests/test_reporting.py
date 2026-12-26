"""Unit tests for numeric/district report verifier and T001/T005 renderer (`reporting/`)."""

from __future__ import annotations

import pytest

from fire_dispatch_agent.reporting import (
    AUTO_INITIAL_SCHEMA,
    INCIDENT_CATEGORIES,
    REPORT_TEMPLATES,
    count_supported,
    render_initial_report,
    validate_route,
)


def test_count_supported_checks_arabic_and_chinese_numerals() -> None:
    assert count_supported(2, "楼道里好像有2个人被困") is True
    assert count_supported(2, "里面有两个人出不来") is True
    assert count_supported(2, "屋里有二人受伤") is True
    assert count_supported(12, "共有十二人被困") is True
    assert count_supported(23, "现场二十三个人疏散") is True
    assert count_supported(3, "3 persons trapped") is True

    # Must NOT match unrelated digits or wrong counts
    assert count_supported(0, "三栋五楼窗口冒烟") is False
    assert count_supported(2, "20个人被困") is False
    assert count_supported(True, "1个人") is False


def test_validate_route_enforces_district_containment_and_template_rules() -> None:
    plan = {
        "facts": {
            "location": {
                "value": "来电人称「明湖市东城区梧桐路88号青松小区3栋」",
                "status": "reported",
            },
            "incident": {"value": "来电人称「楼道一直在冒浓烟」", "status": "reported"},
            "arrival": {"value": "接警员称「预计几分钟就到」", "status": "uncertain"},
        },
        "categories": INCIDENT_CATEGORIES,
        "templates": list(REPORT_TEMPLATES),
    }

    valid = {
        "category_code": "10000",
        "template_id": "T001",
        "evidence_fields": ["incident"],
        "district": "东城区",
        "template_slots": {
            "alarm_time": None,
            "command_note": None,
            "actual_arrival_time": None,
        },
    }
    assert validate_route(valid, plan) == valid

    # Out-of-address district MUST fail containment check
    bad_district = {**valid, "district": "西城区"}
    with pytest.raises(ValueError, match="containment"):
        validate_route(bad_district, plan)

    # T005 with fire category 10000 MUST fail
    bad_t005 = {**valid, "template_id": "T005"}
    with pytest.raises(ValueError, match="T005"):
        validate_route(bad_t005, plan)

    # Putting uncertain ETA into actual_arrival_time MUST fail
    bad_arrival = {
        **valid,
        "template_slots": {
            "alarm_time": None,
            "command_note": None,
            "actual_arrival_time": "预计几分钟就到",
        },
    }
    with pytest.raises(ValueError, match="actual_arrival_time"):
        validate_route(bad_arrival, plan)


def test_render_initial_report_outputs_t001_and_t005_markdown() -> None:
    base_fields = {
        "alarm_time": {"status": "not_stated", "value": None, "evidence": []},
        "location": {
            "status": "reported",
            "value": "来电人称「明湖市滨江区江湾大道120号」",
            "evidence": [],
        },
        "incident": {"status": "reported", "value": "来电人称「地下车库积水内涝」", "evidence": []},
        "trapped_count": {"status": "not_stated", "value": None, "evidence": []},
        "injured_count": {"status": "not_stated", "value": None, "evidence": []},
        "occupancy": {
            "status": "uncertain",
            "value": "来电人称「不清楚有没有人被困」",
            "evidence": [],
        },
        "dispatch_force": {
            "status": "reported",
            "value": "接警员称「已调派滨江消防救援站1车6人」",
            "evidence": [],
        },
        "contact": {"status": "not_stated", "value": None, "evidence": []},
        "arrival": {"status": "not_stated", "value": None, "evidence": []},
    }
    plan = {
        "schema_version": AUTO_INITIAL_SCHEMA,
        "call_label": "CALL_SYN_0002",
        "case_ref": {"incident_id": "INC_SYN_0002", "call_id": "CALL_SYN_0002"},
        "fields": base_fields,
        "review_checks": ["核实现场是否有人被困及具体人数（通话未明确）。"],
        "routing": {
            "category_code": "50000",
            "category_name": "社会救助",
            "template_id": "T005",
            "evidence_fields": ["incident"],
            "district": "滨江区",
            "template_slots": {
                "alarm_time": None,
                "command_note": None,
                "actual_arrival_time": None,
            },
        },
    }
    md = render_initial_report(plan)
    assert "# 滨江区社会救助警情报告底稿" in md
    assert "| 报告模板 | T005 |" in md
    assert "| 被困人数 | 未取得明确人数 |" in md
    assert "## 重点待核" in md


def test_build_automatic_initial_fields_supports_multi_evidence_context_turns() -> None:
    from fire_dispatch_agent.reporting.renderer import build_automatic_initial_fields

    case = {
        "incident_id": "INC_CTX_1",
        "call_id": "CALL_CTX_1",
        "text_version": "text_v1_ctx",
        "content_hash": "a" * 64,
        "cutoff_id": "end",
        "cutoff_turn": 2,
    }
    task_input = {
        "schema_version": "A_v2_candidate.1",
        "object_type": "task_input",
        "case": case,
        "turns": [
            {
                "turn_id": "T1",
                "turn_index": 1,
                "source_segment_index": 1,
                "role": "dispatcher",
                "text": "里面有几个人被困？",
                "start_time": 0.0,
                "end_time": 2.0,
            },
            {
                "turn_id": "T2",
                "turn_index": 2,
                "source_segment_index": 2,
                "role": "caller",
                "text": "有2个人被困在里面。",
                "start_time": 2.5,
                "end_time": 5.0,
            },
        ],
    }
    view = {
        "schema_version": "reportable_view.1",
        "case_ref": case,
        "state_version": 1,
        "current_facts": [
            {
                "fact_id": "F_1",
                "relation": "initial.trapped_count",
                "speech_act": "answer",
                "normalization_basis": {"kind": "literal", "refs": [], "explanation": "原话"},
                "evidence_refs": ["E_Q", "E_A"],  # Question turn first, answer turn second!
                "proposed_value": 2,
                "polarity": "positive",
                "epistemic": "asserted",
            }
        ],
        "unresolved_facts": [],
        "disputed_facts": [],
        "pending_candidates": [],
        "evidence": [
            {
                "evidence_id": "E_Q",
                "turn_id": "T1",
                "start": 0,
                "end": 9,
                "quote": "里面有几个人被困？",
                "source_kind": "dispatcher",
                "location_status": "located",
            },
            {
                "evidence_id": "E_A",
                "turn_id": "T2",
                "start": 0,
                "end": 10,
                "quote": "有2个人被困在里面。",
                "source_kind": "caller",
                "location_status": "located",
            },
        ],
    }
    plan = build_automatic_initial_fields(view, task_input)
    trapped = plan["fields"]["trapped_count"]
    assert trapped["status"] == "reported"
    assert trapped["value"] == 2
    assert [ev["turn_id"] for ev in trapped["evidence"]] == ["T1", "T2"]
