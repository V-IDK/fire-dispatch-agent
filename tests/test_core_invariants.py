"""Lean deterministic unit tests for non-LLM invariants & boundary guardrails.

Covers: SQL AST safety, 23-slot anti-hallucination red lines, 7-op topological DAG,
SQLite append-only triggers, A_v2 entry contract, speaker-role cluster guard,
report numeral/district verifier, 3-tier router, session-tree compaction/branching,
multi-source timeline fusion, and span tracer redaction.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from fire_dispatch_agent.admission import (
    AdmissionError,
    ContractValidationError,
    admit_proposal,
    assert_valid,
    execute_admission,
    topological_order,
    validate_slot_redlines,
)
from fire_dispatch_agent.command import (
    CommandRouter,
    GuideQuestionMatcher,
    ScenarioRegistry,
    SkillSectionLoader,
    UnsafeSQLError,
    annotate_guide_sqls,
    bind_incident_parameters,
    build_session_context,
    compact_tool_output,
    execute_readonly_sql,
    plan_compaction,
    sanitize_message_sequence,
    validate_charts_payload,
    validate_readonly_sql,
)
from fire_dispatch_agent.config import detect_project_root
from fire_dispatch_agent.intake.proposal import compile_extract_rows, prepare_extraction_input
from fire_dispatch_agent.intake.speaker_roles import make_role_input, validate_role_evidence
from fire_dispatch_agent.knowledge import LocalHybridRetriever
from fire_dispatch_agent.observability import Tracer, sanitize_attributes, use_tracer
from fire_dispatch_agent.reporting import count_supported, validate_route
from fire_dispatch_agent.storage import StorageRepository, get_connection, seed_sandbox

ROOT = detect_project_root()
FIXTURES = ROOT / "data" / "fixtures"


# ----------------------------------------------------------------------
# 1. SQL AST Guard & Read-Only SQLite Execution
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "-- only comment",
        "DROP TABLE incidents",
        "DELETE FROM incidents WHERE incident_id='INC_SYN_2026_0001'",
        "INSERT INTO incidents VALUES ('x')",
        "UPDATE incidents SET status='done'",
        "PRAGMA table_info(incidents)",
        "ATTACH DATABASE ':memory:' AS aux",
        "SELECT 1; DROP TABLE incidents",
        "SELECT load_extension('evil.so')",
        "SELECT * FROM conversations",
        "SELECT * FROM session_entries",
        "SELECT * FROM admission_events",
        "SELECT * FROM sqlite_master",
    ],
)
def test_sql_guard_blocks_unsafe_and_private_table_queries(bad_sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(bad_sql)


def test_sql_guard_executes_valid_cte_and_enforces_max_rows(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "sql.sqlite3")
    sql = (
        "WITH top_districts AS (SELECT district, SUM(incident_count) AS cnt "
        "FROM fire_stats GROUP BY district) SELECT * FROM top_districts ORDER BY cnt DESC"
    )
    res = execute_readonly_sql(db, sql, max_rows=2)
    assert res.row_count == 2
    assert res.truncated is True
    assert res.referenced_tables == ("fire_stats",)


def test_sql_catalog_parameter_binding_rejects_injection() -> None:
    bound, params = bind_incident_parameters(
        "SELECT * FROM incidents WHERE incident_id = @incident_id", "INC_SYN_2026_0001"
    )
    assert bound == "SELECT * FROM incidents WHERE incident_id = ?"
    assert params == ("INC_SYN_2026_0001",)
    with pytest.raises(ValueError, match="Unsafe incident_id"):
        bind_incident_parameters(
            "SELECT * FROM incidents WHERE incident_id = @incident_id", "1' OR '1'='1"
        )


# ----------------------------------------------------------------------
# 2. 23-Slot Anti-Hallucination Red Lines & Report Verifiers
# ----------------------------------------------------------------------


def test_23_slot_anti_hallucination_redlines() -> None:
    # null != 0 for casualties / trapped counts
    assert "unfounded_zero_count" in validate_slot_redlines(
        "trapped_count", subject_type="trapped_person", normalized_value=0, quotes=["5楼冒浓烟"]
    )
    assert not validate_slot_redlines(
        "trapped_count",
        subject_type="trapped_person",
        normalized_value=0,
        quotes=["里面没有人被困"],
    )
    # smoke != confirmed fire
    assert "inferred_confirmed_fire_from_smoke" in validate_slot_redlines(
        "event_type", subject_type="event", normalized_value="已确认火灾", quotes=["4楼楼道冒浓烟"]
    )
    # double negation on trapped_status
    assert "double_negation_polarity" in validate_slot_redlines(
        "trapped_status",
        subject_type="trapped_person",
        normalized_value=False,
        polarity="negative",
        quotes=["没人被困"],
    )
    # civilian vs team casualty separation
    assert "civilian_team_casualty_mix" in validate_slot_redlines(
        "civilian_injured_count",
        subject_type="civilian",
        normalized_value=1,
        quotes=["一名消防员轻伤"],
    )
    # instruction != completed evacuation
    assert "instruction_treated_as_completed_evacuation" in validate_slot_redlines(
        "evacuation_status",
        subject_type="civilian",
        normalized_value="已撤离",
        speech_act="instruction",
        quotes=["请迅速撤离"],
    )
    # explicit_unknown must stay null
    assert "explicit_unknown_has_value" in validate_slot_redlines(
        "trapped_count",
        subject_type="trapped_person",
        normalized_value=0,
        epistemic="explicit_unknown",
        quotes=["不清楚有没有人被困"],
    )


def test_report_numeral_and_district_verifiers() -> None:
    assert count_supported(2, "好像有2个人被困")
    assert count_supported(2, "里面有两人被困")
    assert count_supported(12, "共十二人疏散")
    assert not count_supported(2, "好像有3个人被困")
    assert not count_supported(0, "楼道冒浓烟")

    ctx: dict[str, Any] = {
        "facts": {
            "location": {"value": "明湖市东城区梧桐路88号", "status": "reported"},
            "incident": {"value": "楼道冒浓烟", "status": "reported"},
            "alarm_time": {"value": "14点05分", "status": "reported"},
        },
        "categories": {"10000": "火灾扑救", "50000": "社会救助"},
        "templates": ["T001", "T005"],
    }
    valid = {
        "category_code": "10000",
        "template_id": "T001",
        "evidence_fields": ["incident"],
        "district": "东城区",
        "template_slots": {
            "alarm_time": "14点05分",
            "command_note": None,
            "actual_arrival_time": None,
        },
    }
    assert validate_route(valid, ctx)["district"] == "东城区"
    with pytest.raises(ValueError, match="containment"):
        validate_route({**valid, "district": "高新区"}, ctx)
    with pytest.raises(ValueError, match="T005"):
        validate_route({**valid, "template_id": "T005"}, ctx)


# ----------------------------------------------------------------------
# 3. Entry Contract, Speaker Roles, 7-Op DAG & Append-Only SQLite Triggers
# ----------------------------------------------------------------------


def test_entry_contract_and_speaker_role_cluster_guard() -> None:
    task = json.loads((FIXTURES / "call_fire_residential.json").read_text(encoding="utf-8"))
    assert_valid(task)

    bad = json.loads(json.dumps(task))
    bad["turns"][1]["turn_id"] = bad["turns"][0]["turn_id"]
    with pytest.raises(ContractValidationError):
        assert_valid(bad)

    role_in = make_role_input(task)
    # Cross-cluster citation must fail
    with pytest.raises(ValueError, match="same cluster"):
        validate_role_evidence(
            {
                "groups": [
                    {
                        "speaker_id": "SPEAKER_00",
                        "caller_turn_ids": ["T2"],
                        "dispatcher_turn_ids": [],
                    },
                    {
                        "speaker_id": "SPEAKER_01",
                        "caller_turn_ids": ["T2"],
                        "dispatcher_turn_ids": [],
                    },
                ]
            },
            role_in,
        )
    # Mixed caller + dispatcher evidence in same cluster downgrades to unknown
    dec = validate_role_evidence(
        {
            "groups": [
                {
                    "speaker_id": "SPEAKER_00",
                    "caller_turn_ids": ["T1"],
                    "dispatcher_turn_ids": ["T3"],
                },
                {"speaker_id": "SPEAKER_01", "caller_turn_ids": ["T2"], "dispatcher_turn_ids": []},
            ]
        },
        role_in,
    )
    assert dec["SPEAKER_00"]["role"] == "unknown"
    assert dec["SPEAKER_01"]["role"] == "caller"


def test_dag_cycle_detection_7op_admission_and_append_only_triggers(tmp_path: Path) -> None:
    # Cycle detection
    with pytest.raises(AdmissionError, match="cycle"):
        topological_order(
            [
                {"temp_id": "o1", "depends_on": ["o2"], "observed_turn": 1},
                {"temp_id": "o2", "depends_on": ["o1"], "observed_turn": 2},
            ]
        )

    task = json.loads((FIXTURES / "call_multisegment_part2.json").read_text(encoding="utf-8"))
    _, ctx = prepare_extraction_input(task, {"policy_rules": [], "knowledge_refs": []})
    rows = {
        "transport_version": "extract_rows.1",
        "subjects": [
            {
                "key": "s1",
                "subject_type": "incident_building",
                "label": "园区",
                "parent_key": None,
                "evidence_turn_ids": ["M2"],
            }
        ],
        "items": [
            {
                "claim": {
                    "key": "c1",
                    "subject_key": "s1",
                    "relation": "incident_floor",
                    "scope": "scene",
                    "value_proposal": {
                        "value": 3,
                        "basis": {"kind": "literal", "refs": [], "explanation": "原话"},
                    },
                    "unit": "floor",
                    "normalization_candidates": [],
                    "knowledge_rule_refs": [],
                    "polarity": "positive",
                    "epistemic": "asserted",
                    "speech_act": "statement",
                    "source_kind": "caller",
                    "source_context": None,
                    "time_text": None,
                    "context_required": False,
                    "evidence_turn_ids": ["M2"],
                },
                "operation": {
                    "operation_type": "ADD",
                    "target_claim_keys": [],
                    "evidence_turn_ids": [],
                    "time_relation": "not_applicable",
                    "reason": "初始楼层",
                },
            },
            {
                "claim": {
                    "key": "c2",
                    "subject_key": None,
                    "relation": None,
                    "scope": None,
                    "value_proposal": {
                        "value": 4,
                        "basis": {"kind": "literal", "refs": [], "explanation": "更正楼层"},
                    },
                    "unit": "floor",
                    "normalization_candidates": [],
                    "knowledge_rule_refs": [],
                    "polarity": "positive",
                    "epistemic": "asserted",
                    "speech_act": "statement",
                    "source_kind": "caller",
                    "source_context": None,
                    "time_text": None,
                    "context_required": False,
                    "evidence_turn_ids": ["M4"],
                },
                "operation": {
                    "operation_type": "CORRECT",
                    "target_claim_keys": ["c1"],
                    "evidence_turn_ids": ["M4"],
                    "time_relation": "same_scope",
                    "reason": "更正",
                },
            },
        ],
        "issues": [],
    }
    proposal, _ = compile_extract_rows(rows, ctx)
    db = tmp_path / "adm.sqlite3"
    res = admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge={"policy_rules": [], "knowledge_refs": []},
        db_path=db,
        batch_id="b1",
    )
    assert res["execution"]["status"] == "applied"
    assert [f["proposed_value"] for f in res["view"]["current_facts"]] == [4]

    # SQLite triggers must forbid UPDATE and DELETE on admission_events
    with get_connection(db) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE admission_events SET event_json = '{}'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM admission_events")

    # Integer slot rejects string value at LLM boundary
    rows["items"][0]["claim"]["value_proposal"]["value"] = "3楼"
    with pytest.raises(ValueError, match="纯整数值"):
        compile_extract_rows(rows, ctx)

    # Confirm 23-slot redline blocks unfounded 0 inside execute_admission
    rows["items"][0]["claim"]["value_proposal"]["value"] = 3
    rows["items"].append(
        {
            "claim": {
                "key": "c_zero",
                "subject_key": "s1",
                "relation": "initial.trapped_count",
                "scope": "initial",
                "value_proposal": {
                    "value": 0,
                    "basis": {"kind": "literal", "refs": [], "explanation": "编造0"},
                },
                "unit": "person",
                "normalization_candidates": [],
                "knowledge_rule_refs": [],
                "polarity": "positive",
                "epistemic": "asserted",
                "speech_act": "statement",
                "source_kind": "caller",
                "source_context": None,
                "time_text": None,
                "context_required": False,
                "evidence_turn_ids": ["M2"],
            },
            "operation": {
                "operation_type": "ADD",
                "target_claim_keys": [],
                "evidence_turn_ids": [],
                "time_relation": "not_applicable",
                "reason": "测试拦截",
            },
        }
    )
    bad_prop, _ = compile_extract_rows(rows, ctx)
    state, execution = execute_admission(
        task_input=task,
        proposal=bad_prop,
        knowledge={"policy_rules": [], "knowledge_refs": []},
        batch_id="b2",
    )
    assert any(
        "slot_redline:unfounded_zero_count" in pc["reasons"] for pc in state["pending_candidates"]
    )
    assert execution["status"] == "partial"


# ----------------------------------------------------------------------
# 4. 3-Tier Router, SKILL Slicer, Session Tree, Timeline & Tracer
# ----------------------------------------------------------------------


def test_router_skill_loader_and_charts() -> None:
    loader = SkillSectionLoader(ROOT / "configs" / "skills")
    registry = ScenarioRegistry(ROOT / "configs" / "scenarios")
    retriever = LocalHybridRetriever(ROOT / "data" / "knowledge")
    router = CommandRouter(
        scenario_registry=registry,
        guide_matcher=GuideQuestionMatcher(loader, registry),
        retriever=retriever,
    )

    r1 = router.route("研判近三年火灾高发区域和时段分布")
    assert (
        r1.tier == "yaml_scenario"
        and r1.scenario is not None
        and r1.scenario.id == "fire-trend-analysis"
    )

    r2 = router.route("危险化学品泄漏怎么警戒隔离和洗消？")
    assert r2.tier == "bigram_guide" and r2.scenario is not None

    r3 = router.route("锂电池热失控产生氰化氢毒烟如何冷却降温？")
    assert r3.tier == "kb_fallback" and r3.kb_result is not None and r3.kb_result["success"] is True

    guide = annotate_guide_sqls(loader.load("command-guide", ["周边资源"]))
    assert any(k.startswith("问4-") for k in guide.sqls)

    charts = validate_charts_payload(
        [
            {
                "type": "bar",
                "title": "测试",
                "categories": ["A", "B"],
                "series": [{"name": "值", "data": [1, 2]}],
            }
        ]
    )
    assert len(charts) == 1
    with pytest.raises(ValueError):
        validate_charts_payload(
            [
                {
                    "type": "radar",
                    "title": "bad",
                    "categories": ["A"],
                    "series": [{"name": "v", "data": [1]}],
                }
            ]
        )


def test_session_tree_compaction_timeline_and_tracer(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "hub.sqlite3")
    repo = StorageRepository(db)

    # Timeline fuses sandbox field updates & unretracted group messages (excludes withdrawn)
    tl = repo.build_incident_timeline("INC_SYN_2026_0001")
    assert tl["has_field_updates"] is True
    assert tl["has_group_messages"] is True
    assert all("已撤回误报" not in m["content"] for m in tl["group_messages"]["messages"])

    # Append-only session tree + branching + compaction projection
    e1 = repo.append_session_entry(
        conversation_id="c1", entry_type="message", role="user", content="Q1"
    )
    e2 = repo.append_session_entry(
        conversation_id="c1", entry_type="message", role="assistant", content="A1"
    )
    e3 = repo.append_session_entry(
        conversation_id="c1", entry_type="message", role="user", content="Q2"
    )
    e4 = repo.append_session_entry(
        conversation_id="c1", entry_type="message", role="assistant", content="A2"
    )
    with get_connection(db) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(
                "UPDATE session_entries SET content = 'mutated' WHERE entry_id = ?",
                (e1["entry_id"],),
            )

    branch = repo.get_session_branch("c1")
    plan = plan_compaction(branch, keep_recent_turns=1, force=True)
    assert plan is not None and plan.first_kept_entry_id == e3["entry_id"]
    cmp_e = repo.append_session_entry(
        conversation_id="c1",
        entry_type="compaction",
        parent_id=e4["entry_id"],
        content="摘要Q1-A1",
        payload={
            "first_kept_entry_id": e3["entry_id"],
            "compacted_entry_ids": [e1["entry_id"], e2["entry_id"]],
        },
    )
    proj = build_session_context(repo.get_session_branch("c1"))
    assert proj.latest_compaction_id == cmp_e["entry_id"]
    assert proj.tail_entry_ids == [e3["entry_id"], e4["entry_id"]]
    assert proj.omitted_entry_ids == [e1["entry_id"], e2["entry_id"]]

    # Rewind branch to e2
    sw = repo.switch_conversation_leaf("c1", e2["entry_id"])
    assert sw["active_path_entry_ids"] == [e1["entry_id"], e2["entry_id"]]

    # Oversized tool output compaction + orphan tool sanitization
    huge = json.dumps({"rows": [{"id": i, "text": "x" * 200} for i in range(50)]})
    pruned, meta = compact_tool_output(
        huge, max_chars=800, tool_name="execute_sql", entry_id="ENT_1"
    )
    assert meta["compacted"] is True and len(pruned) <= 800
    assert sanitize_message_sequence(
        [
            {"role": "tool", "tool_call_id": "orphan", "content": "x"},
            {"role": "user", "content": "ok"},
        ]
    ) == [{"role": "user", "content": "ok"}]

    # Tracer secret redaction & nested span tree
    redacted = sanitize_attributes(
        {"api_key": "secret", "hdr": "Bearer abcdefgh12345", "msg": "sk-1234567890abcdef"}
    )
    assert redacted["api_key"] == "[REDACTED]"
    assert "[REDACTED]" in redacted["hdr"]
    assert "[REDACTED_KEY]" in redacted["msg"]

    tracer = Tracer(enabled=True)
    with use_tracer(tracer):
        with tracer.start_span("root", attributes={"incident_id": "INC_1"}) as root:
            with tracer.start_span("child", kind="llm", attributes={"llm.total_tokens": 42}):
                pass
    tree = tracer.store.get_trace_tree(root.trace_id or "")
    assert (
        tree is not None
        and tree["summary"]["total_tokens"] == 42
        and len(tree["roots"][0]["children"]) == 1
    )
