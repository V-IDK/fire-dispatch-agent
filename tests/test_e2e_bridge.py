"""End-to-end cross-pipeline integration test bridging upstream intake -> downstream command Q&A."""

from __future__ import annotations

import json
from pathlib import Path

from fire_dispatch_agent.command import CommandAgent
from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.intake import run_intake_pipeline
from fire_dispatch_agent.storage import seed_sandbox

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "data" / "fixtures"


def test_end_to_end_upstream_to_downstream_incident_id_bridge(tmp_path: Path) -> None:
    db_path = tmp_path / "unified.sqlite3"
    seed_sandbox(db_path)
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    # 1. Upstream: 119 call -> speaker roles -> RAG -> proposal -> admission -> T001 report
    task_input = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    intake_res = run_intake_pipeline(task_input, close=True, settings=settings, db_path=db_path)
    incident_id = intake_res["incident_id"]
    assert incident_id == "INC_SYN_2026_0001"
    assert intake_res["report"] is not None

    # 2. Downstream: CommandAgent queries the exact same incident_id
    agent = CommandAgent(settings=settings, db_path=db_path)

    # Query A: Upstream verified facts, verbatim quotes, pending checks + field updates + group chat
    resp_a = agent.ask(
        "被困人数核实了吗？报警人原话怎么说？",
        incident_id=incident_id,
    )
    assert resp_a.upstream_context is not None
    assert resp_a.upstream_context["has_upstream_view"] is True
    assert resp_a.upstream_context["has_initial_report"] is True
    assert "好像有2个人被困在楼道里" in resp_a.answer
    assert "重点待核" in resp_a.answer
    assert "待核实" in resp_a.answer
    # Auto-fused group messages include live search progress and exclude withdrawn message
    assert resp_a.group_messages is not None
    assert "502室找到2名被浓烟阻隔的老人" in resp_a.answer
    assert "已撤回误报" not in resp_a.answer

    # Query B: Surrounding 500m hydrants & nearby fire stations
    resp_b = agent.ask(
        "周边500米有哪些消火栓和消防站？",
        incident_id=incident_id,
    )
    assert "MH-DC-0101" in resp_b.answer
    assert "东城特勤消防救援站" in resp_b.answer
    assert len(resp_b.result_sets) >= 2

    # Query C: Critical 3-year fire trend with structured bar & line charts
    resp_c = agent.ask("近三年火灾高发区域和高发时段分布")
    assert resp_c.scenario_id == "fire-trend-analysis"
    assert len(resp_c.charts) == 2
    assert {c["type"] for c in resp_c.charts} == {"bar", "line"}
    assert "高新区" in resp_c.answer

    # Query D: Station readiness (understaffed stations < 75%)
    resp_d = agent.ask("哪些消防站人员在位不足？")
    assert resp_d.scenario_id == "command-operations-qa"
    assert "南山消防救援站" in resp_d.answer
    assert "西城消防救援站" in resp_d.answer
    assert len(resp_d.charts) == 1

    # Query E: Knowledge base DOC_QA (SOP / hazmat)
    resp_e = agent.ask("危险化学品泄漏事故处置规范有哪些要求？")
    assert "依据：" in resp_e.answer
    assert "侦检" in resp_e.answer
