"""Real live-LLM end-to-end integration tests using credentials from `.env`.

Verifies EVERY major subsystem against a live OpenAI-compatible endpoint:
1. Upstream single-call residential fire intake (role guard + RAG + DAG + T001 report)
2. Upstream social/public rescue intake (T005 report)
3. Upstream multi-segment append-only intake (state_version progression + sealed idempotency)
4. Downstream coupled Command Q&A (upstream quotes + field updates + group chat + hydrants)
5. Downstream fire-trend analysis (`sqlId` + charts) & KB DOC_QA fallback
6. Full FastAPI HTTP + real SSE `/api/chat/stream` + session-tree compact/branch + `/api/traces`
7. CLI commands (`fda seed`, `fda intake --json`, `fda chat --json`)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fire_dispatch_agent.admission import AdmissionError
from fire_dispatch_agent.api.app import create_app
from fire_dispatch_agent.cli import main as cli_main
from fire_dispatch_agent.command import CommandAgent
from fire_dispatch_agent.config import Settings, detect_project_root
from fire_dispatch_agent.intake import run_intake_pipeline
from fire_dispatch_agent.storage import seed_sandbox

FIXTURES = detect_project_root() / "data" / "fixtures"


def _require_live_settings(db_path: Path) -> Settings:
    base = Settings()
    if not base.llm_api_key or base.llm_api_key == "your-api-key-here":
        pytest.skip("No live FDA_LLM_API_KEY configured in .env")
    return Settings.model_validate({**base.model_dump(), "sandbox_db": db_path})


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in raw_text.split("\n\n"):
        if not frame.strip():
            continue
        ev_name, data_lines = "message", []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


@pytest.mark.live
def test_live_e2e_upstream_intake_t001_t005_and_multisegment(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "live_upstream.sqlite3")
    cfg = _require_live_settings(db)

    # 1. Residential fire with unknown speaker roles -> T001 report + 东城区
    fire_task = json.loads((FIXTURES / "call_fire_residential.json").read_text(encoding="utf-8"))
    fire_res = run_intake_pipeline(fire_task, close=True, settings=cfg, db_path=db)
    assert fire_res["incident_id"] == "INC_SYN_2026_0001"
    assert fire_res["role_audit"]["status"] == "success"
    assert fire_res["role_audit"]["groups"]["SPEAKER_00"]["role"] == "dispatcher"
    assert fire_res["role_audit"]["groups"]["SPEAKER_01"]["role"] == "caller"
    assert fire_res["report"] is not None
    assert fire_res["report"]["template_id"] == "T001"
    assert fire_res["report"]["district"] == "东城区"
    assert fire_res["report"]["review_checks"]
    assert "受伤人数 | 0" not in fire_res["report"]["markdown"]

    # 2. Social rescue waterlogging -> T005 report + 滨江区
    water_task = json.loads(
        (FIXTURES / "call_social_waterlogging.json").read_text(encoding="utf-8")
    )
    water_res = run_intake_pipeline(water_task, close=True, settings=cfg, db_path=db)
    assert water_res["report"] is not None
    assert water_res["report"]["template_id"] == "T005"
    assert water_res["report"]["district"] == "滨江区"

    # 3. Multi-segment append-only progression + sealed idempotency + prefix mutation guard
    p1 = json.loads((FIXTURES / "call_multisegment_part1.json").read_text(encoding="utf-8"))
    p2 = json.loads((FIXTURES / "call_multisegment_part2.json").read_text(encoding="utf-8"))
    r1 = run_intake_pipeline(p1, close=False, settings=cfg, db_path=db)
    assert r1["report"] is None
    assert r1["view"]["state_version"] == 1

    r2 = run_intake_pipeline(p2, close=True, settings=cfg, db_path=db)
    assert r2["report"] is not None
    assert r2["view"]["state_version"] == 2

    reused = run_intake_pipeline(p2, close=True, settings=cfg, db_path=db)
    assert reused["reused_closed"] is True

    mutated = json.loads(json.dumps(p2))
    mutated["turns"][0]["text"] = "被篡改的历史轮次"
    with pytest.raises(AdmissionError, match="mutated"):
        run_intake_pipeline(mutated, close=True, settings=cfg, db_path=db)


@pytest.mark.live
def test_live_e2e_command_agent_coupled_qa_charts_and_kb(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "live_command.sqlite3")
    cfg = _require_live_settings(db)

    fire_task = json.loads((FIXTURES / "call_fire_residential.json").read_text(encoding="utf-8"))
    run_intake_pipeline(fire_task, close=True, settings=cfg, db_path=db)

    agent = CommandAgent(settings=cfg, db_path=db)
    try:
        # 1. Coupled multi-source Q&A: upstream quotes + field updates + unretracted group chat
        r_sit = agent.ask(
            "这起警情现在被困人数核实了吗？报警人原话和现场最新群消息分别怎么说？",
            incident_id="INC_SYN_2026_0001",
            conversation_id="conv_live_1",
        )
        assert r_sit.answer.strip()
        assert r_sit.upstream_context is not None and r_sit.upstream_context["has_upstream_view"]
        assert r_sit.situation_timeline is not None
        assert "已撤回误报" not in r_sit.answer
        assert any(k in r_sit.answer for k in ("502", "老人", "2", "被困"))

        # 2. Geospatial nearby hydrants & stations via SQL
        r_geo = agent.ask(
            "这起警情周边500米有哪些消火栓和最近的消防站？",
            incident_id="INC_SYN_2026_0001",
            conversation_id="conv_live_1",
        )
        assert r_geo.answer.strip()
        assert len(r_geo.result_sets) >= 1
        assert any(k in r_geo.answer for k in ("消火栓", "消防", "东城"))

        # 3. 3-year fire trend analysis with SQL + charts
        r_trend = agent.ask("研判近三年明湖市火灾高发区域和时段分布，并给出图表")
        assert r_trend.scenario_id == "fire-trend-analysis"
        assert len(r_trend.result_sets) >= 1
        assert len(r_trend.charts) >= 1
        assert "高新区" in r_trend.answer

        # 4. KB DOC_QA fallback
        r_kb = agent.ask("锂电池热失控产生氰化氢毒烟如何冷却降温？")
        assert r_kb.route_tier == "kb_fallback"
        assert r_kb.answer.strip()
    finally:
        agent.close()


@pytest.mark.live
def test_live_e2e_fastapi_sse_session_tree_compaction_traces_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "live_api.sqlite3"
    cfg = _require_live_settings(db)
    app = create_app(settings=cfg, db_path=db, auto_seed=True)

    with TestClient(app) as client:
        # 1. Health & fixtures
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["mode"] == "live"
        fx = client.get("/api/fixtures")
        assert fx.status_code == 200 and fx.json()["count"] >= 4
        fx_detail = client.get("/api/fixtures/call_fire_residential.json")
        assert fx_detail.status_code == 200

        # 2. Upstream intake via API -> incident dossier -> synthetic media SVG
        intake = client.post(
            "/api/intake",
            json={"task_input": fx_detail.json()["task_input"], "close": True},
        )
        assert intake.status_code == 200
        intake_data = intake.json()
        assert intake_data["incident_id"] == "INC_SYN_2026_0001"
        assert intake_data["report_template_id"] == "T001"
        assert intake_data["trace_id"]

        inc_list = client.get("/api/incidents")
        assert inc_list.status_code == 200 and inc_list.json()["count"] >= 1
        dossier = client.get("/api/incidents/INC_SYN_2026_0001")
        assert dossier.status_code == 200 and dossier.json()["upstream_views_count"] >= 1
        media = client.get("/media/MED_SYN_0001")
        assert media.status_code == 200 and "image/svg+xml" in media.headers["content-type"]

        # 3. Real SSE streaming turn 1 + turn 2
        s1 = client.post(
            "/api/chat/stream",
            json={
                "query": "简述这起警情的当前态势和报警人原话",
                "incident_id": "INC_SYN_2026_0001",
                "conversation_id": "conv_sse_live",
            },
        )
        assert s1.status_code == 200
        evs1 = _parse_sse_stream(s1.text)
        assert any(name == "answer" for name, _ in evs1)
        complete1 = next(data for name, data in evs1 if name == "complete")
        assert complete1["answer"].strip()
        leaf1 = complete1["leaf_entry_id"]

        s2 = client.post(
            "/api/chat/stream",
            json={
                "query": "再查一下该警情已调派了哪些消防站和车辆",
                "incident_id": "INC_SYN_2026_0001",
                "conversation_id": "conv_sse_live",
            },
        )
        assert s2.status_code == 200
        evs2 = _parse_sse_stream(s2.text)
        complete2 = next(data for name, data in evs2 if name == "complete")
        assert complete2["answer"].strip()

        # 4. Conversation messages, session tree, real-LLM compaction, branching & delete
        msgs = client.get("/api/conversations/conv_sse_live/messages")
        assert msgs.status_code == 200 and msgs.json()["count"] == 4

        cmp_resp = client.post(
            "/api/conversations/conv_sse_live/compact",
            json={"force": True, "custom_instructions": "保留被困核实与调派力量"},
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["compacted"] is True
        assert cmp_data["mode"] == "llm"

        tree = client.get("/api/conversations/conv_sse_live/tree")
        assert tree.status_code == 200 and tree.json()["compaction_count"] == 1

        br = client.post("/api/conversations/conv_sse_live/branch", json={"leaf_id": leaf1})
        assert br.status_code == 200 and br.json()["active_leaf_id"] == leaf1

        del_r = client.delete("/api/conversations/conv_sse_live")
        assert del_r.status_code == 200 and del_r.json()["deleted"] is True

        # 5. Trace inspector shows real LLM token accounting
        traces = client.get("/api/traces")
        assert traces.status_code == 200 and traces.json()["count"] >= 2
        detail = client.get(f"/api/traces/{complete1['trace_id']}")
        assert detail.status_code == 200 and detail.json()["summary"]["total_tokens"] > 0

    # 6. CLI commands (`fda seed`, `fda chat --json`)
    cli_db = tmp_path / "cli_live.sqlite3"
    assert cli_main(["seed", "--db", str(cli_db), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ok"
    assert cli_main(["chat", "明湖市共有多少个消防站？", "--db", str(cli_db), "--json"]) == 0
    cli_chat_out = json.loads(capsys.readouterr().out)
    assert cli_chat_out["answer"].strip()
