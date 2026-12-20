"""Integration tests for the FastAPI + SSE unified Fire Dispatch Agent API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fire_dispatch_agent.api.app import create_app
from fire_dispatch_agent.config import Settings, detect_project_root

FIXTURES_DIR = detect_project_root() / "data" / "fixtures"


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    event_name = "message"
    data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line == "":
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((event_name, payload))
                event_name = "message"
                data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())
    if data_lines:
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_api_health_intake_incident_dossier_and_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "api_test.sqlite3"
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    app = create_app(settings=settings, db_path=db_path, auto_seed=True)
    client = TestClient(app)

    # Health check
    health = client.get("/health")
    assert health.status_code == 200
    h_body = health.json()
    assert h_body["status"] == "ok"
    assert h_body["mode"] == "offline"

    # Upstream intake via HTTP
    task_input = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    intake_resp = client.post("/api/intake", json={"task_input": task_input, "close": True})
    assert intake_resp.status_code == 200
    body = intake_resp.json()
    assert body["incident_id"] == "INC_SYN_2026_0001"
    assert body["report_template_id"] == "T001"
    assert body["report_markdown"] is not None
    assert "重点待核" in body["report_markdown"]
    assert body["current_fact_count"] >= 4

    # Re-posting identical closed call reuses persisted state cleanly
    reuse_resp = client.post("/api/intake", json={"task_input": task_input, "close": True})
    assert reuse_resp.status_code == 200
    assert reuse_resp.json()["reused_closed"] is True
    assert reuse_resp.json()["report_template_id"] == "T001"

    # Invalid payload returns 422
    bad_resp = client.post("/api/intake", json={"task_input": {"case": {}}, "close": True})
    assert bad_resp.status_code == 422

    # Combined upstream + downstream incident dossier
    dossier_resp = client.get("/api/incidents/INC_SYN_2026_0001")
    assert dossier_resp.status_code == 200
    dossier = dossier_resp.json()
    assert dossier["incident_id"] == "INC_SYN_2026_0001"
    assert dossier["sandbox_incident"] is not None
    assert len(dossier["dispatched_units"]) >= 2
    assert len(dossier["field_updates"]) >= 1
    assert dossier["upstream_view"] is not None
    assert dossier["initial_report"] is not None
    assert dossier["group_messages"]["message_count"] >= 2

    # Unknown incident returns 404
    missing = client.get("/api/incidents/INC_DOES_NOT_EXIST")
    assert missing.status_code == 404


def test_api_chat_stream_sse_and_conversations_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "api_sse.sqlite3"
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    app = create_app(settings=settings, db_path=db_path, auto_seed=True)
    client = TestClient(app)

    # Seed upstream intake so incident bridge is populated
    task_input = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    assert (
        client.post("/api/intake", json={"task_input": task_input, "close": True}).status_code
        == 200
    )

    # Stream SSE for active-incident question coupling upstream + sandbox + group chat
    sse_resp = client.post(
        "/api/chat/stream",
        json={
            "query": "这起警情现在被困人数核实了吗？报警人原话怎么说的？",
            "incident_id": "INC_SYN_2026_0001",
            "user_id": "cmd_01",
        },
    )
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]

    events = _parse_sse_stream(sse_resp.text)
    event_names = [name for name, _ in events]
    assert "thinking" in event_names
    assert "answer" in event_names
    assert event_names[-1] == "complete"

    answer_text = "".join(data["text"] for name, data in events if name == "answer")
    assert "上游报警人原话" in answer_text
    assert "好像有2个人被困在楼道里" in answer_text
    assert "重点待核" in answer_text
    assert "502室找到2名被浓烟阻隔的老人" in answer_text
    assert "误报" not in answer_text  # retracted message must never appear

    complete_data = events[-1][1]
    conv_id = complete_data["conversation_id"]
    assert conv_id
    assert complete_data["incident_id"] == "INC_SYN_2026_0001"
    assert complete_data["upstream_context"]["has_upstream_view"] is True
    assert complete_data["group_messages"]["message_count"] >= 2

    # Stream SSE for 3-year trend analysis producing charts
    trend_resp = client.post(
        "/api/chat/stream",
        json={
            "query": "近三年明湖市火灾警情总体趋势如何？",
            "conversation_id": conv_id,
            "user_id": "cmd_01",
        },
    )
    assert trend_resp.status_code == 200
    trend_events = _parse_sse_stream(trend_resp.text)
    trend_complete = trend_events[-1][1]
    assert trend_complete["scenario_id"] == "fire-trend-analysis"
    assert len(trend_complete["charts"]) >= 2

    # Synchronous /api/chat works cleanly as well
    sync_resp = client.post(
        "/api/chat",
        json={"query": "目前哪些消防站人员在位率偏低？", "user_id": "cmd_02"},
    )
    assert sync_resp.status_code == 200
    sync_body = sync_resp.json()
    assert sync_body["scenario_id"] == "command-operations-qa"
    assert len(sync_body["charts"]) >= 1

    # Conversation list, messages, and delete lifecycle
    convs = client.get("/api/conversations", params={"user_id": "cmd_01"}).json()
    assert convs["count"] == 1
    assert convs["conversations"][0]["conversation_id"] == conv_id

    msgs = client.get(f"/api/conversations/{conv_id}/messages").json()
    assert msgs["count"] == 4  # 2 user turns + 2 assistant turns

    del_resp = client.delete(f"/api/conversations/{conv_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # Compat POST /api/conversations/delete
    other_conv_id = sync_body["conversation_id"]
    compat_del = client.post(
        "/api/conversations/delete",
        params={"conversation_id": other_conv_id},
    )
    assert compat_del.status_code == 200
    assert compat_del.json()["deleted"] is True
    assert client.get("/api/conversations").json()["count"] == 0
