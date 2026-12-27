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


def test_api_live_chat_stream_emits_true_token_level_sse_deltas(tmp_path: Path) -> None:
    import httpx

    from fire_dispatch_agent.llm import OpenAICompatibleClient

    turn_idx = 0

    def _to_sse(frames: list[dict[str, Any]]) -> bytes:
        body = (
            "\n".join(f"data: {json.dumps(f, ensure_ascii=False)}" for f in frames)
            + "\ndata: [DONE]\n"
        )
        return body.encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_idx
        turn_idx += 1
        if turn_idx == 1:
            frames: list[dict[str, Any]] = [
                {
                    "model": "live-stream",
                    "choices": [{"delta": {"reasoning_content": "先查高发区域"}}],
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "tc_live_1",
                                        "function": {
                                            "name": "execute_sql",
                                            "arguments": '{"sql_id":"fire-region"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
            ]
        else:
            frames = [
                {"model": "live-stream", "choices": [{"delta": {"content": "近三年"}}]},
                {"choices": [{"delta": {"content": "高新区火灾最多。"}}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 9,
                        "total_tokens": 29,
                    },
                },
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_to_sse(frames),
        )

    db_path = tmp_path / "api_live_sse.sqlite3"
    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="live-stream",
        llm_retry_base_delay=0.0,
        sandbox_db=db_path,
    )
    app = create_app(settings=settings, db_path=db_path, auto_seed=True)
    app.state.agent.llm_client = OpenAICompatibleClient(
        settings,
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    client = TestClient(app)

    sse_resp = client.post(
        "/api/chat/stream",
        json={"query": "研判近三年火灾高发区域分布", "user_id": "cmd_live"},
    )
    assert sse_resp.status_code == 200
    events = _parse_sse_stream(sse_resp.text)
    answer_chunks = [data for name, data in events if name == "answer"]
    assert [c["text"] for c in answer_chunks] == ["近三年", "高新区火灾最多。"]
    assert all(c.get("delta") is True for c in answer_chunks)
    complete_data = events[-1][1]
    assert len(complete_data["result_sets"]) == 1
    assert complete_data["result_sets"][0]["record_count"] == 6
    trace_id = complete_data["trace_id"]
    assert trace_id

    # Inspect trace tree via /api/traces endpoints
    traces_list = client.get("/api/traces").json()
    assert traces_list["count"] >= 1
    assert any(t["trace_id"] == trace_id for t in traces_list["traces"])

    trace_detail = client.get(f"/api/traces/{trace_id}")
    assert trace_detail.status_code == 200
    tree = trace_detail.json()
    assert tree["summary"]["root_name"] == "command.query"
    assert tree["summary"]["llm_call_count"] == 2
    assert tree["summary"]["tool_call_count"] == 1

    assert client.get("/api/traces/does-not-exist").status_code == 404


def test_api_isolates_traces_across_apps_and_closes_llm_client_on_lifespan(
    tmp_path: Path,
) -> None:
    db_a = tmp_path / "app_a.sqlite3"
    db_b = tmp_path / "app_b.sqlite3"
    app_a = create_app(
        settings=Settings(_env_file=None, mode="offline", sandbox_db=db_a),
        db_path=db_a,
        auto_seed=True,
    )
    app_b = create_app(
        settings=Settings(_env_file=None, mode="offline", sandbox_db=db_b),
        db_path=db_b,
        auto_seed=True,
    )

    closed_flags = {"close": False, "aclose": False}
    orig_close = app_a.state.agent.llm_client.close
    orig_aclose = app_a.state.agent.llm_client.aclose

    def _spy_close() -> None:
        closed_flags["close"] = True
        orig_close()

    async def _spy_aclose() -> None:
        closed_flags["aclose"] = True
        await orig_aclose()

    app_a.state.agent.llm_client.close = _spy_close  # type: ignore[method-assign]
    app_a.state.agent.llm_client.aclose = _spy_aclose  # type: ignore[method-assign]

    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        resp_a = client_a.post("/api/chat", json={"query": "近三年明湖市火灾警情总体趋势如何？"})
        assert resp_a.status_code == 200
        trace_a = resp_a.json()["trace_id"]
        assert client_a.get(f"/api/traces/{trace_a}").status_code == 200
        # App B's trace store must NOT be polluted by App A and App B must NOT clobber App A
        assert client_b.get(f"/api/traces/{trace_a}").status_code == 404

    assert closed_flags["close"] is True
    assert closed_flags["aclose"] is True


def test_api_incidents_list_fixtures_media_and_spa_static_hosting(tmp_path: Path) -> None:
    db_path = tmp_path / "spa_test.sqlite3"
    fake_dist = tmp_path / "web_dist"
    (fake_dist / "assets").mkdir(parents=True)
    (fake_dist / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>FDA_SPA</div></body></html>",
        encoding="utf-8",
    )
    (fake_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    app = create_app(
        settings=settings, db_path=db_path, auto_seed=True, web_dist_dir=fake_dist
    )
    client = TestClient(app)

    # 1. Extended /health reports capabilities and web_ui_built=True
    health = client.get("/health").json()
    assert health["web_ui_built"] is True
    assert health["llm_model"] == "offline-replay-v1"

    # 2. GET /api/incidents lists synthetic sandbox incidents with summary counts
    inc_res = client.get("/api/incidents")
    assert inc_res.status_code == 200
    inc_body = inc_res.json()
    assert inc_body["count"] >= 6
    inc1 = next(i for i in inc_body["incidents"] if i["incident_id"] == "INC_SYN_2026_0001")
    assert inc1["dispatched_unit_count"] == 3
    assert inc1["group_message_count"] == 3  # excludes withdrawn message

    # 3. GET /api/fixtures & GET /api/fixtures/{name} with path traversal protection
    fix_list = client.get("/api/fixtures").json()
    assert fix_list["count"] >= 4
    fix_detail = client.get("/api/fixtures/call_fire_residential.json")
    assert fix_detail.status_code == 200
    task_input = fix_detail.json()["task_input"]
    assert task_input["case"]["incident_id"] == "INC_SYN_2026_0001"
    assert client.get("/api/fixtures/..%2F..%2Fpyproject.toml").status_code in (400, 404)

    # 4. POST /api/intake returns view + adjudicated task_input for char-level highlighting
    intake = client.post("/api/intake", json={"task_input": task_input, "close": True}).json()
    assert intake["view"] is not None
    assert len(intake["view"]["evidence"]) >= 3
    assert intake["task_input"] is not None
    assert intake["task_input"]["turns"][1]["role"] == "caller"

    # 5. GET /media/{media_id} renders synthetic SVG preview & 404s unknown media
    media = client.get("/media/MED_SYN_0001")
    assert media.status_code == 200
    assert "image/svg+xml" in media.headers["content-type"]
    assert "5楼电缆井热成像测温.jpg" in media.text
    assert client.get("/media/MED_UNKNOWN_999").status_code == 404

    # 6. SPA static hosting serves index.html, assets, and preserves 404 on unknown /api/*
    assert "FDA_SPA" in client.get("/").text
    assert "FDA_SPA" in client.get("/intake").text
    assert "console.log('ok')" in client.get("/assets/app.js").text
    assert client.get("/api/does-not-exist").status_code == 404

