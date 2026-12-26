"""Tests for unified multi-source timeline fusion, multi-call aggregation & incident projection."""

from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from fire_dispatch_agent.admission.contracts import canonical_hash
from fire_dispatch_agent.api.app import create_app
from fire_dispatch_agent.command import (
    CommandAgent,
    CommandSessionState,
    CommandToolset,
    ScenarioRegistry,
    should_prefetch_situation_context,
)
from fire_dispatch_agent.config import Settings, detect_project_root
from fire_dispatch_agent.intake import run_intake_pipeline
from fire_dispatch_agent.knowledge import LocalHybridRetriever
from fire_dispatch_agent.llm import LLMResponse, ToolCallRequest
from fire_dispatch_agent.storage import (
    UPSTREAM_INCIDENT_STATUS,
    StorageRepository,
    normalize_timestamp,
    seed_sandbox,
)

FIXTURES_DIR = detect_project_root() / "data" / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _rehash_task(task: dict[str, Any]) -> dict[str, Any]:
    copied = deepcopy(task)
    copied["case"]["content_hash"] = canonical_hash(copied["turns"])
    return copied


def test_normalize_timestamp_unifies_utc_local_and_epoch_ms() -> None:
    utc_iso, utc_ms = normalize_timestamp("2026-12-20T06:15:00Z")
    local_iso, local_ms = normalize_timestamp("2026-12-20 14:15:00")
    assert utc_iso == "2026-12-20T06:15:00Z"
    assert local_iso == "2026-12-20T06:15:00Z"
    assert utc_ms == local_ms

    epoch_iso, epoch_ms = normalize_timestamp(utc_ms)
    assert epoch_iso == utc_iso
    assert epoch_ms == utc_ms

    assert normalize_timestamp(None) == (None, None)
    assert normalize_timestamp(True) == (None, None)
    assert normalize_timestamp("not-a-date") == (None, None)


def test_multi_call_unclosed_view_and_unified_timeline_ordering(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "timeline.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    # Call 1 (closed T001 report) on INC_SYN_2026_0001
    call1 = _load_fixture("call_fire_residential.json")
    run_intake_pipeline(call1, close=True, settings=settings, db_path=db_path, run_id="r_call1")

    # Call 2 (follow-up caller on the SAME incident_id, STILL OPEN close=False!)
    call2 = _load_fixture("call_multisegment_part1.json")
    call2["case"]["incident_id"] = "INC_SYN_2026_0001"
    call2["case"]["call_id"] = "CALL_SYN_2026_0001_FOLLOWUP"
    call2["case"]["cutoff_id"] = "seg1"
    call2 = _rehash_task(call2)
    r2 = run_intake_pipeline(
        call2, close=False, settings=settings, db_path=db_path, run_id="r_call2"
    )
    assert r2["report"] is None

    # Set deterministic timestamps across all 3 sources to test exact UTC chronological ordering:
    # 1) CALL_1 (06:05Z) -> 2) FU_001 (14:15+08 = 06:15Z) ->
    # 3) GMSG_002 (06:20Z) -> 4) CALL_2 follow-up (06:25Z, newest overall!)
    _, gmsg_ts_ms = normalize_timestamp("2026-12-20T06:20:00Z")
    assert gmsg_ts_ms is not None
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE incident_views SET updated_at = ? WHERE call_id = ?",
            ("2026-12-20T06:05:00Z", "CALL_SYN_2026_0001"),
        )
        conn.execute(
            "UPDATE incident_views SET updated_at = ? WHERE call_id = ?",
            ("2026-12-20T06:25:00Z", "CALL_SYN_2026_0001_FOLLOWUP"),
        )
        conn.execute(
            "UPDATE group_messages SET send_time_ms = ? WHERE message_id = ?",
            (gmsg_ts_ms - 60_000, "GMSG_001"),
        )
        conn.execute(
            "UPDATE group_messages SET send_time_ms = ? WHERE message_id = ?",
            (gmsg_ts_ms, "GMSG_002"),
        )
        conn.execute(
            "UPDATE group_messages SET send_time_ms = ? WHERE message_id = ?",
            (gmsg_ts_ms + 30_000, "GMSG_003"),
        )
        conn.commit()
    finally:
        conn.close()

    repo = StorageRepository(db_path)
    tl = repo.build_incident_timeline("INC_SYN_2026_0001")
    assert tl["source_counts"] == {
        "caller_intake": 2,
        "field_update": 1,
        "group_message": 3,
        "initial_reports": 1,
    }
    assert tl["has_on_site_feedback"] is True

    event_ids = [e["event_id"] for e in tl["timeline"]]
    assert event_ids == [
        "call:CALL_SYN_2026_0001",
        "field:FU_001",
        "group:GMSG_001",
        "group:GMSG_002",
        "group:GMSG_003",
        "call:CALL_SYN_2026_0001_FOLLOWUP",
    ]
    # Withdrawn group message MUST remain excluded
    assert "group:GMSG_004_WITHDRAWN" not in event_ids

    # Verification levels and authority ranks are explicit per source
    by_id = {e["event_id"]: e for e in tl["timeline"]}
    assert by_id["call:CALL_SYN_2026_0001"]["verification_level"] == "caller_unverified"
    assert by_id["call:CALL_SYN_2026_0001"]["details"]["closed"] is True
    assert by_id["call:CALL_SYN_2026_0001_FOLLOWUP"]["details"]["closed"] is False
    assert by_id["field:FU_001"]["verification_level"] == "field_confirmed"
    assert by_id["field:FU_001"]["details"]["trapped_count"] is None  # null != 0 preserved
    assert "核实被困：待核实" in by_id["field:FU_001"]["summary"]
    assert by_id["group:GMSG_002"]["verification_level"] == "group_live"

    # Follow-up call is chronologically newest overall while keeping caller_unverified label
    assert tl["latest_overall"]["event_id"] == "call:CALL_SYN_2026_0001_FOLLOWUP"
    assert tl["latest_overall"]["verification_level"] == "caller_unverified"
    assert tl["latest_by_source"]["field_update"]["event_id"] == "field:FU_001"
    assert tl["latest_by_source"]["group_message"]["event_id"] == "group:GMSG_003"

    # Multi-call aggregation in CommandToolset preserves BOTH calls (no [0] truncation!)
    root = detect_project_root()
    session = CommandSessionState(session_id="s_multi", incident_id="INC_SYN_2026_0001")
    toolset = CommandToolset(
        db_path=db_path,
        scenario_registry=ScenarioRegistry(root / "configs" / "scenarios"),
        retriever=LocalHybridRetriever(root / "data" / "knowledge"),
        session=session,
    )
    uc = toolset.get_upstream_incident_context("INC_SYN_2026_0001")
    assert uc["call_count"] == 2
    assert uc["call_ids"] == ["CALL_SYN_2026_0001", "CALL_SYN_2026_0001_FOLLOWUP"]
    assert uc["unclosed_call_ids"] == ["CALL_SYN_2026_0001_FOLLOWUP"]
    quote_calls = {q["call_id"] for q in uc["verbatim_quotes"]}
    assert quote_calls == {"CALL_SYN_2026_0001", "CALL_SYN_2026_0001_FOLLOWUP"}


def test_execute_sql_auto_fuses_upstream_and_timeline_symmetrically(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "sym_fuse.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    call1 = _load_fixture("call_fire_residential.json")
    run_intake_pipeline(call1, close=True, settings=settings, db_path=db_path)

    root = detect_project_root()
    session = CommandSessionState(session_id="s_sym", incident_id="INC_SYN_2026_0001")
    toolset = CommandToolset(
        db_path=db_path,
        scenario_registry=ScenarioRegistry(root / "configs" / "scenarios"),
        retriever=LocalHybridRetriever(root / "data" / "knowledge"),
        session=session,
    )
    res = toolset.execute_sql(
        sql="SELECT update_id, notes FROM field_updates WHERE incident_id = @incident_id",
        incident_id="INC_SYN_2026_0001",
        result_name="现场反馈",
    )
    assert res["success"] is True
    assert "group_messages" in res
    assert "upstream_context" in res
    assert "situation_timeline" in res
    assert res["upstream_context"]["call_count"] == 1
    assert res["situation_timeline"]["source_counts"]["caller_intake"] == 1
    assert res["situation_timeline"]["source_counts"]["field_update"] == 1
    assert res["situation_timeline"]["source_counts"]["group_message"] == 3


def test_offline_latest_feedback_query_fuses_all_three_sources(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "offline_fb.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    run_intake_pipeline(
        _load_fixture("call_fire_residential.json"),
        close=True,
        settings=settings,
        db_path=db_path,
    )

    agent = CommandAgent(settings=settings, db_path=db_path)
    resp = agent.ask("现场最新反馈是什么？", incident_id="INC_SYN_2026_0001")

    assert should_prefetch_situation_context("现场最新反馈是什么？") is True
    assert resp.situation_timeline is not None
    assert resp.upstream_context is not None
    assert resp.group_messages is not None
    assert "【警情概况】" in resp.answer
    assert "【上游接警通话（共1通，群众目击/未核实）】" in resp.answer
    assert "【现场正式反馈" in resp.answer
    assert "待核实" in resp.answer
    assert "【群消息最新动态" in resp.answer
    assert "502室找到2名被浓烟阻隔的老人" in resp.answer
    assert "【时间线最新动态】" in resp.answer
    assert "已撤回误报" not in resp.answer


def test_new_upstream_incident_projects_to_incidents_and_preserves_seeded_rows(
    tmp_path: Path,
) -> None:
    db_path = seed_sandbox(tmp_path / "projection.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    repo = StorageRepository(db_path)

    # 1. Existing dispatched sandbox incident MUST NOT be clobbered by upstream intake
    before = repo.get_incident_record("INC_SYN_2026_0001")
    assert before is not None
    run_intake_pipeline(
        _load_fixture("call_fire_residential.json"),
        close=True,
        settings=settings,
        db_path=db_path,
    )
    after = repo.get_incident_record("INC_SYN_2026_0001")
    assert after == before

    # 2. Brand-new incident (NOT in seed_sandbox.sql) with close=False ongoing call
    part1 = _load_fixture("call_multisegment_part1.json")
    part2 = _load_fixture("call_multisegment_part2.json")
    new_id = "INC_NEW_2026_9001"
    new_call = "CALL_NEW_2026_9001"
    for seg in (part1, part2):
        seg["case"]["incident_id"] = new_id
        seg["case"]["call_id"] = new_call
    part1 = _rehash_task(part1)
    part2 = _rehash_task(part2)

    assert repo.get_incident_record(new_id) is None
    r1 = run_intake_pipeline(
        part1, close=False, settings=settings, db_path=db_path, run_id="new_r1"
    )
    assert r1["report"] is None

    # Immediately projected into `incidents` as an upstream skeleton
    projected = repo.get_incident_record(new_id)
    assert projected is not None
    assert projected["status"] == UPSTREAM_INCIDENT_STATUS
    assert projected["district"] == "待核"  # never regex-guessed before verified report routing
    assert projected["commander"] is None
    assert projected["lat"] is None
    assert "智汇科技园" in projected["address"]

    # Downstream Q&A works immediately even with 0 field_updates and 0 group_messages!
    agent = CommandAgent(settings=settings, db_path=db_path)
    resp_pre_arrival = agent.ask("现场最新反馈是什么？", incident_id=new_id)
    assert resp_pre_arrival.situation_timeline is not None
    assert resp_pre_arrival.situation_timeline["has_on_site_feedback"] is False
    assert resp_pre_arrival.situation_timeline["latest_overall"]["source_type"] == "caller_intake"
    assert "【警情概况】" in resp_pre_arrival.answer
    assert UPSTREAM_INCIDENT_STATUS in resp_pre_arrival.answer
    assert "通话未封板" in resp_pre_arrival.answer
    assert "暂无消防员到场正式反馈" in resp_pre_arrival.answer

    # 3. Closing part 2 enriches the upstream skeleton with verified district & category
    r2 = run_intake_pipeline(part2, close=True, settings=settings, db_path=db_path, run_id="new_r2")
    assert r2["report"] is not None
    enriched = repo.get_incident_record(new_id)
    assert enriched is not None
    assert enriched["status"] == UPSTREAM_INCIDENT_STATUS
    assert enriched["district"] == "高新区"
    assert enriched["category_code"] == "10000"
    assert enriched["category_name"] == "疑似火情"  # smoke != confirmed fire red line preserved!

    # 4. FastAPI dossier endpoint exposes sandbox_incident, all upstream views & situation_timeline
    app = create_app(settings=settings, db_path=db_path, auto_seed=False)
    client = TestClient(app)
    dossier = client.get(f"/api/incidents/{new_id}")
    assert dossier.status_code == 200
    body = dossier.json()
    assert body["sandbox_incident"]["district"] == "高新区"
    assert body["upstream_views_count"] == 1
    assert len(body["upstream_views"]) == 1
    assert body["situation_timeline"]["source_counts"]["caller_intake"] == 1
    assert body["situation_timeline"]["has_on_site_feedback"] is False


class _CapturingLiveLLM:
    """Fake live LLM asserting prefetched multi-source timeline & tool dispatch."""

    def __init__(self) -> None:
        self.seen_messages: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.seen_messages.append(deepcopy(messages))
        if len(self.seen_messages) == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="tc_tl_1",
                        name="get_incident_situation_timeline",
                        arguments={"incident_id": "INC_SYN_2026_0001"},
                    )
                ],
            )
        return LLMResponse(
            content="已结合上游来电目击、现场正式反馈与群聊动态完成研判。",
        )

    def complete_json(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return {}

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None


def test_live_agent_prefetches_situation_timeline_and_dispatches_timeline_tool(
    tmp_path: Path,
) -> None:
    db_path = seed_sandbox(tmp_path / "live_tl.sqlite3")
    offline_cfg = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    run_intake_pipeline(
        _load_fixture("call_fire_residential.json"),
        close=True,
        settings=offline_cfg,
        db_path=db_path,
    )

    live_cfg = Settings(_env_file=None, mode="live", sandbox_db=db_path)
    fake_llm = _CapturingLiveLLM()
    agent = CommandAgent(settings=live_cfg, db_path=db_path, llm_client=fake_llm)
    resp = agent.ask("现场最新反馈是什么？", incident_id="INC_SYN_2026_0001")

    assert len(fake_llm.seen_messages) == 2
    first_turn = fake_llm.seen_messages[0]
    system_prompt = first_turn[0]["content"]
    user_prompt = first_turn[-1]["content"]
    assert "get_incident_situation_timeline" in system_prompt
    assert "caller_unverified" in system_prompt
    assert "situation_timeline" in user_prompt
    assert "upstream_context" in user_prompt
    assert resp.situation_timeline is not None
    assert resp.situation_timeline["source_counts"]["caller_intake"] == 1
    assert resp.situation_timeline["source_counts"]["field_update"] == 1
    assert resp.situation_timeline["source_counts"]["group_message"] == 3


def test_seeded_sandbox_timeline_orders_group_progress_after_field_update(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "seed_order.sqlite3")
    repo = StorageRepository(db_path)
    tl = repo.build_incident_timeline("INC_SYN_2026_0001")
    event_ids = [ev["event_id"] for ev in tl["timeline"]]
    # GMSG_001 (14:13) -> FU_001 (14:15) -> GMSG_002 (14:17) -> GMSG_003 (14:18)
    assert event_ids == [
        "group:GMSG_001",
        "field:FU_001",
        "group:GMSG_002",
        "group:GMSG_003",
    ]
    assert tl["latest_overall"]["event_id"] == "group:GMSG_003"


def test_brand_new_incident_without_coords_handles_nearby_query_cleanly(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "no_coords.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    fixture = _load_fixture("call_fire_residential.json")
    fixture["case"]["incident_id"] = "INC_NEW_NO_COORDS"
    fixture["case"]["call_id"] = "CALL_NEW_NO_COORDS"
    fixture = _rehash_task(fixture)
    run_intake_pipeline(fixture, close=True, settings=settings, db_path=db_path)

    agent = CommandAgent(settings=settings, db_path=db_path)
    resp = agent.ask(
        "这起警情周边500米有哪些消火栓和最近的消防站？",
        incident_id="INC_NEW_NO_COORDS",
    )
    assert "经纬度坐标" in resp.answer
    assert all(rs["record_count"] == 0 for rs in resp.result_sets)


def test_reused_closed_returns_matching_call_in_multi_call_incident(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "reused_multi.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    call_a = _load_fixture("call_fire_residential.json")
    call_a["case"]["incident_id"] = "INC_MULTI_REUSE"
    call_a["case"]["call_id"] = "CALL_A"
    call_a = _rehash_task(call_a)

    call_b = _load_fixture("call_social_waterlogging.json")
    call_b["case"]["incident_id"] = "INC_MULTI_REUSE"
    call_b["case"]["call_id"] = "CALL_B"
    call_b = _rehash_task(call_b)

    run_intake_pipeline(call_a, close=True, settings=settings, db_path=db_path)
    run_intake_pipeline(call_b, close=True, settings=settings, db_path=db_path)
    reused_a = run_intake_pipeline(call_a, close=True, settings=settings, db_path=db_path)

    assert reused_a["reused_closed"] is True
    assert reused_a["call_id"] == "CALL_A"
    assert reused_a["view"]["case_ref"]["call_id"] == "CALL_A"
    assert reused_a["report"]["call_id"] == "CALL_A"
