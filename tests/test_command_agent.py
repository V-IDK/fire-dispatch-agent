"""Unit tests for `MessageTrimHook`, chart validation, tools & live ReAct loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fire_dispatch_agent.command import (
    CommandAgent,
    CommandSessionState,
    CommandToolset,
    MessageTrimHook,
    ScenarioRegistry,
    validate_charts_payload,
)
from fire_dispatch_agent.config import Settings, detect_project_root
from fire_dispatch_agent.knowledge import LocalHybridRetriever
from fire_dispatch_agent.llm import LLMResponse, ToolCallRequest
from fire_dispatch_agent.storage import seed_sandbox


def test_message_trim_hook_limits_turns_dedups_system_and_strips_orphan_tools() -> None:
    hook = MessageTrimHook(max_turns=2, enabled=True)
    messages = [
        {"role": "system", "content": "old instruction 1"},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "ans 1"},
        {"role": "system", "content": "old instruction 2"},
        {"role": "tool", "tool_call_id": "orphan_0", "content": "{}"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": "ans 2"},
        {"role": "system", "content": "latest instruction 3"},
        {"role": "user", "content": "turn 3"},
        {"role": "assistant", "content": "ans 3"},
    ]
    trimmed = hook.trim(messages)
    systems = [m for m in trimmed if m["role"] == "system"]
    users = [m for m in trimmed if m["role"] == "user"]
    assert len(systems) == 1
    assert systems[0]["content"] == "latest instruction 3"
    assert [u["content"] for u in users] == ["turn 2", "turn 3"]

    # Leading orphan tool response must be stripped
    orphan_list = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "t1", "content": "orphan"},
        {"role": "user", "content": "hello"},
    ]
    cleaned = hook.trim(orphan_list)
    assert [m["role"] for m in cleaned] == ["system", "user"]


def test_chart_payload_validation_accepts_valid_and_rejects_malformed() -> None:
    valid = validate_charts_payload(
        [
            {
                "type": "bar",
                "title": "各区火灾起数",
                "categories": ["东城区", "高新区"],
                "series": [{"name": "起数", "data": [10, "20"]}],
            },
            {
                "type": "pie",
                "title": "类型占比",
                "categories": ["火灾", "救援"],
                "series": [{"name": "占比", "data": [60, 40]}],
            },
        ]
    )
    assert len(valid) == 2
    assert valid[0]["series"][0]["data"] == [10.0, 20.0]

    # Mismatched data length rejected
    with pytest.raises(ValueError, match="No valid charts"):
        validate_charts_payload(
            [
                {
                    "type": "line",
                    "title": "坏图表",
                    "categories": ["A", "B"],
                    "series": [{"name": "值", "data": [1]}],
                }
            ]
        )

    # Pie chart with > 8 categories rejected
    with pytest.raises(ValueError, match="No valid charts"):
        validate_charts_payload(
            [
                {
                    "type": "pie",
                    "title": "类目过多",
                    "categories": [f"C{i}" for i in range(9)],
                    "series": [{"name": "值", "data": list(range(9))}],
                }
            ]
        )


def test_auto_group_chat_fusion_and_withdrawn_exclusion(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "tools.sqlite3")
    root = detect_project_root()
    session = CommandSessionState(session_id="s1", incident_id="INC_SYN_2026_0001")
    toolset = CommandToolset(
        db_path=db,
        scenario_registry=ScenarioRegistry(root / "configs" / "scenarios"),
        retriever=LocalHybridRetriever(root / "data" / "knowledge"),
        session=session,
    )

    res = toolset.execute_sql(
        sql="SELECT notes, trapped_count FROM field_updates WHERE incident_id = @incident_id",
        incident_id="INC_SYN_2026_0001",
        result_name="现场反馈",
    )
    assert res["success"] is True
    assert "group_messages" in res
    gm = res["group_messages"]
    assert gm["status"] == "OK"
    assert gm["media_count"] == 1
    # Withdrawn message MUST NOT appear
    ids = {m["message_id"] for m in gm["messages"]}
    assert "GMSG_004_WITHDRAWN" not in ids
    assert {"GMSG_001", "GMSG_002", "GMSG_003"} <= ids


class _ScriptedLiveLLM:
    """Fake live-mode OpenAI client exercising the ReAct tool-calling loop with zero network."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="",
                reasoning_content="先查近三年火灾高发区域。",
                tool_calls=[
                    ToolCallRequest(
                        id="tc_1",
                        name="execute_sql",
                        arguments={"sql_id": "fire-region", "result_name": "高发区域"},
                    )
                ],
            )
        return LLMResponse(content="高新区与东城区近三年火灾起数位居前列。")

    def complete_json(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return {}

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None


def test_live_mode_react_loop_executes_tool_calls_and_returns_grounded_answer(
    tmp_path: Path,
) -> None:
    db = seed_sandbox(tmp_path / "live_react.sqlite3")
    settings = Settings(_env_file=None, mode="live", sandbox_db=db)
    fake_llm = _ScriptedLiveLLM()
    agent = CommandAgent(settings=settings, db_path=db, llm_client=fake_llm)

    resp = agent.ask("研判近三年火灾高发区域分布")
    assert fake_llm.calls == 2
    assert "高新区" in resp.answer
    assert len(resp.result_sets) == 1
    assert resp.result_sets[0]["record_count"] == 6


def test_retrieve_knowledge_caches_per_query_not_globally(tmp_path: Path) -> None:
    db = seed_sandbox(tmp_path / "kb_cache.sqlite3")
    root = detect_project_root()
    session = CommandSessionState(session_id="s_kb")
    toolset = CommandToolset(
        db_path=db,
        scenario_registry=ScenarioRegistry(root / "configs" / "scenarios"),
        retriever=LocalHybridRetriever(root / "data" / "knowledge"),
        session=session,
    )

    r_highrise = toolset.retrieve_knowledge("高层建筑火灾处置要点")
    r_hazmat = toolset.retrieve_knowledge("危险化学品泄漏处置规范")
    r_highrise_again = toolset.retrieve_knowledge("高层建筑火灾处置要点")

    assert r_highrise is r_highrise_again
    assert r_highrise is not r_hazmat
    assert r_highrise["documents"][0]["title"] != r_hazmat["documents"][0]["title"]


@pytest.mark.asyncio
async def test_live_stream_tool_prelude_content_never_contaminates_answer_or_db(
    tmp_path: Path,
) -> None:
    from fire_dispatch_agent.llm import StreamChunk
    from fire_dispatch_agent.storage import StorageRepository

    class _PreludeStreamLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_complete(self, messages: list[dict[str, Any]], **kwargs: Any):
            self.step += 1
            if self.step == 1:
                yield StreamChunk("content", "让我先查询一下表结构。")
                yield StreamChunk(
                    "final",
                    response=LLMResponse(
                        content="让我先查询一下表结构。",
                        tool_calls=[
                            ToolCallRequest(id="tc_pre_1", name="get_table_schema", arguments={})
                        ],
                    ),
                )
            else:
                yield StreamChunk("content", "查询完成：")
                yield StreamChunk("content", "沙盒表结构已核实。")
                yield StreamChunk(
                    "final",
                    response=LLMResponse(content="查询完成：沙盒表结构已核实。"),
                )

        async def astream_complete(self, messages: list[dict[str, Any]], **kwargs: Any):
            for chunk in self.stream_complete(messages, **kwargs):
                yield chunk

        def embed(self, texts: list[str]) -> list[list[float]] | None:
            return None

    db = seed_sandbox(tmp_path / "stream_prelude.sqlite3")
    settings = Settings(_env_file=None, mode="live", sandbox_db=db)
    repo = StorageRepository(db)

    # Sync streaming check
    sync_agent = CommandAgent(settings=settings, db_path=db, llm_client=_PreludeStreamLLM())
    sync_res = sync_agent.ask("请检查表结构", conversation_id="conv_sync_pre")
    sync_answer_events = [e.data["text"] for e in sync_res.events if e.event_type == "answer"]
    sync_saved = repo.list_chat_messages("conv_sync_pre")[-1]["content"]
    assert "".join(sync_answer_events) == "查询完成：沙盒表结构已核实。"
    assert sync_res.answer == "查询完成：沙盒表结构已核实。"
    assert sync_saved == "查询完成：沙盒表结构已核实。"
    assert "让我先查询一下表结构" not in sync_res.answer
    assert "让我先查询一下表结构" in sync_res.thinking

    # Async streaming check
    async_agent = CommandAgent(settings=settings, db_path=db, llm_client=_PreludeStreamLLM())
    async_events = [
        ev
        async for ev in async_agent.astream_query(
            "请检查表结构", conversation_id="conv_async_pre"
        )
    ]
    async_answer_chunks = [e.data["text"] for e in async_events if e.event_type == "answer"]
    async_saved = repo.list_chat_messages("conv_async_pre")[-1]["content"]
    assert async_answer_chunks == ["查询完成：", "沙盒表结构已核实。"]
    assert async_saved == "查询完成：沙盒表结构已核实。"
