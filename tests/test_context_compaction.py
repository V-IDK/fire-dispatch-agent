"""Tests for Pi-inspired append-only session tree, context compaction & tool-output pruning."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fire_dispatch_agent.api.app import create_app
from fire_dispatch_agent.command import (
    CommandAgent,
    ContextCompactor,
    build_session_context,
    compact_tool_call_arguments,
    compact_tool_output,
    plan_compaction,
    sanitize_message_sequence,
)
from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.llm import LLMResponse, ToolCallRequest
from fire_dispatch_agent.storage import StorageRepository, init_database, seed_sandbox


def test_session_tree_append_only_migration_and_update_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_migration.sqlite3"
    # Simulate a legacy database whose `conversations` table predates `active_leaf_id`
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE conversations (
            conversation_id TEXT PRIMARY KEY,
            user_id TEXT,
            title TEXT NOT NULL,
            incident_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO conversations VALUES "
        "('conv_old', 'u1', '旧会话', 'INC_1', '2026-01-01', '2026-01-01')"
    )
    conn.commit()
    conn.close()

    init_database(db_path)
    repo = StorageRepository(db_path)
    conv = repo.get_conversation("conv_old")
    assert conv is not None
    assert conv["active_leaf_id"] is None

    e1 = repo.append_session_entry(
        conversation_id="conv_old",
        entry_type="message",
        role="user",
        content="第一轮问题",
        token_estimate=10,
    )
    e2 = repo.append_session_entry(
        conversation_id="conv_old",
        entry_type="message",
        role="assistant",
        content="第一轮回答",
        token_estimate=10,
    )
    assert e2["parent_id"] == e1["entry_id"]
    assert repo.get_conversation("conv_old")["active_leaf_id"] == e2["entry_id"]  # type: ignore[index]

    # Append-only trigger must forbid UPDATE on session_entries
    conn2 = sqlite3.connect(str(db_path))
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn2.execute(
                "UPDATE session_entries SET content = 'tampered' WHERE entry_id = ?",
                (e1["entry_id"],),
            )
    finally:
        conn2.close()

    # Deleting the conversation cleans up session_entries as well
    deleted = repo.delete_conversation("conv_old")
    assert deleted >= 3
    assert repo.list_session_entries("conv_old") == []


def test_pi_compaction_keeps_recent_tail_folds_earlier_and_preserves_raw(
    tmp_path: Path,
) -> None:
    db_path = init_database(tmp_path / "compaction_basic.sqlite3")
    repo = StorageRepository(db_path)
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        context_keep_recent_turns=2,
        context_keep_recent_tokens=4000,
    )
    compactor = ContextCompactor(repo=repo, settings=settings)

    conv_id = "conv_pi_1"
    repo.upsert_conversation(
        conversation_id=conv_id,
        first_prompt="警情INC_SYN_2026_0001概况",
        incident_id="INC_SYN_2026_0001",
    )

    # Turn 1 (Earlier turn with intermediate tool call -> folded into cumulative summary)
    t1_u = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="user",
        content="请汇报 INC_SYN_2026_0001 初始概况",
    )
    t1_tc = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="",
        payload={
            "tool_calls": [
                {
                    "id": "tc_t1",
                    "type": "function",
                    "function": {"name": "execute_sql", "arguments": "{}"},
                }
            ]
        },
    )
    t1_tr = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="tool",
        content=json.dumps(
            {"success": True, "sql_id": "公共块A-1", "record_count": 1}, ensure_ascii=False
        ),
        payload={"tool_call_id": "tc_t1", "tool_name": "execute_sql"},
    )
    t1_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="青松小区3栋5楼电缆井冒烟，被困人数待核实。",
    )

    # Turns 2 & 3 (Earlier turns folded into cumulative summary)
    t2_u = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="user",
        content="周边500米有哪些消火栓？",
    )
    t2_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="周边有HYD_001等3个正常消火栓。",
    )
    t3_u = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="已调派了哪些力量？"
    )
    t3_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="共调派3车18人，东城特勤站已到场。",
    )

    # Turns 4 & 5 (Recent tail retained verbatim starting at first_kept_entry_id)
    t4_u = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="现场群聊最新说了什么？"
    )
    t4_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="群聊反馈502室发现2名老人被烟阻隔。",
    )
    t5_u = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="需要增援排烟车吗？"
    )
    t5_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="建议联动排烟车并保持供水压力。",
    )

    cmp_res = compactor.compact(conv_id, trigger="manual", force=True)
    assert cmp_res["compacted"] is True
    assert "head_kept_entry_ids" not in cmp_res
    assert cmp_res["first_kept_entry_id"] == t4_u["entry_id"]
    assert cmp_res["compacted_entry_ids"] == [
        t1_u["entry_id"],
        t1_tc["entry_id"],
        t1_tr["entry_id"],
        t1_a["entry_id"],
        t2_u["entry_id"],
        t2_a["entry_id"],
        t3_u["entry_id"],
        t3_a["entry_id"],
    ]

    # ALL original entries before first_kept_entry_id MUST still exist verbatim in SQLite!
    all_raw = {e["entry_id"]: e for e in repo.list_session_entries(conv_id)}
    assert all_raw[t1_u["entry_id"]]["content"] == "请汇报 INC_SYN_2026_0001 初始概况"
    assert all_raw[t2_a["entry_id"]]["content"] == "周边有HYD_001等3个正常消火栓。"
    assert all_raw[t3_a["entry_id"]]["content"] == "共调派3车18人，东城特勤站已到场。"

    # Turn 6 appended AFTER compaction attaches to the compaction node
    t6_u = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="整理一下当前处置建议"
    )
    assert t6_u["parent_id"] == cmp_res["compaction_entry_id"]

    # Pure Pi ID-based projection: [Summary] + [Tail from first_kept_entry_id.. + post-compaction]
    proj = compactor.build_context(conv_id)
    assert proj.latest_compaction_id == cmp_res["compaction_entry_id"]
    assert proj.tail_entry_ids == [
        t4_u["entry_id"],
        t4_a["entry_id"],
        t5_u["entry_id"],
        t5_a["entry_id"],
        t6_u["entry_id"],
    ]
    assert set(cmp_res["compacted_entry_ids"]) == set(proj.omitted_entry_ids)
    # Message order: [summary, t4_u, t4_a, t5_u, t5_a, t6_u]
    assert len(proj.messages) == 6
    assert "[历史上下文压缩摘要" in proj.messages[0]["content"]
    assert cmp_res["compaction_entry_id"] in proj.messages[0]["content"]
    assert proj.messages[1]["content"] == t4_u["content"]
    assert proj.messages[-1]["content"] == t6_u["content"]


def test_iterative_compaction_chains_previous_summary_without_duplicating_old_entries(
    tmp_path: Path,
) -> None:
    db_path = init_database(tmp_path / "compaction_iterative.sqlite3")
    repo = StorageRepository(db_path)
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        context_keep_recent_turns=1,
        context_keep_recent_tokens=4000,
    )
    compactor = ContextCompactor(repo=repo, settings=settings)
    conv_id = "conv_iter"

    entries: list[dict[str, Any]] = []
    for i in range(1, 5):
        u = repo.append_session_entry(
            conversation_id=conv_id, entry_type="message", role="user", content=f"第{i}轮提问"
        )
        a = repo.append_session_entry(
            conversation_id=conv_id, entry_type="message", role="assistant", content=f"第{i}轮回答"
        )
        entries.extend([u, a])

    cmp1 = compactor.compact(conv_id, trigger="manual", force=True)
    assert cmp1["compacted"] is True
    assert cmp1["previous_compaction_id"] is None
    assert cmp1["first_kept_entry_id"] == entries[6]["entry_id"]  # Turn 4 kept verbatim
    assert cmp1["compacted_entry_ids"] == [e["entry_id"] for e in entries[:6]]

    # Add Turns 5 and 6
    for i in range(5, 7):
        u = repo.append_session_entry(
            conversation_id=conv_id, entry_type="message", role="user", content=f"第{i}轮提问"
        )
        a = repo.append_session_entry(
            conversation_id=conv_id, entry_type="message", role="assistant", content=f"第{i}轮回答"
        )
        entries.extend([u, a])

    cmp2 = compactor.compact(conv_id, trigger="manual", force=True)
    assert cmp2["compacted"] is True
    assert cmp2["previous_compaction_id"] == cmp1["compaction_entry_id"]
    # Turn 6 stays in tail; Turns 4 & 5 are newly compacted into cmp2
    assert cmp2["first_kept_entry_id"] == entries[10]["entry_id"]
    assert cmp2["compacted_entry_ids"] == [e["entry_id"] for e in entries[6:10]]
    # Turns 1..3 (already in cmp1) must NOT reappear in cmp2's compacted list or projection
    assert entries[0]["entry_id"] not in cmp2["compacted_entry_ids"]
    assert entries[2]["entry_id"] not in cmp2["compacted_entry_ids"]

    proj = compactor.build_context(conv_id)
    assert proj.latest_compaction_id == cmp2["compaction_entry_id"]
    assert proj.tail_entry_ids == [entries[10]["entry_id"], entries[11]["entry_id"]]
    assert len(proj.messages) == 3  # [CMP2_summary, T6_u, T6_a]
    assert cmp1["compaction_entry_id"] in proj.messages[0]["content"]


def test_tree_branching_and_rewind_restores_uncompacted_branch(tmp_path: Path) -> None:
    db_path = init_database(tmp_path / "branching.sqlite3")
    repo = StorageRepository(db_path)
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        context_keep_recent_turns=1,
    )
    compactor = ContextCompactor(repo=repo, settings=settings)
    conv_id = "conv_branch"

    saved: list[dict[str, Any]] = []
    for i in range(1, 5):
        saved.append(
            repo.append_session_entry(
                conversation_id=conv_id, entry_type="message", role="user", content=f"主线问题{i}"
            )
        )
        saved.append(
            repo.append_session_entry(
                conversation_id=conv_id,
                entry_type="message",
                role="assistant",
                content=f"主线回答{i}",
            )
        )

    cmp1 = compactor.compact(conv_id, trigger="manual", force=True)
    assert cmp1["compacted"] is True
    main_tail = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="主线压缩后追问"
    )

    # Rewind active leaf to Turn 2 assistant (BEFORE compaction!) and fork a new branch
    rewind_target = saved[3]["entry_id"]
    switched = repo.switch_conversation_leaf(conv_id, rewind_target)
    assert switched["active_leaf_id"] == rewind_target

    alt_u = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="分支假设追问"
    )
    alt_a = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="assistant", content="分支假设回答"
    )
    assert alt_u["parent_id"] == rewind_target

    tree = repo.get_session_tree(conv_id)
    assert tree["active_leaf_id"] == alt_a["entry_id"]
    assert set(tree["leaves"]) == {main_tail["entry_id"], alt_a["entry_id"]}

    # On the rewound branch, CMP1 is not an ancestor -> original Turn 2 is projected verbatim!
    alt_proj = compactor.build_context(conv_id)
    assert alt_proj.latest_compaction_id is None
    assert [m["content"] for m in alt_proj.messages] == [
        "主线问题1",
        "主线回答1",
        "主线问题2",
        "主线回答2",
        "分支假设追问",
        "分支假设回答",
    ]

    # Projecting the original branch explicitly still applies CMP1
    main_proj = compactor.build_context(conv_id, leaf_id=main_tail["entry_id"])
    assert main_proj.latest_compaction_id == cmp1["compaction_entry_id"]
    assert "主线问题2" not in [m["content"] for m in main_proj.messages]


def test_oversized_tool_output_and_args_pruning_preserves_raw_and_tool_pairing() -> None:
    huge_rows = [
        {"idx": i, "station": f"第{i}消防救援站", "detail": "详细战备描述" * 15} for i in range(120)
    ]
    raw_json = json.dumps(
        {
            "success": True,
            "sql_id": "问7-1",
            "result_name": "全量消防站",
            "record_count": len(huge_rows),
            "rows": huge_rows,
            "markdown_table": "| col |\n|---|\n" + ("| 很长的一行数据内容 |\n" * 400),
        },
        ensure_ascii=False,
    )
    assert len(raw_json) > 15000

    compacted, meta = compact_tool_output(
        raw_json,
        max_chars=1800,
        tool_name="execute_sql",
        entry_id="ENT_raw001",
    )
    assert meta["compacted"] is True
    assert len(compacted) <= 1800
    parsed = json.loads(compacted)
    assert parsed["success"] is True
    assert parsed["sql_id"] == "问7-1"
    assert parsed["record_count"] == 120
    assert parsed["_tool_output_compacted"] is True
    assert parsed["_source_entry_id"] == "ENT_raw001"
    assert parsed["_raw_chars"] == len(raw_json)
    if "rows" in parsed:
        assert any(isinstance(item, dict) and "_omitted_items" in item for item in parsed["rows"])

    # Plain text head+tail truncation
    raw_text = "START_MARKER " + ("中段冗长日志信息。" * 600) + " END_MARKER"
    pruned_text, text_meta = compact_tool_output(
        raw_text, max_chars=500, tool_name="raw_log", entry_id="ENT_log999"
    )
    assert text_meta["compacted"] is True
    assert len(pruned_text) <= 500
    assert "START_MARKER" in pruned_text
    assert "END_MARKER" in pruned_text
    assert "ENT_log999" in pruned_text

    # Oversized tool call arguments stay valid JSON
    huge_args = json.dumps(
        {"sql": "SELECT " + ("col_a, " * 500) + "1 FROM incidents"}, ensure_ascii=False
    )
    pruned_args = compact_tool_call_arguments(huge_args, max_chars=400)
    assert len(pruned_args) <= 400
    parsed_args = json.loads(pruned_args)
    assert parsed_args["_args_compacted"] is True

    # Sequence sanitizer strips orphan tool & incomplete assistant(tool_calls)
    broken = [
        {"role": "tool", "tool_call_id": "orphan_1", "content": "bad"},
        {"role": "user", "content": "你好"},
        {
            "role": "assistant",
            "content": "正在查",
            "tool_calls": [
                {
                    "id": "tc_missing",
                    "type": "function",
                    "function": {"name": "execute_sql", "arguments": "{}"},
                }
            ],
        },
        {"role": "user", "content": "继续"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_ok",
                    "type": "function",
                    "function": {"name": "execute_sql", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc_ok", "content": "{}"},
        {"role": "assistant", "content": "完成"},
    ]
    cleaned = sanitize_message_sequence(broken)
    assert [m["role"] for m in cleaned] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert "tool_calls" not in cleaned[1]
    assert cleaned[3]["tool_calls"][0]["id"] == "tc_ok"


class _CompactionLiveLLM:
    """Fake live-mode client verifying history continuity, tool pruning & auto-compaction."""

    def __init__(self) -> None:
        self.react_calls: list[list[dict[str, Any]]] = []
        self.compaction_calls: list[list[dict[str, Any]]] = []
        self._did_huge_tool = False

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        stage = kwargs.get("stage", "generic")
        if stage == "context_compaction":
            self.compaction_calls.append(messages)
            return LLMResponse(
                content=(
                    "### 涉及警情与目标\n- INC_SYN_2026_0001\n"
                    "### 已确认关键事实与数据\n- 东城区与高新区火灾高发；已完成全站核查。\n"
                    "### 待核实与分歧项\n- 未核实被困人数保持待核实（不补0）。"
                )
            )

        self.react_calls.append(messages)
        if not self._did_huge_tool:
            self._did_huge_tool = True
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="tc_big_1",
                        name="execute_sql",
                        arguments={
                            "sql": "SELECT * FROM fire_stats",
                            "result_name": "全量历史火灾统计",
                        },
                    )
                ],
            )
        turn_no = len(self.react_calls)
        return LLMResponse(
            content=f"已结合上下文与工具结果完成第{turn_no}次研判回答。" + ("分析详情。" * 30)
        )

    def complete_json(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return {}

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None


def test_live_agent_auto_loads_history_compacts_automatically_and_prunes_huge_tool_output(
    tmp_path: Path,
) -> None:
    db = seed_sandbox(tmp_path / "live_compact.sqlite3")
    settings = Settings(
        _env_file=None,
        mode="live",
        sandbox_db=db,
        context_compaction_enabled=True,
        context_compact_trigger_tokens=700,
        context_keep_recent_turns=1,
        context_keep_recent_tokens=200,
        tool_output_max_chars=900,
        historical_tool_output_max_chars=500,
    )
    fake_llm = _CompactionLiveLLM()
    agent = CommandAgent(settings=settings, db_path=db, llm_client=fake_llm)

    # Turn 1 triggers a huge tool output (`SELECT * FROM fire_stats`)
    r1 = agent.ask("第一轮：请统计明湖市火灾情况", conversation_id="conv_live_auto")
    assert r1.leaf_entry_id is not None

    # Step 2 of Turn 1 MUST receive a compacted tool payload <= 900 chars pointing to raw entry
    step2_msgs = fake_llm.react_calls[1]
    tool_msg = next(m for m in step2_msgs if m["role"] == "tool")
    assert len(tool_msg["content"]) <= 900
    parsed_tool = json.loads(tool_msg["content"])
    assert parsed_tool["_tool_output_compacted"] is True
    raw_entry_id = parsed_tool["_source_entry_id"]
    raw_entry = agent.repo.get_session_entry(raw_entry_id)
    assert raw_entry is not None
    assert len(raw_entry["content"]) > 900  # Full raw payload preserved in Layer 2!

    # Turns 2, 3, 4 on same conversation_id WITHOUT manually passing `history`
    r2 = agent.ask(
        "第二轮：哪些区域风险更高？" + ("补充背景。" * 25), conversation_id="conv_live_auto"
    )
    # Turn 2 MUST automatically include Turn 1 history from storage!
    turn2_user_texts = [m["content"] for m in fake_llm.react_calls[2] if m["role"] == "user"]
    assert any("第一轮：请统计明湖市火灾情况" in txt for txt in turn2_user_texts)
    assert r2.conversation_id == "conv_live_auto"

    r3 = agent.ask(
        "第三轮：调派方案怎么优化？" + ("补充背景。" * 25), conversation_id="conv_live_auto"
    )
    r4 = agent.ask("第四轮：给出最终处置建议", conversation_id="conv_live_auto")
    assert r3.answer and r4.answer

    # Auto-compaction MUST have executed via LLM `stage='context_compaction'`
    assert len(fake_llm.compaction_calls) >= 1
    tree = agent.repo.get_session_tree("conv_live_auto")
    assert tree["compaction_count"] >= 1

    # Turn 4 LLM input must contain: [System] + [Compaction Summary] + [Recent Tail] + [Turn 4]
    last_llm_msgs = fake_llm.react_calls[-1]
    combined_contents = "\n".join(str(m.get("content") or "") for m in last_llm_msgs)
    assert "[历史上下文压缩摘要" in combined_contents
    assert "第一轮：请统计明湖市火灾情况" not in [m.get("content") for m in last_llm_msgs]
    assert "第四轮：给出最终处置建议" in combined_contents


def test_mid_turn_react_overflow_and_split_turn_compaction(tmp_path: Path) -> None:
    db = init_database(tmp_path / "split_turn.sqlite3")
    repo = StorageRepository(db)
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db,
        context_compact_trigger_tokens=300,
        context_keep_recent_tokens=200,
    )
    compactor = ContextCompactor(repo=repo, settings=settings)

    # 1. Single giant turn with 3 ReAct tool steps -> split_turn cut must never hit `tool`
    conv_id = "conv_split"
    u = repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="请做全维度复盘"
    )
    for step in range(1, 4):
        tc_id = f"tc_step_{step}"
        repo.append_session_entry(
            conversation_id=conv_id,
            entry_type="message",
            role="assistant",
            content="",
            payload={
                "tool_calls": [
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": "execute_sql", "arguments": "{}"},
                    }
                ]
            },
        )
        repo.append_session_entry(
            conversation_id=conv_id,
            entry_type="message",
            role="tool",
            content=json.dumps(
                {"success": True, "sql_id": f"S{step}", "rows": [{"v": "详细数据记录" * 80}]},
                ensure_ascii=False,
            ),
            payload={"tool_call_id": tc_id, "tool_name": "execute_sql"},
        )
    repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="assistant", content="复盘结论完成。"
    )

    branch = repo.get_session_branch(conv_id)
    plan = plan_compaction(branch, keep_recent_tokens=200, force=True)
    assert plan is not None
    assert plan.is_split_turn is True
    assert u["entry_id"] in [e["entry_id"] for e in plan.compacted_entries]
    assert plan.tail_entries[0]["role"] != "tool"

    cmp_res = compactor.compact(conv_id, force=True)
    assert cmp_res["compacted"] is True
    assert cmp_res["is_split_turn"] is True
    proj = build_session_context(repo.get_session_branch(conv_id))
    # Projected messages start with summary (covering turn prefix) + safe tail
    assert proj.messages == sanitize_message_sequence(proj.messages)
    assert "[历史上下文压缩摘要" in proj.messages[0]["content"]
    assert "请做全维度复盘" in proj.messages[0]["content"]

    # 2. In-turn ReAct overflow guard keeps system + summary + latest tool group intact
    in_turn_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "系统指令"},
        {"role": "user", "content": "初始任务"},
    ]
    for step in range(1, 5):
        tid = f"live_tc_{step}"
        in_turn_msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tid,
                        "type": "function",
                        "function": {"name": "execute_sql", "arguments": "{}"},
                    }
                ],
            }
        )
        in_turn_msgs.append(
            {"role": "tool", "tool_call_id": tid, "content": f"步骤{step}结果：" + ("详情" * 180)}
        )

    guarded = compactor.compact_in_turn_messages(in_turn_msgs, max_tokens=260)
    assert guarded[0]["role"] == "system"
    assert "本轮推理前序步骤已自动压缩" in guarded[1]["content"]
    assert "初始任务" in guarded[1]["content"]
    assert guarded[-1]["role"] == "tool"
    assert guarded[-1]["tool_call_id"] == "live_tc_4"
    assert guarded == sanitize_message_sequence(guarded)


def test_api_conversation_tree_compact_and_branch_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_compact.sqlite3"
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        context_keep_recent_turns=1,
    )
    app = create_app(settings=settings, db_path=db_path, auto_seed=True)
    client = TestClient(app)

    # Run 4 turns on the same conversation
    r1 = client.post(
        "/api/chat",
        json={"query": "这起警情周边500米有哪些消火栓？", "incident_id": "INC_SYN_2026_0001"},
    )
    assert r1.status_code == 200
    conv_id = r1.json()["conversation_id"]
    turn1_leaf = r1.json()["leaf_entry_id"]
    assert turn1_leaf

    for q in (
        "这起警情出动了多少力量？",
        "目前哪些消防站人员在位率偏低？",
        "近三年明湖市火灾警情总体趋势如何？",
    ):
        resp = client.post(
            "/api/chat",
            json={"query": q, "incident_id": "INC_SYN_2026_0001", "conversation_id": conv_id},
        )
        assert resp.status_code == 200

    # Inspect tree before compaction
    tree_before = client.get(f"/api/conversations/{conv_id}/tree")
    assert tree_before.status_code == 200
    tb = tree_before.json()
    assert tb["entry_count"] == 8
    assert tb["compaction_count"] == 0
    assert tb["projected_context"]["message_count"] == 8

    # Manual compact via REST endpoint
    cmp_resp = client.post(
        f"/api/conversations/{conv_id}/compact",
        json={"custom_instructions": "重点保留水源与在位率结论", "force": True},
    )
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()
    assert cmp_body["compacted"] is True
    assert "head_kept_entry_ids" not in cmp_body
    assert len(cmp_body["compacted_entry_ids"]) == 6  # Turns 1, 2 & 3 compacted
    assert cmp_body["first_kept_entry_id"] is not None

    # Tree after compaction shows compaction node + reduced projected_context, raw entries preserved
    tree_after = client.get(f"/api/conversations/{conv_id}/tree").json()
    assert tree_after["entry_count"] == 9  # 8 raw messages + 1 compaction node
    assert tree_after["compaction_count"] == 1
    assert "head_entry_ids" not in tree_after["projected_context"]
    assert len(tree_after["projected_context"]["omitted_entry_ids"]) == 6
    assert tree_after["projected_context"]["message_count"] == 3  # Summary(1) + Tail(2)

    # Branch/rewind back to Turn 1 leaf and ask a sibling follow-up
    branch_resp = client.post(
        f"/api/conversations/{conv_id}/branch",
        json={"leaf_id": turn1_leaf},
    )
    assert branch_resp.status_code == 200
    assert branch_resp.json()["active_leaf_id"] == turn1_leaf

    fork_chat = client.post(
        "/api/chat",
        json={
            "query": "重点单位有哪些高风险对象？",
            "conversation_id": conv_id,
        },
    )
    assert fork_chat.status_code == 200
    tree_forked = client.get(f"/api/conversations/{conv_id}/tree").json()
    assert len(tree_forked["leaves"]) == 2
    assert tree_forked["projected_context"]["latest_compaction_id"] is None

    # 404 / 400 validation checks
    assert client.get("/api/conversations/missing_conv/tree").status_code == 404
    assert (
        client.post(
            f"/api/conversations/{conv_id}/branch", json={"leaf_id": "ENT_NONEXIST"}
        ).status_code
        == 400
    )


def test_clean_standalone_import_order_has_no_circular_import() -> None:
    import subprocess
    import sys

    for stmt in (
        "from fire_dispatch_agent.storage import StorageRepository",
        "from fire_dispatch_agent.command import CommandAgent, ContextCompactor",
        "from fire_dispatch_agent.admission import execute_admission",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Import failed for {stmt!r}: {proc.stderr}"


def test_compaction_p1_fixes_data_dedup_user_coalesce_tokens_branch_and_force(
    tmp_path: Path,
) -> None:
    # 1. compact_tool_output drops duplicate `data` markdown table (actual execute_sql key)
    #    and preserves `sql_id` and `chart_count` scalar keys.
    sql_payload = json.dumps(
        {
            "success": True,
            "sql_id": "问7-1",
            "result_name": "消防站统计",
            "record_count": 40,
            "data": "| 站名 | 在位 |\n|---|---|\n" + ("| 东城站 | 36 |\n" * 300),
            "rows": [{"站名": f"站{i}", "在位": 30 + i} for i in range(40)],
        },
        ensure_ascii=False,
    )
    shrunk, meta = compact_tool_output(
        sql_payload, max_chars=900, tool_name="execute_sql", entry_id="ENT_sql_1"
    )
    assert meta["compacted"] is True
    assert len(shrunk) <= 900
    parsed = json.loads(shrunk)
    assert parsed["sql_id"] == "问7-1"
    assert "data" not in parsed

    chart_payload = json.dumps(
        {
            "success": True,
            "chart_count": 2,
            "charts": [{"title": "x" * 2000}],
        },
        ensure_ascii=False,
    )
    shrunk_chart, _ = compact_tool_output(chart_payload, max_chars=400, tool_name="submit_charts")
    assert json.loads(shrunk_chart)["chart_count"] == 2

    # 2. tokens_after stored in DB matches returned tokens_after & old-branch compact never
    #    hijacks active_leaf_id; force=False respects trigger threshold.
    db_path = seed_sandbox(tmp_path / "p1_compact.sqlite3")
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        context_compact_trigger_tokens=5000,
        context_keep_recent_turns=1,
        historical_tool_output_max_chars=500,
    )
    repo = StorageRepository(db_path)
    compactor = ContextCompactor(repo=repo, settings=settings)

    conv_id = "conv_p1_verify"
    repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="Q1", token_estimate=10
    )
    t1_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="A1",
        token_estimate=10,
    )
    repo.append_session_entry(
        conversation_id=conv_id, entry_type="message", role="user", content="Q2", token_estimate=10
    )
    repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="",
        payload={
            "tool_calls": [
                {
                    "id": "tc_huge",
                    "type": "function",
                    "function": {"name": "execute_sql", "arguments": "{}"},
                }
            ]
        },
        token_estimate=20,
    )
    big_tool = json.dumps(
        {"success": True, "rows": [{"v": "很长的文本" * 300} for _ in range(10)]},
        ensure_ascii=False,
    )
    repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="tool",
        content=big_tool,
        payload={"tool_call_id": "tc_huge", "tool_name": "execute_sql"},
        token_estimate=len(big_tool) // 2,
    )
    t2_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        content="A2",
        token_estimate=10,
    )

    # Below threshold with force=False -> skipped cleanly
    skipped = compactor.compact(conv_id, trigger="manual", force=False)
    assert skipped["compacted"] is False

    # Force compact -> DB tokens_after == returned tokens_after
    cmp_res = compactor.compact(conv_id, trigger="manual", force=True)
    assert cmp_res["compacted"] is True
    tree = repo.get_session_tree(conv_id)
    assert tree["compactions"][0]["tokens_after"] == cmp_res["tokens_after"]

    # Compacting an older sibling leaf must NOT hijack active_leaf_id
    current_active = repo.get_conversation(conv_id)["active_leaf_id"]  # type: ignore[index]
    assert current_active == cmp_res["compaction_entry_id"]
    sib_u = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="user",
        parent_id=t1_a["entry_id"],
        content="分支Q2",
        advance_leaf=False,
    )
    sib_a = repo.append_session_entry(
        conversation_id=conv_id,
        entry_type="message",
        role="assistant",
        parent_id=sib_u["entry_id"],
        content="分支A2",
        advance_leaf=False,
    )
    sib_cmp = compactor.compact(conv_id, leaf_id=sib_a["entry_id"], trigger="manual", force=True)
    assert sib_cmp["compacted"] is True
    assert repo.get_conversation(conv_id)["active_leaf_id"] == current_active  # type: ignore[index]
    assert sib_cmp["active_leaf_id"] == current_active

    # 3. compact_in_turn_messages coalesces consecutive `user` messages AND tightens single-step
    #    oversized tool output.
    proj_msgs = compactor.build_context(conv_id, leaf_id=cmp_res["compaction_entry_id"]).messages
    llm_ready = compactor.compact_in_turn_messages(
        [{"role": "system", "content": "sys"}, *proj_msgs, {"role": "user", "content": "Q3"}]
    )
    roles = [m["role"] for m in llm_ready]
    assert not any(roles[i] == roles[i + 1] == "user" for i in range(len(roles) - 1))

    single_step_huge = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "查一下"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "execute_sql", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "content": "超大结果：" + ("详" * 4000)},
    ]
    tightened = compactor.compact_in_turn_messages(single_step_huge, max_tokens=500)
    assert len(tightened[-1]["content"]) < len(single_step_huge[-1]["content"])

    # 4. /api/conversations/{id}/messages reflects ONLY active branch after /branch switch
    app = create_app(settings=settings, db_path=db_path, auto_seed=False)
    client = TestClient(app)
    r1 = client.post("/api/chat", json={"query": "近三年明湖市火灾警情总体趋势如何？"})
    c_api = r1.json()["conversation_id"]
    leaf1 = r1.json()["leaf_entry_id"]
    client.post(
        "/api/chat", json={"query": "哪些消防站人员在位不足？", "conversation_id": c_api}
    )
    client.post(f"/api/conversations/{c_api}/branch", json={"leaf_id": leaf1})
    client.post(
        "/api/chat", json={"query": "各站特种车辆配备情况如何？", "conversation_id": c_api}
    )
    msgs_resp = client.get(f"/api/conversations/{c_api}/messages").json()
    user_qs = [m["content"] for m in msgs_resp["messages"] if m["role"] == "user"]
    assert user_qs == ["近三年明湖市火灾警情总体趋势如何？", "各站特种车辆配备情况如何？"]
    assert "哪些消防站人员在位不足？" not in user_qs
    assert t2_a["entry_id"] != sib_a["entry_id"]

