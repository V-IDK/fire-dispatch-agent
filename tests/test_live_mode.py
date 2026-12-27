"""Comprehensive mocked-HTTP live-mode regression tests (zero network, deterministic).

Verifies real-world OpenAI-compatible provider behaviors (OpenAI reasoning models,
DeepSeek-Reasoner thinking tool calls, Qwen/Ollama inline `<think>` blocks,
non-strict JSON Schema prompt hints, cross-origin embedding key isolation,
HTTP 200 error payloads, streaming error body buffering, malformed tool args,
FastAPI 502/504 error mapping, and concurrent SQLite writes).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from fire_dispatch_agent.api.app import create_app
from fire_dispatch_agent.command import (
    CommandAgent,
    CommandSessionState,
    CommandToolset,
    ScenarioRegistry,
)
from fire_dispatch_agent.config import Settings, detect_project_root
from fire_dispatch_agent.intake.pipeline import run_intake_pipeline
from fire_dispatch_agent.knowledge import LocalHybridRetriever
from fire_dispatch_agent.llm import (
    CallLedger,
    OfflineReplayLLMClient,
    OpenAICompatibleClient,
)
from fire_dispatch_agent.storage import StorageRepository, seed_sandbox

FIXTURES_DIR = detect_project_root() / "data" / "fixtures"


def _sse_bytes(frames: list[dict[str, Any]]) -> bytes:
    return (
        "\n".join(f"data: {json.dumps(f, ensure_ascii=False)}" for f in frames)
        + "\ndata: [DONE]\n"
    ).encode("utf-8")


def _live_settings(db_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "mode": "live",
        "llm_base_url": "https://api.openai.com/v1",
        "llm_api_key": "sk-live-test-only",
        "llm_model": "gpt-4o-mini",
        "llm_max_retries": 0,
        "llm_retry_base_delay": 0.0,
        "sandbox_db": db_path,
    }
    base.update(overrides)
    return Settings(**base)


def test_live_e2e_intake_injects_non_strict_schema_hints_and_parses_inline_think(
    tmp_path: Path,
) -> None:
    """Live intake over MockTransport: non-strict schemas get prompt hints & parse <think>."""
    replay = OfflineReplayLLMClient()
    seen_stages: list[tuple[str, bool, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf = body.get("response_format") or {}
        schema_name = (rf.get("json_schema") or {}).get("name", "")
        stage = schema_name.removesuffix("_output")
        sys_text = str(body["messages"][0]["content"])
        has_hint = "[FDA_JSON_SCHEMA_HINT]" in sys_text
        is_strict = bool((rf.get("json_schema") or {}).get("strict"))
        seen_stages.append((stage, is_strict, has_hint))

        # Produce valid stage output using deterministic replay, wrapped in <think> with braces
        user_msg = body["messages"][-1]["content"]
        fake_resp = replay.complete([{"role": "user", "content": user_msg}], stage=stage)
        content = fake_resp.content
        if stage == "extraction":
            content = (
                '<think>先检查 {"ignored_draft": 1} 再输出完整 extract_rows.1</think>\n'
                + content
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen3-live",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            },
        )

    db_path = tmp_path / "live_intake.sqlite3"
    settings = _live_settings(db_path, llm_model="qwen3-live")
    client = OpenAICompatibleClient(
        settings, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    task_input = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    res = run_intake_pipeline(task_input, close=True, settings=settings, llm_client=client)

    assert res["incident_id"] == "INC_SYN_2026_0001"
    assert res["report"] is not None
    assert res["report"]["template_id"] == "T001"
    assert res["report"]["district"] == "东城区"

    stage_map = {stage: (strict, hint) for stage, strict, hint in seen_stages}
    assert stage_map["speaker_roles"] == (True, False)
    assert stage_map["knowledge_plan"] == (False, True)
    assert stage_map["extraction"] == (False, True)
    assert stage_map["initial_report_route"] == (False, True)


def test_live_json_repair_handles_empty_truncated_output_without_blank_assistant_turn(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "model": "reasoner",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "thought too long",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 100, "total_tokens": 110},
                },
            )
        # Assistant repair message must never be empty string, and user prompt notes truncation
        asst_msg = body["messages"][-2]
        user_msg = body["messages"][-1]
        assert asst_msg["role"] == "assistant"
        assert str(asst_msg["content"]).strip() != ""
        assert "max_tokens" in user_msg["content"]
        return httpx.Response(
            200,
            json={
                "model": "reasoner",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    settings = _live_settings(tmp_path / "trunc.sqlite3", llm_json_repair_retries=1)
    client = OpenAICompatibleClient(
        settings, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    parsed = client.complete_json(
        [{"role": "user", "content": "go"}], stage="t", json_schema=schema
    )
    assert parsed == {"ok": True}
    assert calls == 2


@pytest.mark.asyncio
async def test_live_deepseek_reasoner_preserves_reasoning_content_on_in_turn_tool_calls(
    tmp_path: Path,
) -> None:
    """DeepSeek thinking mode requires `reasoning_content` on in-turn assistant tool messages."""
    turn_step = 0
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_step
        turn_step += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)

        if turn_step == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {
                            "model": "deepseek-reasoner",
                            "choices": [{"delta": {"reasoning_content": "先查火灾高发区域"}}],
                        },
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "tc_ds_1",
                                                "function": {
                                                    "name": "execute_sql",
                                                    "arguments": '{"sql_id":"fire-region"}',
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        },
                    ]
                ),
            )
        if turn_step == 2:
            # Simulate DeepSeek's strict 400 check for in-turn reasoning_content
            asst_tc = next(
                m for m in body["messages"] if m["role"] == "assistant" and m.get("tool_calls")
            )
            if not asst_tc.get("reasoning_content"):
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": (
                                'The "reasoning_content" in the thinking mode '
                                "must be passed back."
                            )
                        }
                    },
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {"choices": [{"delta": {"content": "高新区近三年火灾起数最高。"}}]},
                        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    ]
                ),
            )
        # Turn 2 (new user turn): historical assistant tool message must NOT resend old reasoning
        hist_asst = [m for m in body["messages"] if m["role"] == "assistant"]
        assert all("reasoning_content" not in m for m in hist_asst)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(
                [
                    {"choices": [{"delta": {"content": "好的，已了解。"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                ]
            ),
        )

    db_path = seed_sandbox(tmp_path / "deepseek.sqlite3")
    settings = _live_settings(db_path, llm_model="deepseek-reasoner")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ahttp:
        client = OpenAICompatibleClient(settings, async_http_client=ahttp)
        agent = CommandAgent(settings=settings, db_path=db_path, llm_client=client)

        evs1 = [
            ev
            async for ev in agent.astream_query(
                "研判近三年火灾高发区域分布", conversation_id="conv_ds"
            )
        ]
        assert evs1[-1].event_type == "complete"
        assert "高新区" in evs1[-1].data["answer"]

        evs2 = [
            ev
            async for ev in agent.astream_query("谢谢", conversation_id="conv_ds")
        ]
        assert evs2[-1].event_type == "complete"
        assert evs2[-1].data["answer"] == "好的，已了解。"
    assert turn_step == 3


@pytest.mark.asyncio
async def test_live_openai_reasoning_model_adapts_max_completion_tokens_and_temperature(
    tmp_path: Path,
) -> None:
    """OpenAI o3/gpt-5 400s on `max_tokens` and `temperature=0.0` auto-adapt & cache."""
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": (
                            "Unsupported parameter: 'max_tokens'. "
                            "Use 'max_completion_tokens'."
                        )
                    }
                },
            )
        if "temperature" in body and body["temperature"] != 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported value: 'temperature' does not support 0.0."
                    }
                },
            )
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes(
                    [
                        {"model": "o3-mini", "choices": [{"delta": {"content": "stream ok"}}]},
                        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    ]
                ),
            )
        return httpx.Response(
            200,
            json={
                "model": "o3-mini",
                "choices": [{"message": {"role": "assistant", "content": "sync ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    settings = _live_settings(
        tmp_path / "o3.sqlite3",
        llm_model="o3-mini",
        llm_reasoning_effort="low",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ahttp:
        client = OpenAICompatibleClient(
            settings,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            async_http_client=ahttp,
        )
        r1 = client.complete([{"role": "user", "content": "hi"}], stage="probe")
        assert r1.content == "sync ok"
        # Cached flags mean the second call & streaming call succeed on the very first attempt!
        chunks = [
            c
            async for c in client.astream_complete(
                [{"role": "user", "content": "hi2"}], stage="s"
            )
        ]
        assert chunks[-1].response is not None
        assert chunks[-1].response.content == "stream ok"

    assert len(seen) == 4  # 1(400 max_tokens) + 1(400 temp) + 1(200 sync) + 1(200 stream)
    assert "max_completion_tokens" in seen[-1]
    assert "max_tokens" not in seen[-1]
    assert "temperature" not in seen[-1]


def test_embedding_api_key_never_leaks_across_different_origins(tmp_path: Path) -> None:
    auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_headers.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    # Different origin (local llama-server) with empty embedding_api_key must NOT receive LLM key
    diff_settings = _live_settings(
        tmp_path / "emb1.sqlite3",
        llm_base_url="https://api.openai.com/v1",
        llm_api_key="sk-cloud-secret",
        embedding_base_url="http://127.0.0.1:8081/v1",
        embedding_api_key="",
        embedding_model="qwen3-embed",
    )
    c_diff = OpenAICompatibleClient(
        diff_settings, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert c_diff.embed(["hello"]) == [[0.1, 0.2]]
    assert auth_headers[-1] is None

    # Same origin with empty embedding_api_key inherits llm_api_key
    same_settings = _live_settings(
        tmp_path / "emb2.sqlite3",
        llm_base_url="https://api.openai.com/v1",
        llm_api_key="sk-cloud-secret",
        embedding_base_url="https://api.openai.com/v1",
        embedding_api_key="",
        embedding_model="text-embedding-3-small",
    )
    c_same = OpenAICompatibleClient(
        same_settings, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert c_same.embed(["hello"]) == [[0.1, 0.2]]
    assert auth_headers[-1] == "Bearer sk-cloud-secret"


def test_http_200_provider_error_and_stream_4xx_body_and_parallel_tool_collision(
    tmp_path: Path,
) -> None:
    settings = _live_settings(tmp_path / "edge.sqlite3")

    # 1. HTTP 200 with {"error": ...} must raise RuntimeError and log failed attempt in ledger
    ledger = CallLedger()
    err200_client = OpenAICompatibleClient(
        settings,
        ledger=ledger,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"error": {"message": "Insufficient Balance"}})
            )
        ),
    )
    with pytest.raises(RuntimeError, match="Insufficient Balance"):
        err200_client.complete([{"role": "user", "content": "hi"}], stage="s")
    assert ledger.summary()["failure_count"] == 1
    assert ledger.summary()["success_count"] == 0

    # 2. Streaming 401/400 response must buffer body before raising so exc.response.text is readable
    err401_client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(401, text="invalid_api_key_detail")
            )
        ),
    )
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        list(err401_client.stream_complete([{"role": "user", "content": "hi"}], stage="s"))
    assert "invalid_api_key_detail" in exc_info.value.response.text

    # 3. Parallel tool_calls reusing index=0 with distinct ids must not corrupt each other
    collision_sse = _sse_bytes(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_A",
                                    "function": {
                                        "name": "execute_sql",
                                        "arguments": '{"sql_id":"a"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_B",
                                    "function": {
                                        "name": "execute_sql",
                                        "arguments": '{"sql_id":"b"}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ]
    )
    coll_client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=collision_sse
                )
            )
        ),
    )
    chunks = list(coll_client.stream_complete([{"role": "user", "content": "hi"}], stage="s"))
    tcs = chunks[-1].response.tool_calls  # type: ignore[union-attr]
    assert [(tc.id, tc.name, tc.arguments) for tc in tcs] == [
        ("call_A", "execute_sql", {"sql_id": "a"}),
        ("call_B", "execute_sql", {"sql_id": "b"}),
    ]


def test_toolset_dispatch_resists_non_string_args_and_parses_stringified_charts(
    tmp_path: Path,
) -> None:
    db = seed_sandbox(tmp_path / "tools_live.sqlite3")
    root = detect_project_root()
    session = CommandSessionState(
        session_id="s_live", incident_id="INC_SYN_2026_0001", scenario_id="fire-trend-analysis"
    )
    toolset = CommandToolset(
        db_path=db,
        scenario_registry=ScenarioRegistry(root / "configs" / "scenarios"),
        retriever=LocalHybridRetriever(root / "data" / "knowledge"),
        session=session,
    )

    # Non-string sql_id must not crash with AttributeError, and should list scenario sqlIds
    bad_sql_id = json.loads(toolset.dispatch("execute_sql", {"sql_id": 999}))
    assert bad_sql_id["success"] is False
    assert "fire-region" in bad_sql_id["error"]

    # Non-string incident_id must not crash with AttributeError
    bad_inc = json.loads(toolset.dispatch("get_upstream_incident_context", {"incident_id": 12345}))
    assert bad_inc["success"] is True
    assert bad_inc["incident_id"] == "12345"

    # Stringified JSON charts array emitted by smaller LLMs parses cleanly
    chart_json = json.dumps(
        [
            {
                "type": "bar",
                "title": "各区起数",
                "categories": ["东城区", "高新区"],
                "series": [{"name": "起数", "data": [10, 20]}],
            }
        ],
        ensure_ascii=False,
    )
    chart_res = json.loads(toolset.dispatch("submit_charts", {"charts": chart_json}))
    assert chart_res["success"] is True
    assert chart_res["chart_count"] == 1

    # Cross-incident execute_sql fuses the newly queried incident instead of stale cached one
    toolset.get_incident_situation_timeline("INC_SYN_2026_0001")
    cross = toolset.execute_sql(
        sql="SELECT notes FROM field_updates WHERE incident_id = @incident_id",
        incident_id="INC_SYN_2026_0002",
        result_name="跨警情现场反馈",
    )
    assert cross["success"] is True
    assert "situation_timeline" in cross
    assert cross["group_messages"]["incident_id"] == "INC_SYN_2026_0002"


def test_api_live_upstream_error_status_codes_and_no_orphan_conversation_on_bad_leaf(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "api_errors.sqlite3"
    settings = _live_settings(db_path)
    app = create_app(settings=settings, db_path=db_path, auto_seed=True)

    # 1. Invalid leaf_id returns 400 and does NOT leave an orphan conversation row
    client = TestClient(app)
    bad_leaf = client.post(
        "/api/chat",
        json={"query": "hello", "conversation_id": "conv_ghost", "leaf_id": "ENT_NOPE"},
    )
    assert bad_leaf.status_code == 400
    assert client.get("/api/conversations").json()["count"] == 0

    # 2. Upstream timeout -> HTTP 504 on /api/chat and /api/intake
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("upstream slow", request=request)

    app.state.agent.llm_client = OpenAICompatibleClient(
        settings, http_client=httpx.Client(transport=httpx.MockTransport(timeout_handler))
    )
    chat_504 = client.post("/api/chat", json={"query": "研判近三年火灾高发区域分布"})
    assert chat_504.status_code == 504

    task_input = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    intake_504 = client.post("/api/intake", json={"task_input": task_input, "close": True})
    assert intake_504.status_code == 504

    # 3. Upstream 401 -> HTTP 502 Bad Gateway
    app.state.agent.llm_client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad key"))
        ),
    )
    assert client.post("/api/chat", json={"query": "hello"}).status_code == 502


def test_concurrent_sqlite_writes_succeed_without_lock_errors(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "concurrent.sqlite3")
    repo = StorageRepository(db_path)

    def _worker(idx: int) -> dict[str, Any]:
        return repo.upsert_incident_from_upstream(
            incident_id=f"INC_CONC_{idx % 3}",
            call_id=f"CALL_CONC_{idx}",
            view=None,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(24)))
    assert len(results) == 24
    assert all(r["action"] in {"inserted", "updated"} for r in results)


@pytest.mark.asyncio
async def test_live_stream_strips_inline_think_and_handles_whitespace_deltas(
    tmp_path: Path,
) -> None:
    """Inline `<think>...</think>` never leaks into final answer; blank deltas stay consistent."""
    step = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            frames = [
                {"model": "qwen3", "choices": [{"delta": {"content": "<think>内部分析</think>"}}]},
                {"choices": [{"delta": {"content": "\n高新区最高。"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        else:
            frames = [
                {"model": "qwen3", "choices": [{"delta": {"content": "   "}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(frames),
        )

    db_path = seed_sandbox(tmp_path / "inline_think.sqlite3")
    settings = _live_settings(db_path, llm_model="qwen3")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ahttp:
        client = OpenAICompatibleClient(settings, async_http_client=ahttp)
        agent = CommandAgent(settings=settings, db_path=db_path, llm_client=client)

        evs1 = [ev async for ev in agent.astream_query("查一下趋势")]
        ans1 = "".join(e.data["text"] for e in evs1 if e.event_type == "answer")
        assert "<think>" not in ans1
        assert ans1 == "高新区最高。"
        assert evs1[-1].data["answer"] == "高新区最高。"
        assert "内部分析" in evs1[-1].data["thinking"]

        evs2 = [ev async for ev in agent.astream_query("空白测试")]
        ans2 = "".join(e.data["text"] for e in evs2 if e.event_type == "answer")
        assert ans2 == "已完成查询。"
        assert evs2[-1].data["answer"] == "已完成查询。"


def test_embedding_circuit_breaker_avoids_repeated_dead_endpoint_stalls(tmp_path: Path) -> None:
    """When an optional embedding endpoint is unreachable, trip circuit breaker to BM25."""
    embed_attempts = 0

    class _CountingDeadEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]] | None:
            nonlocal embed_attempts
            embed_attempts += 1
            raise httpx.ConnectError("connection refused")

    retriever = LocalHybridRetriever(
        llm_client=_CountingDeadEmbedder(),
        embedding_error_cooldown_seconds=60.0,
    )
    for q in ("冒烟 火灾", "被困人数", "积水内涝", "消火栓"):
        hits = retriever.search(q, roles=["SCENE", "WRITING"], top_k=2)
        assert hits
    # Circuit breaker trips after the VERY FIRST failure instead of stalling on all 4 queries!
    assert embed_attempts == 1


def test_compile_extract_rows_rejects_string_integer_slot_and_missing_issue_stays_advisory(
    tmp_path: Path,
) -> None:
    """Integer slots reject string values for JSON repair; `missing_*` issues don't veto facts."""
    from fire_dispatch_agent.admission.engine import admit_proposal
    from fire_dispatch_agent.intake.proposal import compile_extract_rows, prepare_extraction_input

    task = json.loads((FIXTURES_DIR / "call_multisegment_part1.json").read_text(encoding="utf-8"))
    _, ctx = prepare_extraction_input(task, {"policy_rules": [], "knowledge_refs": []})
    bad_rows = {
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
                    "key": "c_floor",
                    "subject_key": "s1",
                    "relation": "incident_floor",
                    "scope": "scene",
                    "value_proposal": {
                        "value": "3楼",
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
                    "reason": "楼层",
                },
            }
        ],
        "issues": [
            {
                "code": "missing_field_injured_count",
                "description": "通话未提及受伤人数",
                "refs": [],
            }
        ],
    }
    with pytest.raises(ValueError, match="纯整数值"):
        compile_extract_rows(bad_rows, ctx)

    # Fix value to integer 3 while keeping missing_field_* issue -> must admit cleanly!
    bad_rows["items"][0]["claim"]["value_proposal"]["value"] = 3
    proposal, _ = compile_extract_rows(bad_rows, ctx)
    res = admit_proposal(
        task_input=task,
        proposal=proposal,
        knowledge={"policy_rules": [], "knowledge_refs": []},
        db_path=tmp_path / "missing_adv.sqlite3",
        batch_id="b1",
    )
    assert res["execution"]["status"] == "applied"
    assert len(res["view"]["current_facts"]) == 1
    assert res["view"]["current_facts"][0]["proposed_value"] == 3


def test_prefetched_situation_payload_stays_compact_and_preserves_all_verbatim_quotes(
    tmp_path: Path,
) -> None:
    """Prefetch payload deduplicates quotes so live ReAct never drops mid-call corrections."""
    from fire_dispatch_agent.command.agent import _compact_situation_payload
    from fire_dispatch_agent.command.memory import compact_tool_output

    db = seed_sandbox(tmp_path / "prefetch.sqlite3")
    offline_cfg = Settings(_env_file=None, mode="offline", sandbox_db=db)
    task = json.loads((FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8"))
    run_intake_pipeline(task, close=True, settings=offline_cfg, db_path=db)

    root = detect_project_root()
    session = CommandSessionState(session_id="s_pre", incident_id="INC_SYN_2026_0001")
    toolset = CommandToolset(
        db_path=db,
        scenario_registry=ScenarioRegistry(root / "configs" / "scenarios"),
        retriever=LocalHybridRetriever(root / "data" / "knowledge"),
        session=session,
    )
    toolset.get_upstream_incident_context("INC_SYN_2026_0001")
    toolset.get_incident_situation_timeline("INC_SYN_2026_0001")

    serialized = json.dumps(_compact_situation_payload(session), ensure_ascii=False)
    compacted, meta = compact_tool_output(serialized, max_chars=offline_cfg.tool_output_max_chars)
    assert meta["compacted"] is False
    assert "是5楼，不是4楼" in compacted
    assert "好像有2个人被困在楼道里" in compacted
    assert "502室找到2名被浓烟阻隔的老人" in compacted



