"""Unit & end-to-end tests for cross-cutting span tracing (`observability/`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from fire_dispatch_agent.command import CommandAgent
from fire_dispatch_agent.config import (
    Settings,
    clear_settings_cache,
    detect_project_root,
)
from fire_dispatch_agent.intake import run_intake_pipeline
from fire_dispatch_agent.llm import OpenAICompatibleClient
from fire_dispatch_agent.observability import (
    InMemoryTraceStore,
    JsonlSpanExporter,
    Tracer,
    configure_tracer,
    get_current_span_id,
    get_current_trace_id,
    get_tracer,
    load_jsonl_spans,
    reset_tracer,
    sanitize_attributes,
    use_tracer,
)
from fire_dispatch_agent.storage import seed_sandbox

FIXTURES_DIR = detect_project_root() / "data" / "fixtures"


def _collect_span_names(nodes: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for node in nodes:
        names.append(node["name"])
        names.extend(_collect_span_names(node.get("children") or []))
    return names


def test_sync_nested_spans_redaction_exceptions_and_ring_buffer(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "traces.jsonl"
    store = InMemoryTraceStore(max_traces=2)
    tracer = Tracer(
        enabled=True,
        store=store,
        exporters=[JsonlSpanExporter(jsonl_path)],
        capture_content=False,
    )

    with tracer.start_span(
        "root.op",
        kind="server",
        attributes={
            "incident_id": "INC_1",
            "api_key": "sk-super-secret",
            "llm.total_tokens": 42,
            "nested": {"authorization": "Bearer xyz", "ok": "yes"},
        },
    ) as root:
        assert get_current_trace_id() == root.trace_id
        assert get_current_span_id() == root.span_id
        root.set_content_attribute("hidden_prompt", "should not be recorded")
        with tracer.start_span("child.llm", kind="llm") as child:
            assert child.trace_id == root.trace_id
            assert child.parent_span_id == root.span_id
            child.set_attribute("llm.total_tokens", 42)
            child.add_event("token_batch", {"count": 10})

    # Context vars cleanly reset after leaving root span
    assert get_current_trace_id() is None
    assert get_current_span_id() is None

    tree = store.get_trace_tree(root.trace_id)
    assert tree is not None
    assert tree["summary"]["span_count"] == 2
    assert tree["summary"]["llm_call_count"] == 1
    assert tree["summary"]["total_tokens"] == 42
    assert tree["summary"]["status"] == "ok"
    root_node = tree["roots"][0]
    assert root_node["attributes"]["api_key"] == "[REDACTED]"
    assert root_node["attributes"]["llm.total_tokens"] == 42
    assert root_node["attributes"]["nested"]["authorization"] == "[REDACTED]"
    assert "hidden_prompt" not in root_node["attributes"]
    assert root_node["children"][0]["name"] == "child.llm"

    # Exception recording preserves original exception and marks error status
    with pytest.raises(RuntimeError, match="boom"):
        with tracer.start_span("failing.op") as err_span:
            raise RuntimeError("boom")
    err_tree = store.get_trace_tree(err_span.trace_id)
    assert err_tree is not None
    assert err_tree["summary"]["status"] == "error"
    assert err_tree["roots"][0]["error_type"] == "RuntimeError"
    assert err_tree["roots"][0]["error_message"] == "boom"

    # Ring buffer evicts oldest trace when max_traces=2 is exceeded
    with tracer.start_span("third.op") as third:
        third.set_attribute("k", 3)
    assert store.get_trace_tree(root.trace_id) is None
    assert store.get_trace_tree(third.trace_id) is not None

    # JSONL exporter persisted every finished span across all 3 traces
    persisted = load_jsonl_spans(jsonl_path)
    assert len(persisted) == 4

    # Sanitizer truncates overly long values and redacts bearer/secret keys
    cleaned = sanitize_attributes({"secret_token": "abc", "long_text": "x" * 700})
    assert cleaned["secret_token"] == "[REDACTED]"
    assert "len=700" in cleaned["long_text"]


def test_disabled_tracer_is_noop() -> None:
    store = InMemoryTraceStore()
    tracer = Tracer(enabled=False, store=store)
    with tracer.start_span("ignored.op") as span:
        span.set_attribute("a", 1)
    assert store.list_traces() == []


@pytest.mark.asyncio
async def test_async_span_propagates_across_asyncio_to_thread() -> None:
    tracer = Tracer(enabled=True)

    def _blocking_worker() -> str | None:
        with tracer.start_span("worker.sql", kind="tool") as child:
            child.set_attribute("sql.row_count", 5)
            return child.parent_span_id

    async with tracer.astart_span("async.root", kind="server") as root:
        parent_seen = await asyncio.to_thread(_blocking_worker)

    assert parent_seen == root.span_id
    tree = tracer.store.get_trace_tree(root.trace_id)
    assert tree is not None
    assert tree["summary"]["tool_call_count"] == 1
    assert tree["roots"][0]["children"][0]["name"] == "worker.sql"


def test_intake_pipeline_produces_full_parent_child_span_tree(tmp_path: Path) -> None:
    db_path = tmp_path / "trace_intake.sqlite3"
    jsonl_path = tmp_path / "intake_traces.jsonl"
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        trace_enabled=True,
        trace_path=jsonl_path,
    )
    tracer = configure_tracer(settings)
    try:
        task_input = json.loads(
            (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
        )
        res = run_intake_pipeline(task_input, close=True, settings=settings, db_path=db_path)
        trace_id = res["trace_id"]
        assert trace_id

        tree = tracer.store.get_trace_tree(trace_id)
        assert tree is not None
        assert tree["summary"]["root_name"] == "intake.pipeline"
        assert tree["summary"]["incident_id"] == "INC_SYN_2026_0001"
        assert tree["summary"]["status"] == "ok"
        assert tree["summary"]["llm_call_count"] >= 3
        assert tree["summary"]["retrieval_count"] >= 1
        assert tree["summary"]["total_tokens"] > 0

        names = _collect_span_names(tree["roots"])
        for expected in (
            "intake.pipeline",
            "intake.speaker_roles",
            "intake.prefix_check",
            "intake.knowledge_retrieval",
            "knowledge.execute_plan",
            "intake.proposal_extraction",
            "admission.admit_proposal",
            "reporting.initial_report",
            "llm.complete",
        ):
            assert expected in names
        assert jsonl_path.is_file()
        assert len(load_jsonl_spans(jsonl_path)) == tree["summary"]["span_count"]
    finally:
        reset_tracer()


@pytest.mark.asyncio
async def test_command_agent_async_live_react_produces_full_span_tree(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "trace_cmd.sqlite3")
    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-secret-key",
        llm_model="trace-model",
        llm_retry_base_delay=0.0,
        sandbox_db=db_path,
        trace_enabled=True,
        trace_capture_content=True,
    )
    tracer = configure_tracer(settings)

    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            frames: list[dict[str, Any]] = [
                {
                    "model": "trace-model",
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "tc_tr_1",
                                        "function": {
                                            "name": "execute_sql",
                                            "arguments": '{"sql_id":"fire-region"}',
                                        },
                                    }
                                ]
                            }
                        }
                    ],
                },
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            ]
        else:
            frames = [
                {"model": "trace-model", "choices": [{"delta": {"content": "高新区火灾最多。"}}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                },
            ]
        sse = (
            "\n".join(f"data: {json.dumps(f, ensure_ascii=False)}" for f in frames)
            + "\ndata: [DONE]\n"
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ahttp:
            llm_client = OpenAICompatibleClient(settings, async_http_client=ahttp)
            agent = CommandAgent(settings=settings, db_path=db_path, llm_client=llm_client)
            events = [ev async for ev in agent.astream_query("研判近三年火灾高发区域分布")]

        complete = next(e.data for e in events if e.event_type == "complete")
        trace_id = complete["trace_id"]
        assert trace_id

        tree = tracer.store.get_trace_tree(trace_id)
        assert tree is not None
        assert tree["summary"]["root_name"] == "command.query"
        assert tree["summary"]["llm_call_count"] == 2
        assert tree["summary"]["tool_call_count"] == 1
        assert tree["summary"]["total_tokens"] == 33

        names = _collect_span_names(tree["roots"])
        assert "command.route" in names
        assert "command.react_step" in names
        assert "llm.astream_complete" in names
        assert "tool.execute_sql" in names
        # Captured query preview when trace_capture_content=True
        assert "高发区域" in tree["roots"][0]["attributes"]["command.query"]
    finally:
        reset_tracer()


@pytest.mark.asyncio
async def test_astart_span_handles_cross_context_generator_close_and_emits_span() -> None:
    tracer = Tracer(enabled=True)

    async def sse_gen():
        async with tracer.astart_span("sse.stream", kind="server") as span:
            yield span.trace_id
            yield "second"

    gen = sse_gen()
    trace_id = await gen.__anext__()
    # Simulate Starlette/uvicorn finalizing the async generator from another Task/Context
    await asyncio.create_task(gen.aclose())

    tree = tracer.store.get_trace_tree(trace_id)
    assert tree is not None
    assert tree["summary"]["status"] == "ok"
    assert tree["summary"]["error_count"] == 0
    assert tree["summary"]["span_count"] == 1
    assert any(ev["name"] == "generator_closed" for ev in tree["roots"][0]["events"])


def test_get_tracer_lazily_respects_env_settings_and_value_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jsonl_path = tmp_path / "env_traces.jsonl"
    reset_tracer()
    clear_settings_cache()
    monkeypatch.setenv("FDA_TRACE_ENABLED", "true")
    monkeypatch.setenv("FDA_TRACE_PATH", str(jsonl_path))
    try:
        tracer = get_tracer()
        with pytest.raises(RuntimeError):
            with tracer.start_span("err.leak") as span:
                span.set_attribute(
                    "endpoint",
                    "https://user:pass123@api.local/v1?api_key=abc999",
                )
                raise RuntimeError("Authorization Bearer secret_token_123456 sk-abcdef1234567890")

        tree = tracer.store.get_trace_tree(span.trace_id)
        assert tree is not None
        root = tree["roots"][0]
        assert "pass123" not in root["attributes"]["endpoint"]
        assert "abc999" not in root["attributes"]["endpoint"]
        assert "secret_token_123456" not in (root["error_message"] or "")
        assert "sk-abcdef1234567890" not in (root["error_message"] or "")
        assert jsonl_path.is_file()
        assert len(load_jsonl_spans(jsonl_path)) == 1
    finally:
        reset_tracer()
        clear_settings_cache()


def test_use_tracer_isolates_concurrent_tracers_and_bounds_spans_per_trace() -> None:
    store_a = InMemoryTraceStore(max_traces=10, max_spans_per_trace=3)
    tracer_a = Tracer(enabled=True, store=store_a)
    tracer_b = Tracer(enabled=True)

    with use_tracer(tracer_a):
        with get_tracer().start_span("op_a") as root_a:
            for idx in range(5):
                with get_tracer().start_span(f"child_{idx}"):
                    pass
        with use_tracer(tracer_b):
            with get_tracer().start_span("op_b") as root_b:
                pass

    assert len(store_a.get_spans(root_a.trace_id)) == 3
    assert store_a.get_trace_tree(root_b.trace_id) is None
    assert tracer_b.store.get_trace_tree(root_b.trace_id) is not None


def test_llm_reasoning_tokens_and_chars_are_recorded_in_spans_and_trace_summary() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "glm-5.3-flash",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "先逐条核对字段约束再输出",
                            "content": '{"ok": true}',
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 50,
                    "total_tokens": 70,
                    "completion_tokens_details": {"reasoning_tokens": 38},
                },
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="glm-5.3-flash",
        llm_reasoning_effort="low",
        llm_retry_base_delay=0.0,
    )
    tracer = configure_tracer(settings)
    client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with tracer.start_span("reasoning.probe") as root:
        parsed = client.complete_json([{"role": "user", "content": "ok?"}], stage="probe_reason")
    assert parsed == {"ok": True}
    assert client.ledger.summary()["reasoning_tokens"] == 38

    tree = tracer.store.get_trace_tree(root.trace_id)
    assert tree is not None
    assert tree["summary"]["reasoning_tokens"] == 38
    llm_node = tree["roots"][0]["children"][0]
    assert llm_node["attributes"]["llm.reasoning_tokens"] == 38
    assert llm_node["attributes"]["llm.reasoning_chars"] == len("先逐条核对字段约束再输出")
    assert llm_node["attributes"]["llm.reasoning_effort"] == "low"


def test_tracer_p1_fixes_template_id_disabled_none_and_jsonl_hydration(tmp_path: Path) -> None:
    from fire_dispatch_agent.observability import build_tracer_from_settings

    # 1. reporting.initial_report span records non-null report.template_id
    db_path = tmp_path / "trace_p1.sqlite3"
    jsonl_path = tmp_path / "persisted_traces.jsonl"
    settings = Settings(
        _env_file=None,
        mode="offline",
        sandbox_db=db_path,
        trace_enabled=True,
        trace_path=jsonl_path,
    )
    tracer1 = build_tracer_from_settings(settings)
    task_input = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    with use_tracer(tracer1):
        res = run_intake_pipeline(task_input, close=True, settings=settings, db_path=db_path)

    trace_id = res["trace_id"]
    assert trace_id is not None
    rep_spans = [
        s for s in tracer1.store.get_spans(trace_id) if s.name == "reporting.initial_report"
    ]
    assert rep_spans and rep_spans[0].attributes["report.template_id"] == "T001"

    # 2. Corrupted JSONL line is skipped gracefully and persisted traces hydrate across restarts
    with jsonl_path.open("a", encoding="utf-8") as stream:
        stream.write("{broken_json_line\n")
    tracer2 = build_tracer_from_settings(settings)
    hydrated_tree = tracer2.store.get_trace_tree(trace_id)
    assert hydrated_tree is not None
    assert hydrated_tree["summary"]["root_name"] == "intake.pipeline"

    # 3. Disabled tracer yields trace_id=None (never empty string "")
    disabled_tracer = Tracer(enabled=False)
    seed_sandbox(db_path)
    with use_tracer(disabled_tracer):
        cmd_res = CommandAgent(settings=settings, db_path=db_path).ask(
            "近三年明湖市火灾警情总体趋势如何？"
        )
    assert cmd_res.trace_id is None
