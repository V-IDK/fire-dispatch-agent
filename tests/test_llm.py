"""Unit tests for LLM gateway, call ledger, and offline replay client."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.llm import (
    CallLedger,
    OfflineReplayLLMClient,
    OpenAICompatibleClient,
    create_llm_client,
)


def test_call_ledger_records_and_summarizes(tmp_path: Path) -> None:
    ledger_path = tmp_path / "attempts.jsonl"
    ledger = CallLedger(ledger_path)
    ledger.append(
        request_id="REQ_1",
        attempt_id="ATT_1",
        stage="extraction",
        model="test-model",
        status="success",
        latency_ms=12.5,
        schema_valid=True,
        usage={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
    )
    ledger.append(
        request_id="REQ_2",
        attempt_id="ATT_2",
        stage="extraction",
        model="test-model",
        status="failed",
        latency_ms=5.0,
        error_type="TimeoutError",
    )

    reloaded = CallLedger(ledger_path)
    summary = reloaded.summary()
    assert summary["attempt_count"] == 2
    assert summary["success_count"] == 1
    assert summary["failure_count"] == 1
    assert summary["total_tokens"] == 150


def test_openai_compatible_client_uses_mock_transport_with_zero_network() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "mock-llm"
            return httpx.Response(
                200,
                json={
                    "model": "mock-llm",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": '{"ok": true, "count": 2}',
                                "reasoning_content": "checked",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]},
            )
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-unit-test-key",
        llm_model="mock-llm",
        embedding_base_url="https://mock.local/v1",
        embedding_model="mock-embed",
    )
    ledger = CallLedger()
    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleClient(settings, ledger=ledger, http_client=mock_http)

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer"}},
        "required": ["ok", "count"],
        "additionalProperties": False,
    }
    parsed = client.complete_json(
        [{"role": "user", "content": "hi"}],
        stage="unit_test",
        json_schema=schema,
    )
    assert parsed == {"ok": True, "count": 2}
    assert ledger.summary()["attempt_count"] == 1

    vecs = client.embed(["hello"])
    assert vecs == [[0.1, 0.2, 0.3]]


def test_factory_defaults_to_offline_replay_client() -> None:
    settings = Settings(_env_file=None, mode="offline")
    client = create_llm_client(settings)
    assert isinstance(client, OfflineReplayLLMClient)
    with pytest.raises(ValueError):
        # Non-JSON content passed to speaker_roles should raise JSONDecodeError (ValueError)
        client.complete_json([{"role": "user", "content": "not-json"}], stage="speaker_roles")


def test_complete_json_falls_back_on_400_and_caches_mode() -> None:
    seen_formats: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rf = body.get("response_format")
        seen_formats.append(rf)
        if rf and rf.get("type") == "json_schema":
            return httpx.Response(
                400,
                json={"error": {"message": "response_format type json_schema not supported"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "deepseek-compat",
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="deepseek-compat",
        llm_retry_base_delay=0.0,
    )
    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleClient(settings, http_client=mock_http)
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }

    first = client.complete_json(
        [{"role": "user", "content": "check"}], stage="fallback_test", json_schema=schema
    )
    assert first == {"ok": True}
    assert seen_formats[0]["type"] == "json_schema"
    assert seen_formats[1] == {"type": "json_object"}

    # Second call reuses cached json_object mode without hitting 400 again
    second = client.complete_json(
        [{"role": "user", "content": "check 2"}], stage="fallback_test", json_schema=schema
    )
    assert second == {"ok": True}
    assert len(seen_formats) == 3
    assert seen_formats[2] == {"type": "json_object"}


def test_complete_json_self_repairs_schema_validation_failure() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls == 1:
            # Missing required "count" field triggers local schema validation error
            content = '```json\n{"ok": true}\n```'
        else:
            # Repair prompt must have been appended
            assert any("校验" in str(m.get("content", "")) for m in body["messages"])
            content = '{"ok": true, "count": 3}'
        return httpx.Response(
            200,
            json={
                "model": "mock-llm",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="mock-llm",
        llm_json_repair_retries=1,
        llm_retry_base_delay=0.0,
    )
    client = OpenAICompatibleClient(
        settings, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer"}},
        "required": ["ok", "count"],
        "additionalProperties": False,
    }
    parsed = client.complete_json(
        [{"role": "user", "content": "need json"}], stage="repair_test", json_schema=schema
    )
    assert parsed == {"ok": True, "count": 3}
    assert calls == 2
    records = client.ledger.records()
    assert len(records) == 2
    assert records[0]["status"] == "schema_failed"
    assert records[0]["schema_valid"] is False
    assert records[0]["error_type"] == "ValidationError"
    assert records[1]["status"] == "success"
    assert records[1]["schema_valid"] is True


def test_ledger_marks_schema_failure_and_supports_configured_jsonl_persistence(
    tmp_path: Path,
) -> None:
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "mock-llm",
                "choices": [{"message": {"role": "assistant", "content": "not valid json"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    ledger_file = tmp_path / "llm_ledger.jsonl"
    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="mock-llm",
        llm_json_repair_retries=0,
        llm_retry_base_delay=0.0,
        llm_ledger_path=ledger_file,
    )
    client = OpenAICompatibleClient(
        settings,
        ledger=CallLedger(ledger_file),
        http_client=httpx.Client(transport=httpx.MockTransport(bad_json_handler)),
    )
    with pytest.raises(ValueError):
        client.complete_json([{"role": "user", "content": "hi"}], stage="bad_json")

    reloaded = CallLedger(ledger_file)
    summary = reloaded.summary()
    assert summary["attempt_count"] == 1
    assert summary["success_count"] == 0
    assert summary["failure_count"] == 1
    assert reloaded.records()[0]["status"] == "schema_failed"
    assert reloaded.records()[0]["schema_valid"] is False

    # Factory wires `llm_ledger_path` automatically when configured
    offline_settings = Settings(
        _env_file=None,
        mode="offline",
        llm_ledger_path=tmp_path / "factory_ledger.jsonl",
    )
    factory_client = create_llm_client(offline_settings)
    factory_client.complete([{"role": "user", "content": "ping"}], stage="generic")
    assert (tmp_path / "factory_ledger.jsonl").is_file()
    assert CallLedger(tmp_path / "factory_ledger.jsonl").summary()["success_count"] == 1


def test_transient_retries_on_429_and_timeout_but_not_on_401() -> None:
    attempts = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if attempts == 2:
            return httpx.Response(429, headers={"Retry-After": "1"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "model": "mock-llm",
                "choices": [{"message": {"role": "assistant", "content": "recovered"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="mock-llm",
        llm_max_retries=2,
        llm_retry_base_delay=0.0,
    )
    ledger = CallLedger()
    client = OpenAICompatibleClient(
        settings,
        ledger=ledger,
        http_client=httpx.Client(transport=httpx.MockTransport(flaky_handler)),
    )
    resp = client.complete([{"role": "user", "content": "hi"}], stage="retry_test")
    assert resp.content == "recovered"
    assert attempts == 3
    assert ledger.summary()["failure_count"] == 2
    assert ledger.summary()["success_count"] == 1

    # 401 Unauthorized must fail immediately without retry
    auth_attempts = 0

    def auth_fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal auth_attempts
        auth_attempts += 1
        return httpx.Response(401, text="invalid api key")

    auth_client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(auth_fail_handler)),
    )
    with pytest.raises(httpx.HTTPStatusError):
        auth_client.complete([{"role": "user", "content": "hi"}], stage="auth_fail")
    assert auth_attempts == 1


def test_connection_pool_reuse_and_retry_delay_helper() -> None:
    from fire_dispatch_agent.llm.gateway import _compute_retry_delay

    settings = Settings(_env_file=None, mode="live", llm_base_url="https://mock.local/v1")
    with OpenAICompatibleClient(settings) as client:
        pool_a = client._get_http_client()
        pool_b = client._get_http_client()
        assert pool_a is pool_b
    assert client._http is None

    # Retry-After header takes precedence over base delay (capped at 30s)
    resp_429 = httpx.Response(429, headers={"Retry-After": "3"})
    assert _compute_retry_delay(1, 0.5, resp_429) == 3.0
    assert _compute_retry_delay(1, 0.0, resp_429) == 0.0


def test_stream_complete_parses_reasoning_content_and_tool_calls() -> None:
    frames = [
        {"model": "stream-m", "choices": [{"delta": {"reasoning_content": "先查"}}]},
        {"choices": [{"delta": {"reasoning_content": "数据"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "tc_9",
                                "function": {"name": "exec", "arguments": '{"sql'},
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
                                "function": {
                                    "name": "ute_sql",
                                    "arguments": '_id":"fire-region"}',
                                },
                            }
                        ]
                    }
                }
            ]
        },
        {
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        },
    ]
    sse_stream = (
        "\n".join(f"data: {json.dumps(f, ensure_ascii=False)}" for f in frames)
        + "\ndata: [DONE]\n"
    )

    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        # First request has stream_options -> return 400 to test automatic fallback!
        if "stream_options" in body:
            return httpx.Response(400, text="stream_options unsupported")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_stream.encode("utf-8"),
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="stream-m",
        llm_max_retries=0,
        llm_retry_base_delay=0.0,
    )
    client = OpenAICompatibleClient(
        settings, http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    chunks = list(client.stream_complete([{"role": "user", "content": "trend"}], stage="stream"))
    reasoning = "".join(c.delta for c in chunks if c.event_type == "reasoning")
    final_chunk = chunks[-1]

    assert len(seen_payloads) == 2
    assert "stream_options" in seen_payloads[0]
    assert "stream_options" not in seen_payloads[1]
    assert reasoning == "先查数据"
    assert final_chunk.event_type == "final"
    assert final_chunk.response is not None
    assert final_chunk.response.usage["total_tokens"] == 19
    assert len(final_chunk.response.tool_calls) == 1
    assert final_chunk.response.tool_calls[0].id == "tc_9"
    assert final_chunk.response.tool_calls[0].name == "execute_sql"
    assert final_chunk.response.tool_calls[0].arguments == {"sql_id": "fire-region"}


@pytest.mark.asyncio
async def test_astream_complete_streams_token_deltas_asynchronously() -> None:
    frames = [
        {"model": "async-m", "choices": [{"delta": {"content": "高新区"}}]},
        {"choices": [{"delta": {"content": "火灾最多。"}}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10},
        },
    ]
    sse_stream = (
        "\n".join(f"data: {json.dumps(f, ensure_ascii=False)}" for f in frames)
        + "\ndata: [DONE]\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_stream.encode("utf-8"),
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="async-m",
        llm_retry_base_delay=0.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ahttp:
        client = OpenAICompatibleClient(settings, async_http_client=ahttp)
        chunks = [
            c
            async for c in client.astream_complete(
                [{"role": "user", "content": "hi"}], stage="async_stream"
            )
        ]

    content_deltas = [c.delta for c in chunks if c.event_type == "content"]
    assert content_deltas == ["高新区", "火灾最多。"]
    assert chunks[-1].event_type == "final"
    assert chunks[-1].response is not None
    assert chunks[-1].response.content == "高新区火灾最多。"
    assert chunks[-1].response.usage["total_tokens"] == 10


def test_complete_json_never_appends_trailing_system_rejects_bool_as_int_and_correlates_req_id(
) -> None:
    seen_payloads: list[dict[str, Any]] = []
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        # Never allow any system message after index 0
        roles = [m["role"] for m in body["messages"]]
        assert all(role != "system" for role in roles[1:]), f"Trailing system message: {roles}"
        if call_idx == 1:
            return httpx.Response(400, json={"error": {"message": "json_schema not supported"}})
        if call_idx == 2:
            # bool `true` must be rejected by StrictValidator for integer field!
            return httpx.Response(
                200,
                json={
                    "model": "mock-llm",
                    "choices": [{"message": {"role": "assistant", "content": '{"count": true}'}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "mock-llm",
                "choices": [{"message": {"role": "assistant", "content": '{"count": 2}'}}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9},
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="mock-llm",
        llm_json_repair_retries=1,
        llm_retry_base_delay=0.0,
    )
    ledger = CallLedger()
    client = OpenAICompatibleClient(
        settings,
        ledger=ledger,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer", "minimum": 0}},
        "required": ["count"],
        "additionalProperties": False,
    }
    parsed = client.complete_json(
        [{"role": "system", "content": "你是助手"}, {"role": "user", "content": "给出数量"}],
        stage="strict_int",
        json_schema=schema,
    )
    assert parsed == {"count": 2}
    # Non-OpenAI-strict schema (`minimum`) automatically sets strict=False
    assert seen_payloads[0]["response_format"]["json_schema"]["strict"] is False
    # All attempts (fallback + schema_failed + repaired success) share ONE logical request_id
    req_ids = {rec["request_id"] for rec in ledger.records()}
    assert len(req_ids) == 1
    assert any(rec["status"] == "schema_failed" for rec in ledger.records())


def test_stream_handles_provider_error_premature_eof_missing_index_and_bad_tool_args() -> None:
    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="stream-m",
        llm_max_retries=0,
        llm_retry_base_delay=0.0,
    )

    # 1. In-stream HTTP 200 error object must raise and log a ledger failure
    err_sse = b'data: {"error": {"message": "context_length_exceeded"}}\n\n'
    ledger_err = CallLedger()
    err_client = OpenAICompatibleClient(
        settings,
        ledger=ledger_err,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=err_sse
                )
            )
        ),
    )
    with pytest.raises(RuntimeError, match="context_length_exceeded"):
        list(err_client.stream_complete([{"role": "user", "content": "hi"}], stage="s_err"))
    assert ledger_err.summary()["failure_count"] == 1

    # 2. Premature EOF (no [DONE] and no finish_reason) must raise RemoteProtocolError
    trunc_sse = b'data: {"choices": [{"delta": {"content": "half"}}]}\n'
    ledger_eof = CallLedger()
    eof_client = OpenAICompatibleClient(
        settings,
        ledger=ledger_eof,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=trunc_sse
                )
            )
        ),
    )
    with pytest.raises(httpx.RemoteProtocolError, match="Incomplete SSE stream"):
        list(eof_client.stream_complete([{"role": "user", "content": "hi"}], stage="s_eof"))
    assert ledger_eof.summary()["failure_count"] == 1

    # 3. Missing tool_call index merges deltas, and malformed arguments degrade to _parse_error
    bad_args_frames = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"id": "tc_bad", "function": {"name": "execute_", "arguments": '{"a":'}}
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [{"function": {"name": "sql", "arguments": "broken}"}}]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ]
    bad_sse = "\n".join(
        f"data: {json.dumps(f, ensure_ascii=False)}" for f in bad_args_frames
    ).encode("utf-8")
    ok_client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=bad_sse
                )
            )
        ),
    )
    chunks = list(ok_client.stream_complete([{"role": "user", "content": "hi"}], stage="s_tool"))
    final = chunks[-1].response
    assert final is not None
    assert len(final.tool_calls) == 1
    assert final.tool_calls[0].name == "execute_sql"
    assert "_parse_error" in final.tool_calls[0].arguments


def test_call_ledger_bounds_memory_and_skips_corrupt_jsonl_lines(tmp_path: Path) -> None:
    ledger_path = tmp_path / "corrupt.jsonl"
    ledger = CallLedger(ledger_path, max_memory_records=2)
    for i in range(4):
        ledger.append(
            request_id=f"REQ_{i}",
            attempt_id=f"ATT_{i}",
            stage="s",
            model="m",
            status="success",
            latency_ms=1.0,
            usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
    # Append a corrupted partial line as if process crashed mid-write
    with ledger_path.open("a", encoding="utf-8") as stream:
        stream.write('{"broken": tru\n')

    reloaded = CallLedger(ledger_path, max_memory_records=2)
    assert len(reloaded.records()) == 2
    summary = reloaded.summary()
    assert summary["attempt_count"] == 4
    assert summary["total_tokens"] == 60
    assert summary["corrupt_lines_skipped"] == 1


@pytest.mark.asyncio
async def test_acomplete_json_and_aembed_work_asynchronously() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]})
        return httpx.Response(
            200,
            json={
                "model": "async-llm",
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="async-llm",
        embedding_base_url="https://mock.local/v1",
        embedding_model="embed-m",
        llm_retry_base_delay=0.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as ahttp:
        client = OpenAICompatibleClient(settings, async_http_client=ahttp)
        schema = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
        parsed = await client.acomplete_json(
            [{"role": "user", "content": "hi"}],
            stage="async_json",
            json_schema=schema,
        )
        vecs = await client.aembed(["hello"])
    assert parsed == {"ok": True}
    assert vecs == [[0.5, 0.5]]


def test_offline_replay_validates_raw_string_scripted_response_and_rejects_bool_int() -> None:
    from jsonschema import ValidationError

    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["count"],
        "additionalProperties": False,
    }
    client = OfflineReplayLLMClient(scripted_responses={"raw_bad": '{"count": true}'})
    with pytest.raises(ValidationError):
        client.complete([{"role": "user", "content": "x"}], stage="raw_bad", json_schema=schema)
    assert client.ledger.records()[-1]["status"] == "schema_failed"
    assert client.ledger.records()[-1]["schema_valid"] is False


def test_complete_json_self_repairs_post_validator_semantic_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls == 1:
            content = '{"subject_key": "missing_subj"}'
        else:
            assert any("declared_subjects" in str(m.get("content", "")) for m in body["messages"])
            content = '{"subject_key": "subj_1"}'
        return httpx.Response(
            200,
            json={
                "model": "mock-llm",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            },
        )

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="mock-llm",
        llm_json_repair_retries=1,
        llm_retry_base_delay=0.0,
    )
    ledger = CallLedger()
    client = OpenAICompatibleClient(
        settings,
        ledger=ledger,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    schema = {
        "type": "object",
        "properties": {"subject_key": {"type": "string"}},
        "required": ["subject_key"],
        "additionalProperties": False,
    }

    def _check_semantic(data: dict[str, Any]) -> None:
        if data["subject_key"] != "subj_1":
            raise ValueError("unknown subject_key; declared_subjects=['subj_1']")

    parsed = client.complete_json(
        [{"role": "user", "content": "pick subject"}],
        stage="semantic_repair",
        json_schema=schema,
        post_validator=_check_semantic,
    )
    assert parsed == {"subject_key": "subj_1"}
    assert calls == 2
    records = ledger.records()
    assert len(records) == 2
    assert records[0]["status"] == "schema_failed"
    assert records[0]["request_id"] == records[1]["request_id"]
    assert records[1]["status"] == "success"


def test_reasoning_effort_included_only_when_configured() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "reasoning-m",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )

    base_kwargs = {
        "_env_file": None,
        "mode": "live",
        "llm_base_url": "https://mock.local/v1",
        "llm_api_key": "mock-key",
        "llm_model": "reasoning-m",
        "llm_retry_base_delay": 0.0,
    }
    c_off = OpenAICompatibleClient(
        Settings(**base_kwargs),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    c_off.complete([{"role": "user", "content": "hi"}], stage="no_effort")

    c_low = OpenAICompatibleClient(
        Settings(**base_kwargs, llm_reasoning_effort="low"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    c_low.complete([{"role": "user", "content": "hi"}], stage="low_effort")

    assert "reasoning_effort" not in seen[0]
    assert seen[1]["reasoning_effort"] == "low"


def test_stream_options_flag_not_poisoned_by_unrelated_400() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(400, text="context_length_exceeded")

    settings = Settings(
        _env_file=None,
        mode="live",
        llm_base_url="https://mock.local/v1",
        llm_api_key="mock-key",
        llm_model="stream-m",
        llm_max_retries=0,
        llm_retry_base_delay=0.0,
    )
    client = OpenAICompatibleClient(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(httpx.HTTPStatusError):
        list(client.stream_complete([{"role": "user", "content": "too long"}], stage="probe"))

    assert call_count == 2  # tried once with stream_options, once without, both failed 400
    assert client._supports_stream_options is True  # NOT poisoned by unrelated 400!
