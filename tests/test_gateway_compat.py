"""Focused SDK compatibility tests for `OpenAICompatibleClient` & retriever circuit breaker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest

from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.knowledge import LocalHybridRetriever
from fire_dispatch_agent.llm import OpenAICompatibleClient


def _sse(frames: list[dict[str, Any]]) -> bytes:
    return (
        "\n\n".join(f"data: {json.dumps(f, ensure_ascii=False)}" for f in frames)
        + "\n\ndata: [DONE]\n\n"
    ).encode("utf-8")


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "llm_base_url": "https://api.openai.com/v1",
        "llm_api_key": "sk-test-only",
        "llm_model": "gpt-4o-mini",
        "llm_max_retries": 0,
        "sandbox_db": tmp_path / "gw.sqlite3",
    }
    base.update(overrides)
    return Settings(**base)


def test_reasoning_param_compat_and_stream_fallback(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen.append(body)
        if "max_tokens" in body:
            return httpx2.Response(
                400,
                json={
                    "error": {
                        "message": (
                            "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'."
                        )
                    }
                },
            )
        if "temperature" in body:
            return httpx2.Response(
                400,
                json={
                    "error": {"message": "Unsupported value: 'temperature' does not support 0.0."}
                },
            )
        if body.get("stream"):
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(
                    [
                        {"choices": [{"delta": {"content": "<think>分析</think>结论"}}]},
                        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                    ]
                ),
            )
        return httpx2.Response(
            200,
            json={
                "model": "o3-mini",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
        )

    client = OpenAICompatibleClient(
        _settings(tmp_path, llm_model="o3-mini"),
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    assert client.complete([{"role": "user", "content": "hi"}]).content == "ok"
    chunks = list(client.stream_complete([{"role": "user", "content": "hi"}]))
    assert chunks[-1].response is not None
    assert chunks[-1].response.content == "结论"
    assert chunks[-1].response.reasoning_content == "分析"
    assert len(seen) == 4 and "max_completion_tokens" in seen[-1] and "temperature" not in seen[-1]


def test_json_mode_fallback_repair_and_post_validator_return(tmp_path: Path) -> None:
    calls = 0

    def handler(req: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        body = json.loads(req.content.decode("utf-8"))
        if calls == 1:
            return httpx2.Response(
                400, json={"error": {"message": "response_format json_schema not supported"}}
            )
        if calls == 2:
            return httpx2.Response(
                200,
                json={
                    "choices": [
                        {"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}
                    ]
                },
            )
        assert "max_tokens" in body["messages"][-1]["content"]
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"val": 7}'},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    schema = {
        "type": "object",
        "properties": {"val": {"type": "integer"}},
        "required": ["val"],
        "additionalProperties": False,
    }
    client = OpenAICompatibleClient(
        _settings(tmp_path, llm_json_repair_retries=1),
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    out = client.complete_json(
        [{"role": "user", "content": "go"}],
        stage="s",
        json_schema=schema,
        post_validator=lambda d: d["val"] * 2,
    )
    assert out == 14
    assert calls == 3


def test_http_200_error_stream_4xx_and_parallel_tool_collision(tmp_path: Path) -> None:
    c200 = OpenAICompatibleClient(
        _settings(tmp_path),
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(
                lambda _: httpx2.Response(200, json={"error": {"message": "Quota exceeded"}})
            )
        ),
    )
    with pytest.raises(RuntimeError, match="Quota exceeded"):
        c200.complete([{"role": "user", "content": "hi"}])

    c401 = OpenAICompatibleClient(
        _settings(tmp_path),
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(401, text="bad_key_detail"))
        ),
    )
    with pytest.raises(openai.AuthenticationError) as exc_info:
        list(c401.stream_complete([{"role": "user", "content": "hi"}]))
    assert "bad_key_detail" in exc_info.value.response.text

    sse = _sse(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "A",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": '{"k":1}'},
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
                                    "id": "B",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": '{"k":2}'},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ]
    )
    c_coll = OpenAICompatibleClient(
        _settings(tmp_path),
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(
                lambda _: httpx2.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            )
        ),
    )
    tcs = list(c_coll.stream_complete([{"role": "user", "content": "hi"}]))[-1].response.tool_calls  # type: ignore[union-attr]
    assert [(tc.id, tc.arguments) for tc in tcs] == [("A", {"k": 1}), ("B", {"k": 2})]


def test_embedding_key_isolation_and_circuit_breaker(tmp_path: Path) -> None:
    headers: list[str | None] = []

    def handler(req: httpx2.Request) -> httpx2.Response:
        headers.append(req.headers.get("Authorization"))
        return httpx2.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    c_diff = OpenAICompatibleClient(
        _settings(tmp_path, embedding_base_url="http://127.0.0.1:9999/v1", embedding_model="local"),
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    assert c_diff.embed(["hi"]) == [[0.1, 0.2]]
    assert headers[-1] is None

    attempts = 0

    class _DeadEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]] | None:
            nonlocal attempts
            attempts += 1
            raise ConnectionError("refused")

    kb = LocalHybridRetriever(llm_client=_DeadEmbedder(), embedding_error_cooldown_seconds=60.0)
    assert kb.search("冒烟 火灾", roles=["SCENE"], top_k=2)
    assert kb.search("被困人数", roles=["SCENE"], top_k=2)
    assert attempts == 1
