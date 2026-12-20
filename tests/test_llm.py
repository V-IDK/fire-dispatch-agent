"""Unit tests for LLM gateway, call ledger, and offline replay client."""

from __future__ import annotations

import json
from pathlib import Path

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
