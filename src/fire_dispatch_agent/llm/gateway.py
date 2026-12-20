"""Provider-agnostic OpenAI-compatible HTTP client (`httpx`) with structured JSON validation."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from jsonschema import Draft202012Validator

from fire_dispatch_agent.admission.contracts import strict_json_loads
from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.llm.ledger import CallLedger


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    parsed_json: Any = None
    usage: dict[str, int] = field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )
    model: str = ""
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Common interface implemented by both live OpenAI-compatible and offline replay clients."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        json_object: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse: ...

    def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any: ...

    def embed(self, texts: list[str]) -> list[list[float]] | None: ...


def _extract_json_block(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return stripped


class OpenAICompatibleClient:
    """OpenAI-compatible `/chat/completions` and `/embeddings` client built on `httpx`."""

    def __init__(
        self,
        settings: Settings,
        *,
        ledger: CallLedger | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.ledger = ledger or CallLedger()
        self._http = http_client

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        json_object: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        request_id = f"REQ_{uuid.uuid4().hex[:12]}"
        attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": (self.settings.llm_temperature if temperature is None else temperature),
            "max_tokens": self.settings.llm_max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{stage}_output",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        elif json_object:
            payload["response_format"] = {"type": "json_object"}

        url = f"{self.settings.llm_base_url}/chat/completions"
        started = time.perf_counter()
        try:
            if self._http is not None:
                resp = self._http.post(
                    url,
                    headers=self._headers(self.settings.llm_api_key),
                    json=payload,
                    timeout=self.settings.llm_timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = client.post(
                        url,
                        headers=self._headers(self.settings.llm_api_key),
                        json=payload,
                    )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            self.ledger.append(
                request_id=request_id,
                attempt_id=attempt_id,
                stage=stage,
                model=self.settings.llm_model,
                status="failed",
                latency_ms=elapsed,
                schema_valid=None,
                error_type=type(exc).__name__,
                metadata=metadata,
            )
            raise

        elapsed = (time.perf_counter() - started) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": int(raw_usage.get("prompt_tokens") or 0),
            "output_tokens": int(raw_usage.get("completion_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
        }

        tool_calls: list[ToolCallRequest] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            tool_calls.append(
                ToolCallRequest(
                    id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str(fn.get("name") or ""),
                    arguments=parsed_args,
                )
            )

        self.ledger.append(
            request_id=request_id,
            attempt_id=attempt_id,
            stage=stage,
            model=str(data.get("model") or self.settings.llm_model),
            status="success",
            latency_ms=elapsed,
            schema_valid=None,
            usage=usage,
            metadata=metadata,
        )
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            usage=usage,
            model=str(data.get("model") or self.settings.llm_model),
            latency_ms=elapsed,
            raw=data,
        )

    def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        response = self.complete(
            messages,
            stage=stage,
            json_schema=json_schema,
            json_object=(json_schema is None),
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        parsed = strict_json_loads(_extract_json_block(response.content))
        if json_schema is not None:
            Draft202012Validator(json_schema).validate(parsed)
        return parsed

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.settings.embeddings_enabled or not texts:
            return None
        url = f"{self.settings.embedding_base_url}/embeddings"
        payload = {"model": self.settings.embedding_model, "input": texts}
        api_key = self.settings.embedding_api_key or self.settings.llm_api_key
        if self._http is not None:
            resp = self._http.post(
                url,
                headers=self._headers(api_key),
                json=payload,
                timeout=self.settings.llm_timeout_seconds,
            )
        else:
            with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                resp = client.post(url, headers=self._headers(api_key), json=payload)
        resp.raise_for_status()
        data = resp.json()
        items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
        return [list(map(float, item["embedding"])) for item in items]
