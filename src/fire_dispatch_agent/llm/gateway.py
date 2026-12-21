"""Provider-agnostic OpenAI-compatible HTTP client (`httpx`) with reliability & streaming.

Supports:
- Connection pooling (reused sync `httpx.Client` and async `httpx.AsyncClient`)
- Exponential backoff retries on transient network / timeout / 429 / 5xx errors
- Structured JSON Schema fallback (`json_schema` -> `json_object` -> plain) on 400/422
- Local JSON / Schema validation failure self-repair retries
- True token-level streaming (`stream=True`) for both sync and async callers
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx
from jsonschema import Draft202012Validator, ValidationError

from fire_dispatch_agent.admission.contracts import strict_json_loads
from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.llm.ledger import CallLedger
from fire_dispatch_agent.observability import get_tracer

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_SCHEMA_FALLBACK_STATUS_CODES = frozenset({400, 422})
_RETRYABLE_EXCEPTIONS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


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


@dataclass(frozen=True)
class StreamChunk:
    """Single streamed token/reasoning delta or final assembled `LLMResponse`."""

    event_type: Literal["reasoning", "content", "final"]
    delta: str = ""
    response: LLMResponse | None = None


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

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]: ...

    async def acomplete(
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

    def astream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]: ...

    def embed(self, texts: list[str]) -> list[list[float]] | None: ...


def _extract_json_block(text: str) -> str:
    """Extract a JSON object/array from raw text or Markdown code fences."""
    stripped = text.strip()
    if not stripped:
        return stripped
    if stripped.startswith(("{", "[")):
        try:
            strict_json_loads(stripped)
            return stripped
        except ValueError:
            pass

    fenced = _FENCED_JSON_RE.findall(stripped)
    if fenced:
        for block in fenced:
            candidate = block.strip()
            if candidate.startswith(("{", "[")):
                return candidate
        return fenced[0].strip()

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if 0 <= start < end:
            candidate = stripped[start : end + 1].strip()
            try:
                strict_json_loads(candidate)
                return candidate
            except ValueError:
                continue
    return stripped


def _compute_retry_delay(
    attempt: int,
    base_delay: float,
    response: httpx.Response | None = None,
) -> float:
    """Compute exponential backoff delay (seconds) honoring numeric `Retry-After` headers."""
    if base_delay <= 0.0:
        return 0.0
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                parsed = float(retry_after.strip())
                if parsed >= 0.0:
                    return min(30.0, max(base_delay, parsed))
            except ValueError:
                pass
    raw = base_delay * (2 ** max(0, attempt - 1))
    return min(30.0, raw * random.uniform(0.8, 1.2))


def _is_retryable_status(exc: httpx.HTTPStatusError) -> bool:
    return exc.response.status_code in _RETRYABLE_STATUS_CODES


def _parse_usage(raw_usage: dict[str, Any] | None) -> dict[str, int]:
    usage = raw_usage or {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCallRequest]:
    tool_calls: list[ToolCallRequest] = []
    for tc in raw_calls or []:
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
    return tool_calls


def _build_schema_hint_messages(
    messages: list[dict[str, Any]],
    json_schema: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Attach a concise schema constraint reminder when falling back from native json_schema."""
    copied = [dict(m) for m in messages]
    if json_schema is None:
        return copied
    schema_text = json.dumps(json_schema, ensure_ascii=False, separators=(",", ":"))
    hint = (
        "请严格仅输出一个符合以下 JSON Schema 的合法 JSON 对象，"
        "不要包含任何解释、前后缀文本或多余字段：\n"
        f"{schema_text}"
    )
    copied.append({"role": "system", "content": hint})
    return copied


def _format_validation_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        return f"字段 {path} 校验失败：{exc.message}"
    return f"JSON 解析失败：{exc}"


class _StreamAssembler:
    """Incrementally parses OpenAI SSE frames into `StreamChunk`s and a final `LLMResponse`."""

    def __init__(self, default_model: str) -> None:
        self.model = default_model
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_buffers: dict[int, dict[str, str]] = {}
        self.usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
        self.done = False

    def feed_line(self, raw_line: str) -> list[StreamChunk]:
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            return []
        payload_text = line[len("data:") :].strip()
        if not payload_text:
            return []
        if payload_text == "[DONE]":
            self.done = True
            return []

        try:
            frame = json.loads(payload_text)
        except json.JSONDecodeError:
            return []

        if frame.get("model"):
            self.model = str(frame["model"])
        if frame.get("usage"):
            self.usage = _parse_usage(frame["usage"])

        choices = frame.get("choices") or []
        if not choices:
            return []
        delta = (choices[0] or {}).get("delta") or {}

        emitted: list[StreamChunk] = []
        reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if reasoning_delta:
            text = str(reasoning_delta)
            self.reasoning_parts.append(text)
            emitted.append(StreamChunk(event_type="reasoning", delta=text))

        content_delta = delta.get("content") or ""
        if content_delta:
            text = str(content_delta)
            self.content_parts.append(text)
            emitted.append(StreamChunk(event_type="content", delta=text))

        for tc_delta in delta.get("tool_calls") or []:
            idx = int(tc_delta.get("index", len(self.tool_buffers)))
            buf = self.tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if tc_delta.get("id"):
                buf["id"] = str(tc_delta["id"])
            fn = tc_delta.get("function") or {}
            if fn.get("name"):
                buf["name"] += str(fn["name"])
            if fn.get("arguments"):
                buf["arguments"] += str(fn["arguments"])

        return emitted

    def build_response(self, latency_ms: float) -> LLMResponse:
        tool_calls: list[ToolCallRequest] = []
        for idx in sorted(self.tool_buffers):
            buf = self.tool_buffers[idx]
            raw_args = buf["arguments"].strip() or "{}"
            parsed_args = json.loads(raw_args)
            tool_calls.append(
                ToolCallRequest(
                    id=buf["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=buf["name"],
                    arguments=(
                        parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args}
                    ),
                )
            )
        return LLMResponse(
            content="".join(self.content_parts),
            reasoning_content="".join(self.reasoning_parts),
            tool_calls=tool_calls,
            usage=dict(self.usage),
            model=self.model,
            latency_ms=latency_ms,
        )


class OpenAICompatibleClient:
    """OpenAI-compatible `/chat/completions` and `/embeddings` client built on `httpx`."""

    def __init__(
        self,
        settings: Settings,
        *,
        ledger: CallLedger | None = None,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.ledger = ledger or CallLedger()
        self._http = http_client
        self._owns_http = http_client is None
        self._async_http = async_http_client
        self._owns_async_http = async_http_client is None
        self._lock = threading.RLock()
        self._effective_json_mode: str | None = None
        self._supports_stream_options: bool = True

    def close(self) -> None:
        """Close the managed synchronous connection pool (never closes injected clients)."""
        with self._lock:
            if self._owns_http and self._http is not None:
                self._http.close()
                self._http = None

    async def aclose(self) -> None:
        """Close the managed asynchronous connection pool (never closes injected clients)."""
        if self._owns_async_http and self._async_http is not None:
            await self._async_http.aclose()
            self._async_http = None

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    async def __aenter__(self) -> OpenAICompatibleClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    def _get_http_client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=self.settings.llm_timeout_seconds,
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
            return self._http

    def _get_async_http_client(self) -> httpx.AsyncClient:
        if self._async_http is None:
            self._async_http = httpx.AsyncClient(
                timeout=self.settings.llm_timeout_seconds,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._async_http

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        json_object: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        include_usage: bool = False,
    ) -> dict[str, Any]:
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
        if stream:
            payload["stream"] = True
            if include_usage:
                payload["stream_options"] = {"include_usage": True}
        return payload

    def _parse_chat_completion(
        self,
        data: dict[str, Any],
        *,
        elapsed_ms: float,
    ) -> LLMResponse:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = _parse_usage(data.get("usage"))
        tool_calls = _parse_tool_calls(msg.get("tool_calls"))
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            usage=usage,
            model=str(data.get("model") or self.settings.llm_model),
            latency_ms=elapsed_ms,
            raw=data,
        )

    def _post_json_with_retry(
        self,
        *,
        url: str,
        api_key: str,
        payload: dict[str, Any],
        request_id: str,
        stage: str,
        metadata: dict[str, Any] | None = None,
        record_ledger: bool = True,
    ) -> tuple[dict[str, Any], float]:
        client = self._get_http_client()
        max_attempts = 1 + self.settings.llm_max_retries
        headers = self._headers(api_key)

        for attempt in range(1, max_attempts + 1):
            attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
            started = time.perf_counter()
            response: httpx.Response | None = None
            try:
                response = client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.llm_timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                elapsed = (time.perf_counter() - started) * 1000.0
                return data, elapsed
            except httpx.HTTPStatusError as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                if record_ledger:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=f"HTTPStatusError({exc.response.status_code})",
                        metadata={**(metadata or {}), "attempt": attempt},
                    )
                if attempt < max_attempts and _is_retryable_status(exc):
                    delay = _compute_retry_delay(
                        attempt, self.settings.llm_retry_base_delay, exc.response
                    )
                    if delay > 0.0:
                        time.sleep(delay)
                    continue
                raise
            except _RETRYABLE_EXCEPTIONS as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                if record_ledger:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=type(exc).__name__,
                        metadata={**(metadata or {}), "attempt": attempt},
                    )
                if attempt < max_attempts:
                    delay = _compute_retry_delay(attempt, self.settings.llm_retry_base_delay)
                    if delay > 0.0:
                        time.sleep(delay)
                    continue
                raise
            except Exception as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                if record_ledger:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=type(exc).__name__,
                        metadata={**(metadata or {}), "attempt": attempt},
                    )
                raise

        raise RuntimeError("Unreachable retry exhaustion")  # pragma: no cover

    async def _apost_json_with_retry(
        self,
        *,
        url: str,
        api_key: str,
        payload: dict[str, Any],
        request_id: str,
        stage: str,
        metadata: dict[str, Any] | None = None,
        record_ledger: bool = True,
    ) -> tuple[dict[str, Any], float]:
        client = self._get_async_http_client()
        max_attempts = 1 + self.settings.llm_max_retries
        headers = self._headers(api_key)

        for attempt in range(1, max_attempts + 1):
            attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
            started = time.perf_counter()
            try:
                response = await client.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.llm_timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                elapsed = (time.perf_counter() - started) * 1000.0
                return data, elapsed
            except httpx.HTTPStatusError as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                if record_ledger:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=f"HTTPStatusError({exc.response.status_code})",
                        metadata={**(metadata or {}), "attempt": attempt},
                    )
                if attempt < max_attempts and _is_retryable_status(exc):
                    delay = _compute_retry_delay(
                        attempt, self.settings.llm_retry_base_delay, exc.response
                    )
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                    continue
                raise
            except _RETRYABLE_EXCEPTIONS as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                if record_ledger:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=type(exc).__name__,
                        metadata={**(metadata or {}), "attempt": attempt},
                    )
                if attempt < max_attempts:
                    delay = _compute_retry_delay(attempt, self.settings.llm_retry_base_delay)
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                    continue
                raise
            except Exception as exc:
                elapsed = (time.perf_counter() - started) * 1000.0
                if record_ledger:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=type(exc).__name__,
                        metadata={**(metadata or {}), "attempt": attempt},
                    )
                raise

        raise RuntimeError("Unreachable retry exhaustion")  # pragma: no cover

    def _complete_raw(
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
        record_success: bool = True,
    ) -> tuple[LLMResponse, str, str]:
        request_id = f"REQ_{uuid.uuid4().hex[:12]}"
        attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
        payload = self._build_chat_payload(
            messages,
            stage=stage,
            tools=tools,
            json_schema=json_schema,
            json_object=json_object,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        url = f"{self.settings.llm_base_url}/chat/completions"
        data, elapsed = self._post_json_with_retry(
            url=url,
            api_key=self.settings.llm_api_key,
            payload=payload,
            request_id=request_id,
            stage=stage,
            metadata=metadata,
            record_ledger=True,
        )
        result = self._parse_chat_completion(data, elapsed_ms=elapsed)
        if record_success:
            self.ledger.append(
                request_id=request_id,
                attempt_id=attempt_id,
                stage=stage,
                model=result.model,
                status="success",
                latency_ms=elapsed,
                schema_valid=None,
                usage=result.usage,
                metadata=metadata,
            )
        return result, request_id, attempt_id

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
        with get_tracer().start_span(
            "llm.complete",
            kind="llm",
            attributes={
                "llm.mode": "live",
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.stream": False,
                "llm.has_tools": bool(tools),
                "llm.message_count": len(messages),
            },
        ) as span:
            result, _, _ = self._complete_raw(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
                metadata=metadata,
                record_success=True,
            )
            span.set_attributes(
                {
                    "llm.model": result.model,
                    "llm.input_tokens": result.usage["input_tokens"],
                    "llm.output_tokens": result.usage["output_tokens"],
                    "llm.total_tokens": result.usage["total_tokens"],
                    "llm.tool_call_count": len(result.tool_calls),
                }
            )
            span.set_content_attribute("llm.response_preview", result.content)
            return result

    async def acomplete(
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
        async with get_tracer().astart_span(
            "llm.acomplete",
            kind="llm",
            attributes={
                "llm.mode": "live",
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.stream": False,
                "llm.has_tools": bool(tools),
                "llm.message_count": len(messages),
            },
        ) as span:
            request_id = f"REQ_{uuid.uuid4().hex[:12]}"
            payload = self._build_chat_payload(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            url = f"{self.settings.llm_base_url}/chat/completions"
            data, elapsed = await self._apost_json_with_retry(
                url=url,
                api_key=self.settings.llm_api_key,
                payload=payload,
                request_id=request_id,
                stage=stage,
                metadata=metadata,
                record_ledger=True,
            )
            result = self._parse_chat_completion(data, elapsed_ms=elapsed)
            self.ledger.append(
                request_id=request_id,
                attempt_id=f"ATT_{uuid.uuid4().hex[:12]}",
                stage=stage,
                model=result.model,
                status="success",
                latency_ms=elapsed,
                schema_valid=None,
                usage=result.usage,
                metadata=metadata,
            )
            span.set_attributes(
                {
                    "llm.model": result.model,
                    "llm.input_tokens": result.usage["input_tokens"],
                    "llm.output_tokens": result.usage["output_tokens"],
                    "llm.total_tokens": result.usage["total_tokens"],
                    "llm.tool_call_count": len(result.tool_calls),
                }
            )
            span.set_content_attribute("llm.response_preview", result.content)
            return result

    def _json_mode_candidates(self, has_schema: bool) -> list[str]:
        configured = self.settings.llm_json_mode
        if configured != "auto":
            if configured == "json_schema" and not has_schema:
                return ["json_object"]
            return [configured]

        base = ["json_schema", "json_object", "none"] if has_schema else ["json_object", "none"]
        with self._lock:
            cached = self._effective_json_mode
        if cached in base:
            return base[base.index(cached) :]
        return base

    def _complete_with_json_fallback(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        metadata: dict[str, Any] | None,
    ) -> tuple[LLMResponse, str, str, dict[str, Any]]:
        modes = self._json_mode_candidates(has_schema=json_schema is not None)
        last_exc: Exception | None = None
        for idx, mode in enumerate(modes):
            is_fallback = idx > 0 or (json_schema is not None and mode != "json_schema")
            call_messages = (
                _build_schema_hint_messages(messages, json_schema) if is_fallback else messages
            )
            call_meta = {**(metadata or {}), "json_mode": mode}
            try:
                resp, request_id, attempt_id = self._complete_raw(
                    call_messages,
                    stage=stage,
                    json_schema=json_schema if mode == "json_schema" else None,
                    json_object=(mode == "json_object"),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    record_success=False,
                )
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if (
                    exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES
                    and idx + 1 < len(modes)
                ):
                    continue
                raise

            if self.settings.llm_json_mode == "auto" and idx > 0:
                with self._lock:
                    self._effective_json_mode = mode
            return resp, request_id, attempt_id, call_meta

        if last_exc is not None:  # pragma: no cover - defensive
            raise last_exc
        raise RuntimeError("No JSON response_format candidates available")  # pragma: no cover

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
        validator = Draft202012Validator(json_schema) if json_schema is not None else None
        work_messages = [dict(m) for m in messages]
        max_repairs = self.settings.llm_json_repair_retries

        with get_tracer().start_span(
            "llm.complete_json",
            kind="llm",
            attributes={
                "llm.mode": "live",
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.has_schema": json_schema is not None,
                "llm.message_count": len(messages),
            },
        ) as span:
            total_in = 0
            total_out = 0
            total_tok = 0
            for repair_idx in range(max_repairs + 1):
                call_meta = dict(metadata or {})
                if repair_idx > 0:
                    call_meta["repair_attempt"] = repair_idx
                response, request_id, attempt_id, resolved_meta = (
                    self._complete_with_json_fallback(
                        work_messages,
                        stage=stage,
                        json_schema=json_schema,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        metadata=call_meta,
                    )
                )
                total_in += response.usage["input_tokens"]
                total_out += response.usage["output_tokens"]
                total_tok += response.usage["total_tokens"]
                try:
                    parsed = strict_json_loads(_extract_json_block(response.content))
                    if validator is not None:
                        validator.validate(parsed)
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=response.model,
                        status="success",
                        latency_ms=response.latency_ms,
                        schema_valid=(True if validator is not None else None),
                        usage=response.usage,
                        metadata=resolved_meta,
                    )
                    span.set_attributes(
                        {
                            "llm.model": response.model,
                            "llm.json_mode": resolved_meta.get("json_mode"),
                            "llm.schema_valid": True if validator is not None else None,
                            "llm.repair_attempts": repair_idx,
                            "llm.input_tokens": total_in,
                            "llm.output_tokens": total_out,
                            "llm.total_tokens": total_tok,
                        }
                    )
                    span.set_content_attribute("llm.response_preview", response.content)
                    return parsed
                except (ValueError, ValidationError) as exc:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=response.model,
                        status="schema_failed",
                        latency_ms=response.latency_ms,
                        schema_valid=False,
                        usage=response.usage,
                        error_type=type(exc).__name__,
                        metadata=resolved_meta,
                    )
                    span.add_event(
                        "json_validation_failed",
                        {
                            "repair_attempt": repair_idx,
                            "error_type": type(exc).__name__,
                            "json_mode": resolved_meta.get("json_mode"),
                        },
                    )
                    if repair_idx >= max_repairs:
                        span.set_attributes(
                            {
                                "llm.schema_valid": False,
                                "llm.repair_attempts": repair_idx,
                                "llm.input_tokens": total_in,
                                "llm.output_tokens": total_out,
                                "llm.total_tokens": total_tok,
                            }
                        )
                        raise
                    err_summary = _format_validation_error(exc)
                    work_messages.append({"role": "assistant", "content": response.content})
                    work_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"上一次输出的 JSON 未通过校验（{err_summary}）。"
                                "请修正错误并仅输出一个严格合法的 JSON，"
                                "不要附加任何解释或多余字符。"
                            ),
                        }
                    )

            raise RuntimeError("Unreachable JSON repair exhaustion")  # pragma: no cover

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream OpenAI SSE chat completion chunks with connection-phase retry & fallback."""
        client = self._get_http_client()
        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = self._headers(self.settings.llm_api_key)
        request_id = f"REQ_{uuid.uuid4().hex[:12]}"
        max_attempts = 1 + self.settings.llm_max_retries
        include_usage = self._supports_stream_options

        with get_tracer().start_span(
            "llm.stream_complete",
            kind="llm",
            attributes={
                "llm.mode": "live",
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.stream": True,
                "llm.has_tools": bool(tools),
                "llm.message_count": len(messages),
            },
        ) as span:
            attempt = 1
            while True:
                attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
                payload = self._build_chat_payload(
                    messages,
                    stage=stage,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    include_usage=include_usage,
                )
                started = time.perf_counter()
                yielded_any = False
                assembler = _StreamAssembler(self.settings.llm_model)

                try:
                    with client.stream(
                        "POST",
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.settings.llm_timeout_seconds,
                    ) as resp:
                        if (
                            resp.status_code in _SCHEMA_FALLBACK_STATUS_CODES
                            and include_usage
                        ):
                            resp.read()
                            include_usage = False
                            with self._lock:
                                self._supports_stream_options = False
                            span.add_event("stream_options_fallback")
                            continue
                        resp.raise_for_status()

                        for line in resp.iter_lines():
                            for chunk in assembler.feed_line(line):
                                yielded_any = True
                                yield chunk
                            if assembler.done:
                                break

                    elapsed = (time.perf_counter() - started) * 1000.0
                    final_resp = assembler.build_response(latency_ms=elapsed)
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=final_resp.model,
                        status="success",
                        latency_ms=elapsed,
                        schema_valid=None,
                        usage=final_resp.usage,
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
                    span.set_attributes(
                        {
                            "llm.model": final_resp.model,
                            "llm.attempts": attempt,
                            "llm.input_tokens": final_resp.usage["input_tokens"],
                            "llm.output_tokens": final_resp.usage["output_tokens"],
                            "llm.total_tokens": final_resp.usage["total_tokens"],
                            "llm.tool_call_count": len(final_resp.tool_calls),
                        }
                    )
                    span.set_content_attribute("llm.response_preview", final_resp.content)
                    yield StreamChunk(event_type="final", response=final_resp)
                    return
                except httpx.HTTPStatusError as exc:
                    elapsed = (time.perf_counter() - started) * 1000.0
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=f"HTTPStatusError({exc.response.status_code})",
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
                    if not yielded_any and attempt < max_attempts and _is_retryable_status(exc):
                        delay = _compute_retry_delay(
                            attempt, self.settings.llm_retry_base_delay, exc.response
                        )
                        if delay > 0.0:
                            time.sleep(delay)
                        attempt += 1
                        continue
                    raise
                except _RETRYABLE_EXCEPTIONS as exc:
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
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
                    if not yielded_any and attempt < max_attempts:
                        delay = _compute_retry_delay(attempt, self.settings.llm_retry_base_delay)
                        if delay > 0.0:
                            time.sleep(delay)
                        attempt += 1
                        continue
                    raise

    async def astream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Async non-blocking OpenAI SSE chat completion stream with retry & fallback."""
        client = self._get_async_http_client()
        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = self._headers(self.settings.llm_api_key)
        request_id = f"REQ_{uuid.uuid4().hex[:12]}"
        max_attempts = 1 + self.settings.llm_max_retries
        include_usage = self._supports_stream_options

        async with get_tracer().astart_span(
            "llm.astream_complete",
            kind="llm",
            attributes={
                "llm.mode": "live",
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.stream": True,
                "llm.has_tools": bool(tools),
                "llm.message_count": len(messages),
            },
        ) as span:
            attempt = 1
            while True:
                attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
                payload = self._build_chat_payload(
                    messages,
                    stage=stage,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    include_usage=include_usage,
                )
                started = time.perf_counter()
                yielded_any = False
                assembler = _StreamAssembler(self.settings.llm_model)

                try:
                    async with client.stream(
                        "POST",
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.settings.llm_timeout_seconds,
                    ) as resp:
                        if (
                            resp.status_code in _SCHEMA_FALLBACK_STATUS_CODES
                            and include_usage
                        ):
                            await resp.aread()
                            include_usage = False
                            with self._lock:
                                self._supports_stream_options = False
                            span.add_event("stream_options_fallback")
                            continue
                        resp.raise_for_status()

                        async for line in resp.aiter_lines():
                            for chunk in assembler.feed_line(line):
                                yielded_any = True
                                yield chunk
                            if assembler.done:
                                break

                    elapsed = (time.perf_counter() - started) * 1000.0
                    final_resp = assembler.build_response(latency_ms=elapsed)
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=final_resp.model,
                        status="success",
                        latency_ms=elapsed,
                        schema_valid=None,
                        usage=final_resp.usage,
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
                    span.set_attributes(
                        {
                            "llm.model": final_resp.model,
                            "llm.attempts": attempt,
                            "llm.input_tokens": final_resp.usage["input_tokens"],
                            "llm.output_tokens": final_resp.usage["output_tokens"],
                            "llm.total_tokens": final_resp.usage["total_tokens"],
                            "llm.tool_call_count": len(final_resp.tool_calls),
                        }
                    )
                    span.set_content_attribute("llm.response_preview", final_resp.content)
                    yield StreamChunk(event_type="final", response=final_resp)
                    return
                except httpx.HTTPStatusError as exc:
                    elapsed = (time.perf_counter() - started) * 1000.0
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.settings.llm_model,
                        status="failed",
                        latency_ms=elapsed,
                        schema_valid=None,
                        error_type=f"HTTPStatusError({exc.response.status_code})",
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
                    if not yielded_any and attempt < max_attempts and _is_retryable_status(exc):
                        delay = _compute_retry_delay(
                            attempt, self.settings.llm_retry_base_delay, exc.response
                        )
                        if delay > 0.0:
                            await asyncio.sleep(delay)
                        attempt += 1
                        continue
                    raise
                except _RETRYABLE_EXCEPTIONS as exc:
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
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
                    if not yielded_any and attempt < max_attempts:
                        delay = _compute_retry_delay(attempt, self.settings.llm_retry_base_delay)
                        if delay > 0.0:
                            await asyncio.sleep(delay)
                        attempt += 1
                        continue
                    raise

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.settings.embeddings_enabled or not texts:
            return None
        with get_tracer().start_span(
            "llm.embed",
            kind="llm",
            attributes={
                "llm.mode": "live",
                "llm.stage": "embedding",
                "llm.model": self.settings.embedding_model,
                "llm.batch_size": len(texts),
            },
        ) as span:
            url = f"{self.settings.embedding_base_url}/embeddings"
            payload = {"model": self.settings.embedding_model, "input": texts}
            api_key = self.settings.embedding_api_key or self.settings.llm_api_key
            request_id = f"REQ_{uuid.uuid4().hex[:12]}"
            data, _ = self._post_json_with_retry(
                url=url,
                api_key=api_key,
                payload=payload,
                request_id=request_id,
                stage="embedding",
                record_ledger=False,
            )
            items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
            vectors = [list(map(float, item["embedding"])) for item in items]
            span.set_attribute("llm.vector_count", len(vectors))
            return vectors
