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
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx
from jsonschema import ValidationError

from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.json_utils import StrictValidator, strict_json_loads
from fire_dispatch_agent.llm.ledger import CallLedger
from fire_dispatch_agent.observability import get_tracer

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_SCHEMA_FALLBACK_STATUS_CODES = frozenset({400, 422})
_RETRYABLE_EXCEPTIONS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_SCHEMA_HINT_MARKER = "[FDA_JSON_SCHEMA_HINT]"
_JSON_OBJECT_HINT_MARKER = "[FDA_JSON_OBJECT_HINT]"
_OPENAI_STRICT_DISALLOWED_KEYS = frozenset(
    {
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "format",
        "const",
        "oneOf",
        "not",
        "patternProperties",
        "propertyNames",
        "contains",
        "minProperties",
        "maxProperties",
    }
)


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
        default_factory=lambda: {
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }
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
        post_validator: Callable[[Any], Any] | None = None,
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

    async def acomplete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
        post_validator: Callable[[Any], Any] | None = None,
    ) -> Any: ...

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

    async def aembed(self, texts: list[str]) -> list[list[float]] | None: ...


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
    details = usage.get("completion_tokens_details")
    reasoning_tokens = 0
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        reasoning_tokens = int(details.get("reasoning_tokens") or 0)
    elif usage.get("reasoning_tokens") is not None:
        reasoning_tokens = int(usage.get("reasoning_tokens") or 0)
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def _parse_tool_call_args(raw_args: Any) -> dict[str, Any]:
    """Safely parse provider tool-call arguments into a dict without crashing the ReAct loop."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            extracted = _extract_json_block(text)
            if extracted and extracted != text:
                try:
                    parsed = json.loads(extracted)
                except json.JSONDecodeError:
                    return {"_raw_arguments": raw_args, "_parse_error": str(exc)}
            else:
                return {"_raw_arguments": raw_args, "_parse_error": str(exc)}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {"value": raw_args}


def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCallRequest]:
    tool_calls: list[ToolCallRequest] = []
    for tc in raw_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            fn = {}
        tool_calls.append(
            ToolCallRequest(
                id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                name=str(fn.get("name") or ""),
                arguments=_parse_tool_call_args(fn.get("arguments")),
            )
        )
    return tool_calls


def _is_openai_strict_schema_compatible(schema: Any) -> bool:
    """Return True only when `schema` stays within OpenAI strict `json_schema` subset."""
    if not isinstance(schema, dict):
        return False
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if any(k in node for k in _OPENAI_STRICT_DISALLOWED_KEYS):
                return False
            if node.get("type") == "object":
                props = node.get("properties")
                if not isinstance(props, dict) or node.get("additionalProperties") is not False:
                    return False
                required = node.get("required")
                if not isinstance(required, list) or set(required) != set(props):
                    return False
            for val in node.values():
                if isinstance(val, (dict, list)):
                    stack.append(val)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append(item)
    return True


def _is_schema_specific_400(exc: httpx.HTTPStatusError) -> bool:
    """Distinguish schema-keyword rejection from provider-wide response_format lack of support."""
    body = ""
    try:
        body = (exc.response.text or "").lower()
    except Exception:
        return False
    if "not supported" in body or "unsupported" in body:
        if "response_format" in body or "json_schema" in body or "json_object" in body:
            return False
    return any(
        tok in body
        for tok in (
            "invalid schema",
            "invalid_json_schema",
            "strict",
            "additionalproperties",
            "must contain the word 'json'",
        )
    )


def _merge_leading_system_hint(
    messages: list[dict[str, Any]],
    *,
    marker: str,
    hint: str,
) -> list[dict[str, Any]]:
    """Inject a hint into the leading system message (never appending trailing system turns)."""
    copied = [dict(m) for m in messages]
    if copied and copied[0].get("role") == "system":
        existing = str(copied[0].get("content") or "")
        if marker in existing:
            return copied
        copied[0]["content"] = f"{existing}\n\n{marker}\n{hint}".strip()
        return copied
    copied.insert(0, {"role": "system", "content": f"{marker}\n{hint}"})
    return copied


def _build_schema_hint_messages(
    messages: list[dict[str, Any]],
    json_schema: dict[str, Any] | None,
    *,
    require_json_word: bool = False,
) -> list[dict[str, Any]]:
    """Attach a concise schema/JSON reminder into the leading system message only."""
    if json_schema is not None:
        schema_text = json.dumps(json_schema, ensure_ascii=False, separators=(",", ":"))
        hint = (
            "请严格仅输出一个符合以下 JSON Schema 的合法 JSON 对象，"
            "不要包含任何解释、前后缀文本或多余字段：\n"
            f"{schema_text}"
        )
        return _merge_leading_system_hint(messages, marker=_SCHEMA_HINT_MARKER, hint=hint)
    if require_json_word:
        combined = " ".join(str(m.get("content") or "") for m in messages)
        if "json" not in combined.lower():
            return _merge_leading_system_hint(
                messages,
                marker=_JSON_OBJECT_HINT_MARKER,
                hint="请严格仅输出一个合法的 JSON 对象，不要包含任何解释或多余文本。",
            )
    return [dict(m) for m in messages]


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
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }
        self.done = False
        self.saw_finish_reason = False

    @property
    def is_complete(self) -> bool:
        return self.done or self.saw_finish_reason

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
        if not isinstance(frame, dict):
            return []

        if frame.get("error"):
            err = frame["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise RuntimeError(f"Provider SSE stream error: {msg}")

        if frame.get("model"):
            self.model = str(frame["model"])
        if frame.get("usage"):
            self.usage = _parse_usage(frame["usage"])

        choices = frame.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return []
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            self.saw_finish_reason = True
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            return []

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
            if not isinstance(tc_delta, dict):
                continue
            raw_idx = tc_delta.get("index")
            if raw_idx is not None:
                idx = int(raw_idx)
            elif tc_delta.get("id") or not self.tool_buffers:
                idx = len(self.tool_buffers)
            else:
                idx = max(self.tool_buffers)
            buf = self.tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if tc_delta.get("id"):
                buf["id"] = str(tc_delta["id"])
            fn = tc_delta.get("function") or {}
            if isinstance(fn, dict):
                if fn.get("name"):
                    buf["name"] += str(fn["name"])
                if fn.get("arguments"):
                    buf["arguments"] += str(fn["arguments"])

        return emitted

    def build_response(self, latency_ms: float) -> LLMResponse:
        tool_calls: list[ToolCallRequest] = []
        for idx in sorted(self.tool_buffers):
            buf = self.tool_buffers[idx]
            tool_calls.append(
                ToolCallRequest(
                    id=buf["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=buf["name"],
                    arguments=_parse_tool_call_args(buf["arguments"]),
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
        self._async_http_loop: asyncio.AbstractEventLoop | None = None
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
        with self._lock:
            client = self._async_http if self._owns_async_http else None
            if client is not None:
                self._async_http = None
                self._async_http_loop = None
        if client is not None:
            await client.aclose()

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
        running_loop: asyncio.AbstractEventLoop | None = None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        stale_client: httpx.AsyncClient | None = None
        stale_loop: asyncio.AbstractEventLoop | None = None
        with self._lock:
            if not self._owns_async_http and self._async_http is not None:
                return self._async_http
            if self._async_http is not None and running_loop is not None:
                prev_loop = self._async_http_loop
                if prev_loop is not None and (
                    prev_loop is not running_loop or prev_loop.is_closed()
                ):
                    stale_client = self._async_http
                    stale_loop = prev_loop
                    self._async_http = None
                    self._async_http_loop = None
            if self._async_http is None:
                self._async_http = httpx.AsyncClient(
                    timeout=self.settings.llm_timeout_seconds,
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
                self._async_http_loop = running_loop
            active = self._async_http

        if stale_client is not None and stale_loop is not None:
            if not stale_loop.is_closed() and stale_loop.is_running():
                try:
                    stale_loop.call_soon_threadsafe(asyncio.ensure_future, stale_client.aclose())
                except RuntimeError:
                    pass
        return active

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
        if self.settings.llm_reasoning_effort:
            payload["reasoning_effort"] = self.settings.llm_reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{stage}_output",
                    "strict": _is_openai_strict_schema_compatible(json_schema),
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
        raw_choices = data.get("choices") or []
        valid_choices = [c for c in raw_choices if isinstance(c, dict)]
        choice = valid_choices[0] if valid_choices else {}
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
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
        request_id: str | None = None,
    ) -> tuple[LLMResponse, str, str]:
        effective_req_id = request_id or f"REQ_{uuid.uuid4().hex[:12]}"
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
            request_id=effective_req_id,
            stage=stage,
            metadata=metadata,
            record_ledger=True,
        )
        result = self._parse_chat_completion(data, elapsed_ms=elapsed)
        if record_success:
            self.ledger.append(
                request_id=effective_req_id,
                attempt_id=attempt_id,
                stage=stage,
                model=result.model,
                status="success",
                latency_ms=elapsed,
                schema_valid=None,
                usage=result.usage,
                metadata=metadata,
            )
        return result, effective_req_id, attempt_id

    async def _acomplete_raw(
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
        request_id: str | None = None,
    ) -> tuple[LLMResponse, str, str]:
        effective_req_id = request_id or f"REQ_{uuid.uuid4().hex[:12]}"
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
        data, elapsed = await self._apost_json_with_retry(
            url=url,
            api_key=self.settings.llm_api_key,
            payload=payload,
            request_id=effective_req_id,
            stage=stage,
            metadata=metadata,
            record_ledger=True,
        )
        result = self._parse_chat_completion(data, elapsed_ms=elapsed)
        if record_success:
            self.ledger.append(
                request_id=effective_req_id,
                attempt_id=attempt_id,
                stage=stage,
                model=result.model,
                status="success",
                latency_ms=elapsed,
                schema_valid=None,
                usage=result.usage,
                metadata=metadata,
            )
        return result, effective_req_id, attempt_id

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
                    "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                    "llm.input_tokens": result.usage["input_tokens"],
                    "llm.output_tokens": result.usage["output_tokens"],
                    "llm.reasoning_tokens": result.usage.get("reasoning_tokens", 0),
                    "llm.reasoning_chars": len(result.reasoning_content),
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
                    "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                    "llm.input_tokens": result.usage["input_tokens"],
                    "llm.output_tokens": result.usage["output_tokens"],
                    "llm.reasoning_tokens": result.usage.get("reasoning_tokens", 0),
                    "llm.reasoning_chars": len(result.reasoning_content),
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
        request_id: str,
    ) -> tuple[LLMResponse, str, str, dict[str, Any]]:
        modes = self._json_mode_candidates(has_schema=json_schema is not None)
        last_exc: Exception | None = None
        schema_specific_failure = False
        for idx, mode in enumerate(modes):
            is_fallback = idx > 0 or (json_schema is not None and mode != "json_schema")
            call_messages = (
                _build_schema_hint_messages(
                    messages,
                    json_schema if is_fallback else None,
                    require_json_word=(mode == "json_object"),
                )
                if (is_fallback or mode == "json_object")
                else messages
            )
            call_meta = {**(metadata or {}), "json_mode": mode}
            try:
                resp, req_id, attempt_id = self._complete_raw(
                    call_messages,
                    stage=stage,
                    json_schema=json_schema if mode == "json_schema" else None,
                    json_object=(mode == "json_object"),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    record_success=False,
                    request_id=request_id,
                )
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if (
                    exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES
                    and idx + 1 < len(modes)
                ):
                    if _is_schema_specific_400(exc):
                        schema_specific_failure = True
                    continue
                raise

            if self.settings.llm_json_mode == "auto" and idx > 0 and not schema_specific_failure:
                with self._lock:
                    self._effective_json_mode = mode
            return resp, req_id, attempt_id, call_meta

        if last_exc is not None:  # pragma: no cover - defensive
            raise last_exc
        raise RuntimeError("No JSON response_format candidates available")  # pragma: no cover

    async def _acomplete_with_json_fallback(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        metadata: dict[str, Any] | None,
        request_id: str,
    ) -> tuple[LLMResponse, str, str, dict[str, Any]]:
        modes = self._json_mode_candidates(has_schema=json_schema is not None)
        last_exc: Exception | None = None
        schema_specific_failure = False
        for idx, mode in enumerate(modes):
            is_fallback = idx > 0 or (json_schema is not None and mode != "json_schema")
            call_messages = (
                _build_schema_hint_messages(
                    messages,
                    json_schema if is_fallback else None,
                    require_json_word=(mode == "json_object"),
                )
                if (is_fallback or mode == "json_object")
                else messages
            )
            call_meta = {**(metadata or {}), "json_mode": mode}
            try:
                resp, req_id, attempt_id = await self._acomplete_raw(
                    call_messages,
                    stage=stage,
                    json_schema=json_schema if mode == "json_schema" else None,
                    json_object=(mode == "json_object"),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    record_success=False,
                    request_id=request_id,
                )
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if (
                    exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES
                    and idx + 1 < len(modes)
                ):
                    if _is_schema_specific_400(exc):
                        schema_specific_failure = True
                    continue
                raise

            if self.settings.llm_json_mode == "auto" and idx > 0 and not schema_specific_failure:
                with self._lock:
                    self._effective_json_mode = mode
            return resp, req_id, attempt_id, call_meta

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
        post_validator: Callable[[Any], Any] | None = None,
    ) -> Any:
        validator = StrictValidator(json_schema) if json_schema is not None else None
        work_messages = [dict(m) for m in messages]
        max_repairs = self.settings.llm_json_repair_retries
        logical_request_id = f"REQ_{uuid.uuid4().hex[:12]}"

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
            total_reason = 0
            total_reason_chars = 0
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
                        request_id=logical_request_id,
                    )
                )
                total_in += response.usage["input_tokens"]
                total_out += response.usage["output_tokens"]
                total_reason += response.usage.get("reasoning_tokens", 0)
                total_reason_chars += len(response.reasoning_content)
                total_tok += response.usage["total_tokens"]
                try:
                    parsed = strict_json_loads(_extract_json_block(response.content))
                    if validator is not None:
                        validator.validate(parsed)
                    if post_validator is not None:
                        post_validator(parsed)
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
                            "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                            "llm.json_mode": resolved_meta.get("json_mode"),
                            "llm.schema_valid": True if validator is not None else None,
                            "llm.repair_attempts": repair_idx,
                            "llm.input_tokens": total_in,
                            "llm.output_tokens": total_out,
                            "llm.reasoning_tokens": total_reason,
                            "llm.reasoning_chars": total_reason_chars,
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
                                "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                                "llm.schema_valid": False,
                                "llm.repair_attempts": repair_idx,
                                "llm.input_tokens": total_in,
                                "llm.output_tokens": total_out,
                                "llm.reasoning_tokens": total_reason,
                                "llm.reasoning_chars": total_reason_chars,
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

    async def acomplete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
        post_validator: Callable[[Any], Any] | None = None,
    ) -> Any:
        validator = StrictValidator(json_schema) if json_schema is not None else None
        work_messages = [dict(m) for m in messages]
        max_repairs = self.settings.llm_json_repair_retries
        logical_request_id = f"REQ_{uuid.uuid4().hex[:12]}"

        async with get_tracer().astart_span(
            "llm.acomplete_json",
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
            total_reason = 0
            total_reason_chars = 0
            total_tok = 0
            for repair_idx in range(max_repairs + 1):
                call_meta = dict(metadata or {})
                if repair_idx > 0:
                    call_meta["repair_attempt"] = repair_idx
                response, request_id, attempt_id, resolved_meta = (
                    await self._acomplete_with_json_fallback(
                        work_messages,
                        stage=stage,
                        json_schema=json_schema,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        metadata=call_meta,
                        request_id=logical_request_id,
                    )
                )
                total_in += response.usage["input_tokens"]
                total_out += response.usage["output_tokens"]
                total_reason += response.usage.get("reasoning_tokens", 0)
                total_reason_chars += len(response.reasoning_content)
                total_tok += response.usage["total_tokens"]
                try:
                    parsed = strict_json_loads(_extract_json_block(response.content))
                    if validator is not None:
                        validator.validate(parsed)
                    if post_validator is not None:
                        post_validator(parsed)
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
                            "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                            "llm.json_mode": resolved_meta.get("json_mode"),
                            "llm.schema_valid": True if validator is not None else None,
                            "llm.repair_attempts": repair_idx,
                            "llm.input_tokens": total_in,
                            "llm.output_tokens": total_out,
                            "llm.reasoning_tokens": total_reason,
                            "llm.reasoning_chars": total_reason_chars,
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
                                "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                                "llm.schema_valid": False,
                                "llm.repair_attempts": repair_idx,
                                "llm.input_tokens": total_in,
                                "llm.output_tokens": total_out,
                                "llm.reasoning_tokens": total_reason,
                                "llm.reasoning_chars": total_reason_chars,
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
            retried_without_stream_options = False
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
                            and not retried_without_stream_options
                        ):
                            resp.read()
                            include_usage = False
                            retried_without_stream_options = True
                            span.add_event("stream_options_fallback")
                            continue
                        resp.raise_for_status()
                        if retried_without_stream_options:
                            with self._lock:
                                self._supports_stream_options = False

                        for line in resp.iter_lines():
                            for chunk in assembler.feed_line(line):
                                yielded_any = True
                                yield chunk
                            if assembler.done:
                                break

                    if not assembler.is_complete:
                        raise httpx.RemoteProtocolError(
                            "Incomplete SSE stream: closed before [DONE] or finish_reason"
                        )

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
                            "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                            "llm.attempts": attempt,
                            "llm.input_tokens": final_resp.usage["input_tokens"],
                            "llm.output_tokens": final_resp.usage["output_tokens"],
                            "llm.reasoning_tokens": final_resp.usage.get("reasoning_tokens", 0),
                            "llm.reasoning_chars": len(final_resp.reasoning_content),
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
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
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
            retried_without_stream_options = False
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
                            and not retried_without_stream_options
                        ):
                            await resp.aread()
                            include_usage = False
                            retried_without_stream_options = True
                            span.add_event("stream_options_fallback")
                            continue
                        resp.raise_for_status()
                        if retried_without_stream_options:
                            with self._lock:
                                self._supports_stream_options = False

                        async for line in resp.aiter_lines():
                            for chunk in assembler.feed_line(line):
                                yielded_any = True
                                yield chunk
                            if assembler.done:
                                break

                    if not assembler.is_complete:
                        raise httpx.RemoteProtocolError(
                            "Incomplete SSE stream: closed before [DONE] or finish_reason"
                        )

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
                            "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                            "llm.attempts": attempt,
                            "llm.input_tokens": final_resp.usage["input_tokens"],
                            "llm.output_tokens": final_resp.usage["output_tokens"],
                            "llm.reasoning_tokens": final_resp.usage.get("reasoning_tokens", 0),
                            "llm.reasoning_chars": len(final_resp.reasoning_content),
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
                        metadata={**(metadata or {}), "stream": True, "attempt": attempt},
                    )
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

    async def aembed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.settings.embeddings_enabled or not texts:
            return None
        async with get_tracer().astart_span(
            "llm.aembed",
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
            data, _ = await self._apost_json_with_retry(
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
