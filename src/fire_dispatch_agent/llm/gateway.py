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
from fire_dispatch_agent.llm.ledger import CallLedger, empty_usage
from fire_dispatch_agent.observability import get_tracer

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_SCHEMA_FALLBACK_STATUS_CODES = frozenset({400, 422})
_RETRYABLE_EXCEPTIONS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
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
    usage: dict[str, int] = field(default_factory=empty_usage)
    model: str = ""
    latency_ms: float = 0.0
    finish_reason: str | None = None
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


def _split_inline_think(text: str) -> tuple[str, str]:
    """Extract well-formed `<think>...</think>` blocks into `(reasoning, cleaned_content)`."""
    if "<think>" not in text.lower():
        return "", text
    thoughts = [m.strip() for m in _THINK_BLOCK_RE.findall(text) if m.strip()]
    if not thoughts:
        return "", text
    return "\n".join(thoughts), _THINK_BLOCK_RE.sub("", text).strip()


def _parse_json_block(text: str) -> Any:
    """Parse a JSON object/array from raw text, `<think>`-prefixed text, or Markdown fences."""
    _, cleaned = _split_inline_think(text)
    stripped = cleaned.strip()
    if stripped.startswith(("{", "[")):
        try:
            return strict_json_loads(stripped)
        except ValueError:
            pass

    for block in _FENCED_JSON_RE.findall(stripped):
        candidate = block.strip()
        if candidate:
            try:
                return strict_json_loads(candidate)
            except ValueError:
                continue

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = stripped.find(open_ch), stripped.rfind(close_ch)
        if 0 <= start < end:
            try:
                return strict_json_loads(stripped[start : end + 1].strip())
            except ValueError:
                continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch not in "{[":
            continue
        try:
            _, end_offset = decoder.raw_decode(stripped, idx)
            return strict_json_loads(stripped[idx:end_offset])
        except ValueError:
            continue

    return strict_json_loads(stripped)


def _check_provider_error(data: Any) -> None:
    """Raise when a provider returns an HTTP 200 JSON body containing an `error` payload."""
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"Provider API error: {msg}")


def _detect_param_compat_400(body_text: str, payload: dict[str, Any]) -> tuple[bool, bool]:
    """Detect OpenAI reasoning-model 400s for `max_tokens` and unsupported `temperature`."""
    body = (body_text or "").lower()
    need_mct = "max_tokens" in payload and (
        "max_completion_tokens" in body
        or (
            "max_tokens" in body
            and any(tok in body for tok in ("unsupported", "not supported", "unrecognized"))
        )
    )
    need_no_temp = (
        "temperature" in payload
        and "temperature" in body
        and any(
            tok in body
            for tok in (
                "unsupported",
                "not supported",
                "does not support",
                "only the default",
                "cannot be modified",
            )
        )
    )
    return need_mct, need_no_temp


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
            try:
                parsed = _parse_json_block(text)
            except ValueError:
                return {"_raw_arguments": raw_args, "_parse_error": str(exc)}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {"value": raw_args}


def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> list[ToolCallRequest]:
    tool_calls: list[ToolCallRequest] = []
    for tc in raw_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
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
                required = node.get("required")
                if (
                    not isinstance(props, dict)
                    or node.get("additionalProperties") is not False
                    or not isinstance(required, list)
                    or set(required) != set(props)
                ):
                    return False
            stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
        elif isinstance(node, list):
            stack.extend(v for v in node if isinstance(v, (dict, list)))
    return True


def _is_schema_specific_400(exc: httpx.HTTPStatusError) -> bool:
    """Distinguish schema-keyword rejection from provider-wide response_format lack of support."""
    body = (exc.response.text or "").lower()
    if ("not supported" in body or "unsupported" in body) and any(
        tok in body for tok in ("response_format", "json_schema", "json_object")
    ):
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
    messages: list[dict[str, Any]], *, marker: str, hint: str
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
        return _merge_leading_system_hint(
            messages,
            marker=_SCHEMA_HINT_MARKER,
            hint=(
                "请严格仅输出一个符合以下 JSON Schema 的合法 JSON 对象，"
                f"不要包含任何解释、前后缀文本或多余字段：\n{schema_text}"
            ),
        )
    if require_json_word:
        combined = " ".join(str(m.get("content") or "") for m in messages)
        if "json" not in combined.lower():
            return _merge_leading_system_hint(
                messages,
                marker=_JSON_OBJECT_HINT_MARKER,
                hint="请严格仅输出一个合法的 JSON 对象，不要包含任何解释或多余文本。",
            )
    return messages


def _format_validation_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        return f"Schema 字段 {path} 校验失败：{exc.message}"
    if isinstance(exc, json.JSONDecodeError):
        return f"JSON 语法解析失败：{exc}"
    return f"语义与结构校验失败：{exc}"


def _parse_embeddings_response(data: dict[str, Any]) -> list[list[float]]:
    items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
    return [list(map(float, item["embedding"])) for item in items]


class _StreamAssembler:
    """Incrementally parses OpenAI SSE frames into `StreamChunk`s and a final `LLMResponse`."""

    def __init__(self, default_model: str) -> None:
        self.model = default_model
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_buffers: dict[int, dict[str, str]] = {}
        self.usage: dict[str, int] = empty_usage()
        self.done = False
        self.saw_finish_reason = False
        self.finish_reason: str | None = None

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
            self.finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta")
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
            incoming_id = str(tc_delta.get("id") or "")
            if raw_idx is not None:
                idx = int(raw_idx)
                if (
                    incoming_id
                    and idx in self.tool_buffers
                    and self.tool_buffers[idx]["id"]
                    and self.tool_buffers[idx]["id"] != incoming_id
                ):
                    idx = max(self.tool_buffers) + 1
            elif incoming_id or not self.tool_buffers:
                idx = len(self.tool_buffers)
            else:
                idx = max(self.tool_buffers)
            buf = self.tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if incoming_id:
                buf["id"] = incoming_id
            fn = tc_delta.get("function")
            if isinstance(fn, dict):
                if fn.get("name"):
                    buf["name"] += str(fn["name"])
                if fn.get("arguments"):
                    buf["arguments"] += str(fn["arguments"])
        return emitted

    def build_response(self, latency_ms: float) -> LLMResponse:
        tool_calls = [
            ToolCallRequest(
                id=buf["id"] or f"call_{uuid.uuid4().hex[:8]}",
                name=buf["name"],
                arguments=_parse_tool_call_args(buf["arguments"]),
            )
            for _, buf in sorted(self.tool_buffers.items())
        ]
        content = "".join(self.content_parts)
        reasoning = "".join(self.reasoning_parts)
        if not reasoning and content:
            inline_r, content = _split_inline_think(content)
            if inline_r:
                reasoning = inline_r
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            usage=dict(self.usage),
            model=self.model,
            latency_ms=latency_ms,
            finish_reason=self.finish_reason,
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
        self._use_max_completion_tokens: bool = False
        self._omit_temperature: bool = False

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

    def _get_http_client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=self.settings.llm_timeout_seconds,
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
            return self._http

    def _get_async_http_client(self) -> httpx.AsyncClient:
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        stale: tuple[httpx.AsyncClient, asyncio.AbstractEventLoop] | None = None
        with self._lock:
            if not self._owns_async_http and self._async_http is not None:
                return self._async_http
            if (
                self._async_http is not None
                and running_loop is not None
                and self._async_http_loop is not None
                and (self._async_http_loop is not running_loop or self._async_http_loop.is_closed())
            ):
                stale = (self._async_http, self._async_http_loop)
                self._async_http = None
                self._async_http_loop = None
            if self._async_http is None:
                self._async_http = httpx.AsyncClient(
                    timeout=self.settings.llm_timeout_seconds,
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
                self._async_http_loop = running_loop
            active = self._async_http

        if stale is not None:
            stale_client, stale_loop = stale
            if not stale_loop.is_closed() and stale_loop.is_running():
                try:
                    stale_loop.call_soon_threadsafe(
                        lambda c=stale_client: asyncio.create_task(c.aclose())
                    )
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
        use_max_completion_tokens: bool | None = None,
        omit_temperature: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            use_mct = (
                self._use_max_completion_tokens
                if use_max_completion_tokens is None
                else use_max_completion_tokens
            )
            no_temp = self._omit_temperature if omit_temperature is None else omit_temperature
        limit_key = "max_completion_tokens" if use_mct else "max_tokens"
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            limit_key: self.settings.llm_max_tokens if max_tokens is None else max_tokens,
        }
        if not no_temp:
            payload["temperature"] = (
                self.settings.llm_temperature if temperature is None else temperature
            )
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

    def _parse_chat_completion(self, data: dict[str, Any], *, elapsed_ms: float) -> LLMResponse:
        _check_provider_error(data)
        choices = [c for c in (data.get("choices") or []) if isinstance(c, dict)]
        choice = choices[0] if choices else {}
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        if not reasoning and content:
            inline_r, content = _split_inline_think(content)
            if inline_r:
                reasoning = inline_r
        raw_fr = choice.get("finish_reason")
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            usage=_parse_usage(data.get("usage")),
            model=str(data.get("model") or self.settings.llm_model),
            latency_ms=elapsed_ms,
            finish_reason=str(raw_fr) if raw_fr is not None else None,
            raw=data,
        )

    def _set_span_usage(
        self,
        span: Any,
        *,
        usage: dict[str, int],
        reasoning_chars: int,
        model: str | None = None,
        content_preview: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        attrs: dict[str, Any] = {
            "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
            "llm.input_tokens": usage["input_tokens"],
            "llm.output_tokens": usage["output_tokens"],
            "llm.reasoning_tokens": usage.get("reasoning_tokens", 0),
            "llm.reasoning_chars": reasoning_chars,
            "llm.total_tokens": usage["total_tokens"],
        }
        if model is not None:
            attrs["llm.model"] = model
        if extra:
            attrs.update(extra)
        span.set_attributes(attrs)
        if content_preview is not None:
            span.set_content_attribute("llm.response_preview", content_preview)

    def _handle_attempt_failure(
        self,
        exc: Exception,
        *,
        request_id: str,
        attempt_id: str,
        stage: str,
        attempt: int,
        max_attempts: int,
        started: float,
        metadata: dict[str, Any] | None,
        record_ledger: bool,
        allow_retry: bool = True,
    ) -> float | None:
        """Record failure in ledger and return backoff delay if retryable, else None."""
        elapsed = (time.perf_counter() - started) * 1000.0
        if isinstance(exc, httpx.HTTPStatusError):
            error_type = f"HTTPStatusError({exc.response.status_code})"
            can_retry = (
                allow_retry
                and attempt < max_attempts
                and exc.response.status_code in _RETRYABLE_STATUS_CODES
            )
            resp_for_delay: httpx.Response | None = exc.response
        elif isinstance(exc, _RETRYABLE_EXCEPTIONS):
            error_type = type(exc).__name__
            can_retry = allow_retry and attempt < max_attempts
            resp_for_delay = None
        else:
            error_type = type(exc).__name__
            can_retry = False
            resp_for_delay = None

        if record_ledger:
            self.ledger.append(
                request_id=request_id,
                attempt_id=attempt_id,
                stage=stage,
                model=self.settings.llm_model,
                status="failed",
                latency_ms=elapsed,
                schema_valid=None,
                error_type=error_type,
                metadata={**(metadata or {}), "attempt": attempt},
            )
        if can_retry:
            return _compute_retry_delay(attempt, self.settings.llm_retry_base_delay, resp_for_delay)
        return None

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
        max_retries_override: int | None = None,
        timeout_override: float | httpx.Timeout | None = None,
    ) -> tuple[dict[str, Any], float]:
        client = self._get_http_client()
        retries = (
            self.settings.llm_max_retries
            if max_retries_override is None
            else max(0, max_retries_override)
        )
        max_attempts = 1 + retries
        timeout = (
            self.settings.llm_timeout_seconds if timeout_override is None else timeout_override
        )
        headers = self._headers(api_key)
        for attempt in range(1, max_attempts + 1):
            attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
            started = time.perf_counter()
            try:
                response = client.post(url, headers=headers, json=payload, timeout=timeout)
                response.raise_for_status()
                body = response.json()
                _check_provider_error(body)
                return body, (time.perf_counter() - started) * 1000.0
            except Exception as exc:
                delay = self._handle_attempt_failure(
                    exc,
                    request_id=request_id,
                    attempt_id=attempt_id,
                    stage=stage,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    started=started,
                    metadata=metadata,
                    record_ledger=record_ledger,
                )
                if delay is None:
                    raise
                if delay > 0.0:
                    time.sleep(delay)
        raise AssertionError("unreachable")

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
        max_retries_override: int | None = None,
        timeout_override: float | httpx.Timeout | None = None,
    ) -> tuple[dict[str, Any], float]:
        client = self._get_async_http_client()
        retries = (
            self.settings.llm_max_retries
            if max_retries_override is None
            else max(0, max_retries_override)
        )
        max_attempts = 1 + retries
        timeout = (
            self.settings.llm_timeout_seconds if timeout_override is None else timeout_override
        )
        headers = self._headers(api_key)
        for attempt in range(1, max_attempts + 1):
            attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
            started = time.perf_counter()
            try:
                response = await client.post(url, headers=headers, json=payload, timeout=timeout)
                response.raise_for_status()
                body = response.json()
                _check_provider_error(body)
                return body, (time.perf_counter() - started) * 1000.0
            except Exception as exc:
                delay = self._handle_attempt_failure(
                    exc,
                    request_id=request_id,
                    attempt_id=attempt_id,
                    stage=stage,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    started=started,
                    metadata=metadata,
                    record_ledger=record_ledger,
                )
                if delay is None:
                    raise
                if delay > 0.0:
                    await asyncio.sleep(delay)
        raise AssertionError("unreachable")

    def _finish_raw_completion(
        self,
        data: dict[str, Any],
        *,
        elapsed: float,
        request_id: str,
        attempt_id: str,
        stage: str,
        metadata: dict[str, Any] | None,
        record_success: bool,
    ) -> tuple[LLMResponse, str, str]:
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

    def _cache_param_compat(self, *, use_mct: bool, no_temp: bool) -> None:
        if use_mct or no_temp:
            with self._lock:
                if use_mct:
                    self._use_max_completion_tokens = True
                if no_temp:
                    self._omit_temperature = True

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
        req_id = request_id or f"REQ_{uuid.uuid4().hex[:12]}"
        attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
        with self._lock:
            use_mct = self._use_max_completion_tokens
            no_temp = self._omit_temperature
        adapted_mct = False
        adapted_temp = False
        for _ in range(3):
            payload = self._build_chat_payload(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
                use_max_completion_tokens=use_mct,
                omit_temperature=no_temp,
            )
            try:
                data, elapsed = self._post_json_with_retry(
                    url=f"{self.settings.llm_base_url}/chat/completions",
                    api_key=self.settings.llm_api_key,
                    payload=payload,
                    request_id=req_id,
                    stage=stage,
                    metadata=metadata,
                    record_ledger=True,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES:
                    need_mct, need_no_temp = _detect_param_compat_400(exc.response.text, payload)
                    if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                        if need_mct:
                            use_mct, adapted_mct = True, True
                        if need_no_temp:
                            no_temp, adapted_temp = True, True
                        continue
                raise
            self._cache_param_compat(use_mct=adapted_mct, no_temp=adapted_temp)
            return self._finish_raw_completion(
                data,
                elapsed=elapsed,
                request_id=req_id,
                attempt_id=attempt_id,
                stage=stage,
                metadata=metadata,
                record_success=record_success,
            )
        raise AssertionError("unreachable")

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
        req_id = request_id or f"REQ_{uuid.uuid4().hex[:12]}"
        attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
        with self._lock:
            use_mct = self._use_max_completion_tokens
            no_temp = self._omit_temperature
        adapted_mct = False
        adapted_temp = False
        for _ in range(3):
            payload = self._build_chat_payload(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
                use_max_completion_tokens=use_mct,
                omit_temperature=no_temp,
            )
            try:
                data, elapsed = await self._apost_json_with_retry(
                    url=f"{self.settings.llm_base_url}/chat/completions",
                    api_key=self.settings.llm_api_key,
                    payload=payload,
                    request_id=req_id,
                    stage=stage,
                    metadata=metadata,
                    record_ledger=True,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES:
                    need_mct, need_no_temp = _detect_param_compat_400(exc.response.text, payload)
                    if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                        if need_mct:
                            use_mct, adapted_mct = True, True
                        if need_no_temp:
                            no_temp, adapted_temp = True, True
                        continue
                raise
            self._cache_param_compat(use_mct=adapted_mct, no_temp=adapted_temp)
            return self._finish_raw_completion(
                data,
                elapsed=elapsed,
                request_id=req_id,
                attempt_id=attempt_id,
                stage=stage,
                metadata=metadata,
                record_success=record_success,
            )
        raise AssertionError("unreachable")

    def _complete_span_attrs(
        self, stage: str, *, stream: bool, has_tools: bool, message_count: int
    ) -> dict[str, Any]:
        return {
            "llm.mode": "live",
            "llm.stage": stage,
            "llm.model": self.settings.llm_model,
            "llm.stream": stream,
            "llm.has_tools": has_tools,
            "llm.message_count": message_count,
        }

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
            attributes=self._complete_span_attrs(
                stage, stream=False, has_tools=bool(tools), message_count=len(messages)
            ),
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
            self._set_span_usage(
                span,
                usage=result.usage,
                reasoning_chars=len(result.reasoning_content),
                model=result.model,
                content_preview=result.content,
                extra={"llm.tool_call_count": len(result.tool_calls)},
            )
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
            attributes=self._complete_span_attrs(
                stage, stream=False, has_tools=bool(tools), message_count=len(messages)
            ),
        ) as span:
            result, _, _ = await self._acomplete_raw(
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
            self._set_span_usage(
                span,
                usage=result.usage,
                reasoning_chars=len(result.reasoning_content),
                model=result.model,
                content_preview=result.content,
                extra={"llm.tool_call_count": len(result.tool_calls)},
            )
            return result

    def _json_mode_candidates(self, has_schema: bool) -> list[str]:
        configured = self.settings.llm_json_mode
        if configured != "auto":
            return (
                ["json_object"] if configured == "json_schema" and not has_schema else [configured]
            )
        base = ["json_schema", "json_object", "none"] if has_schema else ["json_object", "none"]
        with self._lock:
            cached = self._effective_json_mode
        return base[base.index(cached) :] if cached in base else base

    def _prepare_json_mode_call(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str,
        idx: int,
        json_schema: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, bool, dict[str, Any]]:
        needs_schema_hint = json_schema is not None and (
            idx > 0
            or mode != "json_schema"
            or not _is_openai_strict_schema_compatible(json_schema)
        )
        call_messages = (
            _build_schema_hint_messages(
                messages,
                json_schema if needs_schema_hint else None,
                require_json_word=(mode == "json_object"),
            )
            if (needs_schema_hint or mode == "json_object")
            else messages
        )
        return (
            call_messages,
            json_schema if mode == "json_schema" else None,
            mode == "json_object",
            {**(metadata or {}), "json_mode": mode},
        )

    def _cache_json_mode(self, mode: str, idx: int, schema_specific_failure: bool) -> None:
        if self.settings.llm_json_mode == "auto" and idx > 0 and not schema_specific_failure:
            with self._lock:
                self._effective_json_mode = mode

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
        schema_specific_failure = False
        for idx, mode in enumerate(modes):
            call_msgs, eff_schema, eff_obj, call_meta = self._prepare_json_mode_call(
                messages, mode=mode, idx=idx, json_schema=json_schema, metadata=metadata
            )
            try:
                resp, req_id, attempt_id = self._complete_raw(
                    call_msgs,
                    stage=stage,
                    json_schema=eff_schema,
                    json_object=eff_obj,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    record_success=False,
                    request_id=request_id,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES and idx + 1 < len(
                    modes
                ):
                    schema_specific_failure |= _is_schema_specific_400(exc)
                    continue
                raise
            self._cache_json_mode(mode, idx, schema_specific_failure)
            return resp, req_id, attempt_id, call_meta
        raise AssertionError("unreachable")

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
        schema_specific_failure = False
        for idx, mode in enumerate(modes):
            call_msgs, eff_schema, eff_obj, call_meta = self._prepare_json_mode_call(
                messages, mode=mode, idx=idx, json_schema=json_schema, metadata=metadata
            )
            try:
                resp, req_id, attempt_id = await self._acomplete_raw(
                    call_msgs,
                    stage=stage,
                    json_schema=eff_schema,
                    json_object=eff_obj,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    record_success=False,
                    request_id=request_id,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in _SCHEMA_FALLBACK_STATUS_CODES and idx + 1 < len(
                    modes
                ):
                    schema_specific_failure |= _is_schema_specific_400(exc)
                    continue
                raise
            self._cache_json_mode(mode, idx, schema_specific_failure)
            return resp, req_id, attempt_id, call_meta
        raise AssertionError("unreachable")

    def _validate_json_attempt(
        self,
        *,
        span: Any,
        response: LLMResponse,
        request_id: str,
        attempt_id: str,
        stage: str,
        resolved_meta: dict[str, Any],
        validator: Any,
        post_validator: Callable[[Any], Any] | None,
        repair_idx: int,
        max_repairs: int,
        totals: dict[str, int],
        reason_chars: int,
        work_messages: list[dict[str, Any]],
    ) -> tuple[bool, Any]:
        """Validate a single JSON completion attempt; return `(ok, parsed)` or prepare repair."""
        try:
            parsed = _parse_json_block(response.content)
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
                schema_valid=True if validator is not None else None,
                usage=response.usage,
                metadata=resolved_meta,
            )
            self._set_span_usage(
                span,
                usage=totals,
                reasoning_chars=reason_chars,
                model=response.model,
                content_preview=response.content,
                extra={
                    "llm.json_mode": resolved_meta.get("json_mode"),
                    "llm.schema_valid": True if validator is not None else None,
                    "llm.repair_attempts": repair_idx,
                },
            )
            return True, parsed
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
                self._set_span_usage(
                    span,
                    usage=totals,
                    reasoning_chars=reason_chars,
                    extra={"llm.schema_valid": False, "llm.repair_attempts": repair_idx},
                )
                raise
            err_summary = _format_validation_error(exc)
            asst_content = response.content if response.content.strip() else "(空输出)"
            trunc_hint = (
                "（注意：上一次输出达到 max_tokens 上限被截断，请精简文本确保 JSON 完整闭合。）"
                if response.finish_reason == "length"
                else ""
            )
            work_messages.append({"role": "assistant", "content": asst_content})
            work_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"上一次输出的 JSON 未通过校验（{err_summary}）。{trunc_hint}"
                        "请修正错误并仅输出一个严格合法的 JSON，不要附加任何解释或多余字符。"
                    ),
                }
            )
            return False, None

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
        logical_req_id = f"REQ_{uuid.uuid4().hex[:12]}"
        totals = empty_usage()
        reason_chars = 0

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
            for repair_idx in range(max_repairs + 1):
                call_meta = {
                    **(metadata or {}),
                    **({"repair_attempt": repair_idx} if repair_idx else {}),
                }
                resp, req_id, attempt_id, resolved_meta = self._complete_with_json_fallback(
                    work_messages,
                    stage=stage,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    request_id=logical_req_id,
                )
                for k in totals:
                    totals[k] += resp.usage.get(k, 0)
                reason_chars += len(resp.reasoning_content)
                ok, parsed = self._validate_json_attempt(
                    span=span,
                    response=resp,
                    request_id=req_id,
                    attempt_id=attempt_id,
                    stage=stage,
                    resolved_meta=resolved_meta,
                    validator=validator,
                    post_validator=post_validator,
                    repair_idx=repair_idx,
                    max_repairs=max_repairs,
                    totals=totals,
                    reason_chars=reason_chars,
                    work_messages=work_messages,
                )
                if ok:
                    return parsed
        raise AssertionError("unreachable")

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
        logical_req_id = f"REQ_{uuid.uuid4().hex[:12]}"
        totals = empty_usage()
        reason_chars = 0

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
            for repair_idx in range(max_repairs + 1):
                call_meta = {
                    **(metadata or {}),
                    **({"repair_attempt": repair_idx} if repair_idx else {}),
                }
                resp, req_id, attempt_id, resolved_meta = await self._acomplete_with_json_fallback(
                    work_messages,
                    stage=stage,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    metadata=call_meta,
                    request_id=logical_req_id,
                )
                for k in totals:
                    totals[k] += resp.usage.get(k, 0)
                reason_chars += len(resp.reasoning_content)
                ok, parsed = self._validate_json_attempt(
                    span=span,
                    response=resp,
                    request_id=req_id,
                    attempt_id=attempt_id,
                    stage=stage,
                    resolved_meta=resolved_meta,
                    validator=validator,
                    post_validator=post_validator,
                    repair_idx=repair_idx,
                    max_repairs=max_repairs,
                    totals=totals,
                    reason_chars=reason_chars,
                    work_messages=work_messages,
                )
                if ok:
                    return parsed
        raise AssertionError("unreachable")

    def _finalize_stream(
        self,
        assembler: _StreamAssembler,
        *,
        span: Any,
        request_id: str,
        attempt_id: str,
        stage: str,
        attempt: int,
        started: float,
        metadata: dict[str, Any] | None,
    ) -> StreamChunk:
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
        self._set_span_usage(
            span,
            usage=final_resp.usage,
            reasoning_chars=len(final_resp.reasoning_content),
            model=final_resp.model,
            content_preview=final_resp.content,
            extra={"llm.attempts": attempt, "llm.tool_call_count": len(final_resp.tool_calls)},
        )
        return StreamChunk(event_type="final", response=final_resp)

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
        with self._lock:
            use_mct = self._use_max_completion_tokens
            no_temp = self._omit_temperature
        adapted_mct = False
        adapted_temp = False

        with get_tracer().start_span(
            "llm.stream_complete",
            kind="llm",
            attributes=self._complete_span_attrs(
                stage, stream=True, has_tools=bool(tools), message_count=len(messages)
            ),
        ) as span:
            attempt = 1
            retried_no_opts = False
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
                    use_max_completion_tokens=use_mct,
                    omit_temperature=no_temp,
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
                        if resp.status_code >= 400:
                            resp.read()
                        if resp.status_code in _SCHEMA_FALLBACK_STATUS_CODES:
                            need_mct, need_no_temp = _detect_param_compat_400(resp.text, payload)
                            if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                                if need_mct:
                                    use_mct, adapted_mct = True, True
                                if need_no_temp:
                                    no_temp, adapted_temp = True, True
                                span.add_event("param_compat_fallback")
                                continue
                            if include_usage and not retried_no_opts:
                                include_usage = False
                                retried_no_opts = True
                                span.add_event("stream_options_fallback")
                                continue
                        resp.raise_for_status()
                        if retried_no_opts:
                            with self._lock:
                                self._supports_stream_options = False
                        self._cache_param_compat(use_mct=adapted_mct, no_temp=adapted_temp)
                        for line in resp.iter_lines():
                            for chunk in assembler.feed_line(line):
                                yielded_any = True
                                yield chunk
                            if assembler.done:
                                break
                    yield self._finalize_stream(
                        assembler,
                        span=span,
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        attempt=attempt,
                        started=started,
                        metadata=metadata,
                    )
                    return
                except Exception as exc:
                    delay = self._handle_attempt_failure(
                        exc,
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        started=started,
                        metadata={**(metadata or {}), "stream": True},
                        record_ledger=True,
                        allow_retry=not yielded_any,
                    )
                    if delay is None:
                        raise
                    if delay > 0.0:
                        time.sleep(delay)
                    attempt += 1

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
        with self._lock:
            use_mct = self._use_max_completion_tokens
            no_temp = self._omit_temperature
        adapted_mct = False
        adapted_temp = False

        async with get_tracer().astart_span(
            "llm.astream_complete",
            kind="llm",
            attributes=self._complete_span_attrs(
                stage, stream=True, has_tools=bool(tools), message_count=len(messages)
            ),
        ) as span:
            attempt = 1
            retried_no_opts = False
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
                    use_max_completion_tokens=use_mct,
                    omit_temperature=no_temp,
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
                        if resp.status_code >= 400:
                            await resp.aread()
                        if resp.status_code in _SCHEMA_FALLBACK_STATUS_CODES:
                            need_mct, need_no_temp = _detect_param_compat_400(resp.text, payload)
                            if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                                if need_mct:
                                    use_mct, adapted_mct = True, True
                                if need_no_temp:
                                    no_temp, adapted_temp = True, True
                                span.add_event("param_compat_fallback")
                                continue
                            if include_usage and not retried_no_opts:
                                include_usage = False
                                retried_no_opts = True
                                span.add_event("stream_options_fallback")
                                continue
                        resp.raise_for_status()
                        if retried_no_opts:
                            with self._lock:
                                self._supports_stream_options = False
                        self._cache_param_compat(use_mct=adapted_mct, no_temp=adapted_temp)
                        async for line in resp.aiter_lines():
                            for chunk in assembler.feed_line(line):
                                yielded_any = True
                                yield chunk
                            if assembler.done:
                                break
                    yield self._finalize_stream(
                        assembler,
                        span=span,
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        attempt=attempt,
                        started=started,
                        metadata=metadata,
                    )
                    return
                except Exception as exc:
                    delay = self._handle_attempt_failure(
                        exc,
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        started=started,
                        metadata={**(metadata or {}), "stream": True},
                        record_ledger=True,
                        allow_retry=not yielded_any,
                    )
                    if delay is None:
                        raise
                    if delay > 0.0:
                        await asyncio.sleep(delay)
                    attempt += 1

    def _resolve_embedding_api_key(self) -> str:
        """Use `embedding_api_key`; only fall back to `llm_api_key` on the exact same origin."""
        if self.settings.embedding_api_key:
            return self.settings.embedding_api_key
        llm_url = httpx.URL(self.settings.llm_base_url)
        emb_url = httpx.URL(self.settings.embedding_base_url)
        if (llm_url.scheme, llm_url.host, llm_url.port) == (
            emb_url.scheme,
            emb_url.host,
            emb_url.port,
        ):
            return self.settings.llm_api_key
        return ""

    def _embedding_timeout(self) -> httpx.Timeout:
        t = min(15.0, self.settings.llm_timeout_seconds)
        return httpx.Timeout(t, connect=min(3.0, t))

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
            data, _ = self._post_json_with_retry(
                url=f"{self.settings.embedding_base_url}/embeddings",
                api_key=self._resolve_embedding_api_key(),
                payload={"model": self.settings.embedding_model, "input": texts},
                request_id=f"REQ_{uuid.uuid4().hex[:12]}",
                stage="embedding",
                record_ledger=False,
                max_retries_override=0,
                timeout_override=self._embedding_timeout(),
            )
            vectors = _parse_embeddings_response(data)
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
            data, _ = await self._apost_json_with_retry(
                url=f"{self.settings.embedding_base_url}/embeddings",
                api_key=self._resolve_embedding_api_key(),
                payload={"model": self.settings.embedding_model, "input": texts},
                request_id=f"REQ_{uuid.uuid4().hex[:12]}",
                stage="embedding",
                record_ledger=False,
                max_retries_override=0,
                timeout_override=self._embedding_timeout(),
            )
            vectors = _parse_embeddings_response(data)
            span.set_attribute("llm.vector_count", len(vectors))
            return vectors
