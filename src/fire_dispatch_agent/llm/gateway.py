"""Provider-agnostic OpenAI-compatible HTTP client (`httpx`) with retries, JSON repair & SSE."""

from __future__ import annotations

import json
import random
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx
from jsonschema import ValidationError

from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.json_utils import StrictValidator, strict_json_loads
from fire_dispatch_agent.observability import get_tracer

_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_FALLBACK_STATUS = frozenset({400, 422})
_RETRYABLE_EXCS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_SCHEMA_HINT_MARKER = "[FDA_JSON_SCHEMA_HINT]"
_JSON_OBJ_HINT_MARKER = "[FDA_JSON_OBJECT_HINT]"
_STRICT_DISALLOWED = frozenset(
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


def empty_usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}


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
    usage: dict[str, int] = field(default_factory=empty_usage)
    model: str = ""
    latency_ms: float = 0.0
    finish_reason: str | None = None


@dataclass(frozen=True)
class StreamChunk:
    event_type: Literal["reasoning", "content", "final"]
    delta: str = ""
    response: LLMResponse | None = None


class LLMClient(Protocol):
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

    def embed(self, texts: list[str]) -> list[list[float]] | None: ...

    def close(self) -> None: ...


def _split_inline_think(text: str) -> tuple[str, str]:
    if "<think>" not in text.lower():
        return "", text
    thoughts = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    return ("\n".join(thoughts), _THINK_RE.sub("", text).strip()) if thoughts else ("", text)


def _parse_json_block(text: str) -> Any:
    """Extract a JSON object/array from raw text, `<think>`-prefixed text, or Markdown fences."""
    _, cleaned = _split_inline_think(text)
    s = cleaned.strip()
    if s.startswith(("{", "[")):
        try:
            return strict_json_loads(s)
        except ValueError:
            pass
    for block in _FENCED_JSON_RE.findall(s):
        if block.strip():
            try:
                return strict_json_loads(block.strip())
            except ValueError:
                continue
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = s.find(open_ch), s.rfind(close_ch)
        if 0 <= start < end:
            try:
                return strict_json_loads(s[start : end + 1].strip())
            except ValueError:
                continue
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(s):
        if ch in "{[":
            try:
                _, end_offset = decoder.raw_decode(s, idx)
                return strict_json_loads(s[idx:end_offset])
            except ValueError:
                continue
    return strict_json_loads(s)


def _check_provider_error(data: Any) -> None:
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"Provider API error: {msg}")


def _detect_param_compat_400(body_text: str, payload: dict[str, Any]) -> tuple[bool, bool]:
    body = (body_text or "").lower()
    need_mct = "max_tokens" in payload and (
        "max_completion_tokens" in body
        or (
            "max_tokens" in body
            and any(t in body for t in ("unsupported", "not supported", "unrecognized"))
        )
    )
    need_no_temp = (
        "temperature" in payload
        and "temperature" in body
        and any(
            t in body
            for t in (
                "unsupported",
                "not supported",
                "does not support",
                "only the default",
                "cannot be modified",
            )
        )
    )
    return need_mct, need_no_temp


def _retry_delay(attempt: int, base: float, response: httpx.Response | None = None) -> float:
    if base <= 0.0:
        return 0.0
    if response is not None and (ra := response.headers.get("Retry-After")):
        try:
            val = float(ra.strip())
            if val >= 0.0:
                return min(30.0, max(base, val))
        except ValueError:
            pass
    return min(30.0, base * (2 ** max(0, attempt - 1)) * random.uniform(0.8, 1.2))


def _parse_usage(raw: dict[str, Any] | None) -> dict[str, int]:
    u = raw or {}
    details = u.get("completion_tokens_details")
    reasoning = (
        int(details.get("reasoning_tokens") or 0)
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None
        else int(u.get("reasoning_tokens") or 0)
    )
    return {
        "input_tokens": int(u.get("prompt_tokens") or 0),
        "output_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": reasoning,
        "total_tokens": int(u.get("total_tokens") or 0),
    }


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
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


def _is_openai_strict_compatible(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if any(k in node for k in _STRICT_DISALLOWED):
                return False
            if node.get("type") == "object":
                props, req = node.get("properties"), node.get("required")
                if (
                    not isinstance(props, dict)
                    or node.get("additionalProperties") is not False
                    or not isinstance(req, list)
                    or set(req) != set(props)
                ):
                    return False
            stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
        elif isinstance(node, list):
            stack.extend(v for v in node if isinstance(v, (dict, list)))
    return True


def _is_schema_specific_400(exc: httpx.HTTPStatusError) -> bool:
    body = (exc.response.text or "").lower()
    if ("not supported" in body or "unsupported" in body) and any(
        t in body for t in ("response_format", "json_schema", "json_object")
    ):
        return False
    return any(
        t in body
        for t in (
            "invalid schema",
            "invalid_json_schema",
            "strict",
            "additionalproperties",
            "must contain the word 'json'",
        )
    )


def _inject_system_hint(
    messages: list[dict[str, Any]], marker: str, hint: str
) -> list[dict[str, Any]]:
    copied = [dict(m) for m in messages]
    if copied and copied[0].get("role") == "system":
        existing = str(copied[0].get("content") or "")
        if marker not in existing:
            copied[0]["content"] = f"{existing}\n\n{marker}\n{hint}".strip()
        return copied
    copied.insert(0, {"role": "system", "content": f"{marker}\n{hint}"})
    return copied


def _format_val_err(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        return f"Schema 字段 {path} 校验失败：{exc.message}"
    return f"JSON 解析失败：{exc}" if isinstance(exc, json.JSONDecodeError) else f"校验失败：{exc}"


class _StreamAssembler:
    """Incrementally assembles OpenAI SSE frames into `StreamChunk`s and final `LLMResponse`."""

    def __init__(self, default_model: str) -> None:
        self.model = default_model
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_buffers: dict[int, dict[str, str]] = {}
        self.usage = empty_usage()
        self.done = False
        self.finish_reason: str | None = None

    @property
    def is_complete(self) -> bool:
        return self.done or self.finish_reason is not None

    def feed_line(self, raw_line: str) -> list[StreamChunk]:
        line = raw_line.strip()
        if not line.startswith("data:"):
            return []
        payload_text = line[5:].strip()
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
        _check_provider_error(frame)
        if frame.get("model"):
            self.model = str(frame["model"])
        if frame.get("usage"):
            self.usage = _parse_usage(frame["usage"])
        choices = frame.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return []
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            self.finish_reason = str(choice["finish_reason"])
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return []

        emitted: list[StreamChunk] = []
        if r_delta := (delta.get("reasoning_content") or delta.get("reasoning") or ""):
            text = str(r_delta)
            self.reasoning_parts.append(text)
            emitted.append(StreamChunk(event_type="reasoning", delta=text))
        if c_delta := (delta.get("content") or ""):
            text = str(c_delta)
            self.content_parts.append(text)
            emitted.append(StreamChunk(event_type="content", delta=text))

        for tc in delta.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            raw_idx, inc_id = tc.get("index"), str(tc.get("id") or "")
            if raw_idx is not None:
                idx = int(raw_idx)
                if (
                    inc_id
                    and idx in self.tool_buffers
                    and self.tool_buffers[idx]["id"]
                    and self.tool_buffers[idx]["id"] != inc_id
                ):
                    idx = max(self.tool_buffers) + 1
            else:
                idx = (
                    len(self.tool_buffers)
                    if (inc_id or not self.tool_buffers)
                    else max(self.tool_buffers)
                )
            buf = self.tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if inc_id:
                buf["id"] = inc_id
            if isinstance(fn := tc.get("function"), dict):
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
                arguments=_parse_tool_args(buf["arguments"]),
            )
            for _, buf in sorted(self.tool_buffers.items())
        ]
        content, reasoning = "".join(self.content_parts), "".join(self.reasoning_parts)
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
    """Pooled synchronous OpenAI-compatible `/chat/completions` & `/embeddings` client."""

    def __init__(self, settings: Settings, *, http_client: httpx.Client | None = None) -> None:
        self.settings = settings
        self._http = http_client
        self._owns_http = http_client is None
        self._lock = threading.RLock()
        self._effective_json_mode: str | None = None
        self._supports_stream_options = True
        self._use_max_completion_tokens = False
        self._omit_temperature = False

    def close(self) -> None:
        with self._lock:
            if self._owns_http and self._http is not None:
                self._http.close()
                self._http = None

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=self.settings.llm_timeout_seconds,
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                )
            return self._http

    @staticmethod
    def _headers(api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_payload(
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
        use_mct: bool | None = None,
        no_temp: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            mct = self._use_max_completion_tokens if use_mct is None else use_mct
            omit_t = self._omit_temperature if no_temp is None else no_temp
        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "max_completion_tokens" if mct else "max_tokens": (
                self.settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
        }
        if not omit_t:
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
                    "strict": _is_openai_strict_compatible(json_schema),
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

    def _post_with_retry(
        self,
        *,
        url: str,
        api_key: str,
        payload: dict[str, Any],
        max_retries: int | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> tuple[dict[str, Any], float]:
        client = self._client()
        max_attempts = 1 + (
            self.settings.llm_max_retries if max_retries is None else max(0, max_retries)
        )
        eff_timeout = self.settings.llm_timeout_seconds if timeout is None else timeout
        headers = self._headers(api_key)
        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            try:
                resp = client.post(url, headers=headers, json=payload, timeout=eff_timeout)
                resp.raise_for_status()
                body = resp.json()
                _check_provider_error(body)
                return body, (time.perf_counter() - started) * 1000.0
            except Exception as exc:
                retryable = attempt < max_attempts and (
                    isinstance(exc, _RETRYABLE_EXCS)
                    or (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code in _RETRYABLE_STATUS
                    )
                )
                if not retryable:
                    raise
                delay = _retry_delay(
                    attempt,
                    self.settings.llm_retry_base_delay,
                    exc.response if isinstance(exc, httpx.HTTPStatusError) else None,
                )
                if delay > 0.0:
                    time.sleep(delay)
        raise AssertionError("unreachable")

    def _complete_raw(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        json_object: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        with self._lock:
            use_mct, no_temp = self._use_max_completion_tokens, self._omit_temperature
        adapted_mct = adapted_temp = False
        for _ in range(3):
            payload = self._build_payload(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
                use_mct=use_mct,
                no_temp=no_temp,
            )
            try:
                data, elapsed = self._post_with_retry(
                    url=f"{self.settings.llm_base_url}/chat/completions",
                    api_key=self.settings.llm_api_key,
                    payload=payload,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in _FALLBACK_STATUS:
                    need_mct, need_no_temp = _detect_param_compat_400(exc.response.text, payload)
                    if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                        if need_mct:
                            use_mct, adapted_mct = True, True
                        if need_no_temp:
                            no_temp, adapted_temp = True, True
                        continue
                raise
            if adapted_mct or adapted_temp:
                with self._lock:
                    self._use_max_completion_tokens |= adapted_mct
                    self._omit_temperature |= adapted_temp
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if not reasoning and content:
                inline_r, content = _split_inline_think(content)
                if inline_r:
                    reasoning = inline_r
            tool_calls = [
                ToolCallRequest(
                    id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str((tc.get("function") or {}).get("name") or ""),
                    arguments=_parse_tool_args((tc.get("function") or {}).get("arguments")),
                )
                for tc in (msg.get("tool_calls") or [])
                if isinstance(tc, dict)
            ]
            raw_fr = choice.get("finish_reason")
            return LLMResponse(
                content=content,
                reasoning_content=reasoning,
                tool_calls=tool_calls,
                usage=_parse_usage(data.get("usage")),
                model=str(data.get("model") or self.settings.llm_model),
                latency_ms=elapsed,
                finish_reason=str(raw_fr) if raw_fr is not None else None,
            )
        raise AssertionError("unreachable")

    def _record_span_usage(
        self,
        span: Any,
        usage: dict[str, int],
        *,
        reasoning_chars: int,
        model: str,
        content: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        attrs: dict[str, Any] = {
            "llm.model": model,
            "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
            "llm.input_tokens": usage["input_tokens"],
            "llm.output_tokens": usage["output_tokens"],
            "llm.reasoning_tokens": usage["reasoning_tokens"],
            "llm.reasoning_chars": reasoning_chars,
            "llm.total_tokens": usage["total_tokens"],
            **(extra or {}),
        }
        span.set_attributes(attrs)
        span.set_content_attribute("llm.response_preview", content)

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
        del metadata
        with get_tracer().start_span(
            "llm.complete",
            kind="llm",
            attributes={
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.has_tools": bool(tools),
                "llm.message_count": len(messages),
            },
        ) as span:
            res = self._complete_raw(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._record_span_usage(
                span,
                res.usage,
                reasoning_chars=len(res.reasoning_content),
                model=res.model,
                content=res.content,
                extra={"llm.tool_call_count": len(res.tool_calls)},
            )
            return res

    def _complete_json_with_fallback(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
    ) -> tuple[LLMResponse, str]:
        cfg_mode = self.settings.llm_json_mode
        if cfg_mode != "auto":
            modes = (
                ["json_object"] if cfg_mode == "json_schema" and json_schema is None else [cfg_mode]
            )
        else:
            base = (
                ["json_schema", "json_object", "none"]
                if json_schema is not None
                else ["json_object", "none"]
            )
            with self._lock:
                cached = self._effective_json_mode
            modes = base[base.index(cached) :] if cached in base else base

        schema_specific = False
        for idx, mode in enumerate(modes):
            needs_hint = json_schema is not None and (
                idx > 0 or mode != "json_schema" or not _is_openai_strict_compatible(json_schema)
            )
            call_msgs = messages
            if needs_hint and json_schema is not None:
                schema_txt = json.dumps(json_schema, ensure_ascii=False, separators=(",", ":"))
                call_msgs = _inject_system_hint(
                    messages,
                    _SCHEMA_HINT_MARKER,
                    "请严格仅输出一个符合以下 JSON Schema 的合法 JSON 对象，"
                    f"不要包含任何解释、前后缀或多余字段：\n{schema_txt}",
                )
            elif (
                mode == "json_object"
                and "json" not in " ".join(str(m.get("content") or "") for m in messages).lower()
            ):
                call_msgs = _inject_system_hint(
                    messages,
                    _JSON_OBJ_HINT_MARKER,
                    "请严格仅输出一个合法的 JSON 对象，不要包含任何解释或多余文本。",
                )
            try:
                resp = self._complete_raw(
                    call_msgs,
                    stage=stage,
                    json_schema=json_schema if mode == "json_schema" else None,
                    json_object=(mode == "json_object"),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in _FALLBACK_STATUS and idx + 1 < len(modes):
                    schema_specific |= _is_schema_specific_400(exc)
                    continue
                raise
            if cfg_mode == "auto" and idx > 0 and not schema_specific:
                with self._lock:
                    self._effective_json_mode = mode
            return resp, mode
        raise AssertionError("unreachable")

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
        """Request structured JSON with mode fallback, schema validation & self-repair."""
        del metadata
        validator = StrictValidator(json_schema) if json_schema is not None else None
        work_msgs = [dict(m) for m in messages]
        max_repairs = self.settings.llm_json_repair_retries
        totals = empty_usage()
        reason_chars = 0

        with get_tracer().start_span(
            "llm.complete_json",
            kind="llm",
            attributes={
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.has_schema": json_schema is not None,
                "llm.message_count": len(messages),
            },
        ) as span:
            for repair_idx in range(max_repairs + 1):
                resp, mode = self._complete_json_with_fallback(
                    work_msgs,
                    stage=stage,
                    json_schema=json_schema,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                for k in totals:
                    totals[k] += resp.usage.get(k, 0)
                reason_chars += len(resp.reasoning_content)
                try:
                    parsed = _parse_json_block(resp.content)
                    if validator is not None:
                        validator.validate(parsed)
                    out = post_validator(parsed) if post_validator is not None else None
                    self._record_span_usage(
                        span,
                        totals,
                        reasoning_chars=reason_chars,
                        model=resp.model,
                        content=resp.content,
                        extra={
                            "llm.json_mode": mode,
                            "llm.schema_valid": True if validator else None,
                            "llm.repair_attempts": repair_idx,
                        },
                    )
                    return parsed if out is None else out
                except (ValueError, ValidationError) as exc:
                    span.add_event(
                        "json_validation_failed",
                        {
                            "repair_attempt": repair_idx,
                            "error_type": type(exc).__name__,
                            "json_mode": mode,
                        },
                    )
                    if repair_idx >= max_repairs:
                        self._record_span_usage(
                            span,
                            totals,
                            reasoning_chars=reason_chars,
                            model=resp.model,
                            content=resp.content,
                            extra={"llm.schema_valid": False, "llm.repair_attempts": repair_idx},
                        )
                        raise
                    trunc = (
                        "（注意：上一次输出达到 max_tokens 上限被截断，"
                        "请精简文本确保 JSON 完整闭合。）"
                        if resp.finish_reason == "length"
                        else ""
                    )
                    work_msgs.append(
                        {
                            "role": "assistant",
                            "content": resp.content if resp.content.strip() else "(空输出)",
                        }
                    )
                    work_msgs.append(
                        {
                            "role": "user",
                            "content": (
                                f"上一次输出的 JSON 未通过校验（{_format_val_err(exc)}）。{trunc}"
                                "请修正错误并仅输出一个严格合法的 JSON，"
                                "不要附加任何解释或多余字符。"
                            ),
                        }
                    )
        raise AssertionError("unreachable")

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
        """Stream OpenAI SSE chat completion chunks with retry & compatibility fallback."""
        del metadata
        client = self._client()
        url = f"{self.settings.llm_base_url}/chat/completions"
        headers = self._headers(self.settings.llm_api_key)
        max_attempts = 1 + self.settings.llm_max_retries
        with self._lock:
            include_usage = self._supports_stream_options
            use_mct, no_temp = self._use_max_completion_tokens, self._omit_temperature
        adapted_mct = adapted_temp = retried_no_opts = False

        with get_tracer().start_span(
            "llm.stream_complete",
            kind="llm",
            attributes={
                "llm.stage": stage,
                "llm.model": self.settings.llm_model,
                "llm.stream": True,
                "llm.has_tools": bool(tools),
                "llm.message_count": len(messages),
            },
        ) as span:
            attempt = 1
            while True:
                payload = self._build_payload(
                    messages,
                    stage=stage,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    include_usage=include_usage,
                    use_mct=use_mct,
                    no_temp=no_temp,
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
                        if resp.status_code in _FALLBACK_STATUS:
                            need_mct, need_no_temp = _detect_param_compat_400(resp.text, payload)
                            if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                                if need_mct:
                                    use_mct, adapted_mct = True, True
                                if need_no_temp:
                                    no_temp, adapted_temp = True, True
                                continue
                            if include_usage and not retried_no_opts:
                                include_usage, retried_no_opts = False, True
                                continue
                        resp.raise_for_status()
                        if retried_no_opts or adapted_mct or adapted_temp:
                            with self._lock:
                                if retried_no_opts:
                                    self._supports_stream_options = False
                                self._use_max_completion_tokens |= adapted_mct
                                self._omit_temperature |= adapted_temp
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
                    final_resp = assembler.build_response((time.perf_counter() - started) * 1000.0)
                    self._record_span_usage(
                        span,
                        final_resp.usage,
                        reasoning_chars=len(final_resp.reasoning_content),
                        model=final_resp.model,
                        content=final_resp.content,
                        extra={
                            "llm.attempts": attempt,
                            "llm.tool_call_count": len(final_resp.tool_calls),
                        },
                    )
                    yield StreamChunk(event_type="final", response=final_resp)
                    return
                except Exception as exc:
                    retryable = (
                        not yielded_any
                        and attempt < max_attempts
                        and (
                            isinstance(exc, _RETRYABLE_EXCS)
                            or (
                                isinstance(exc, httpx.HTTPStatusError)
                                and exc.response.status_code in _RETRYABLE_STATUS
                            )
                        )
                    )
                    if not retryable:
                        raise
                    delay = _retry_delay(
                        attempt,
                        self.settings.llm_retry_base_delay,
                        exc.response if isinstance(exc, httpx.HTTPStatusError) else None,
                    )
                    if delay > 0.0:
                        time.sleep(delay)
                    attempt += 1

    def _embedding_api_key(self) -> str:
        if self.settings.embedding_api_key:
            return self.settings.embedding_api_key
        llm_u, emb_u = (
            httpx.URL(self.settings.llm_base_url),
            httpx.URL(self.settings.embedding_base_url),
        )
        if (llm_u.scheme, llm_u.host, llm_u.port) == (emb_u.scheme, emb_u.host, emb_u.port):
            return self.settings.llm_api_key
        return ""

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.settings.embeddings_enabled or not texts:
            return None
        t = min(15.0, self.settings.llm_timeout_seconds)
        with get_tracer().start_span(
            "llm.embed",
            kind="llm",
            attributes={
                "llm.stage": "embedding",
                "llm.model": self.settings.embedding_model,
                "llm.batch_size": len(texts),
            },
        ) as span:
            data, _ = self._post_with_retry(
                url=f"{self.settings.embedding_base_url}/embeddings",
                api_key=self._embedding_api_key(),
                payload={"model": self.settings.embedding_model, "input": texts},
                max_retries=0,
                timeout=httpx.Timeout(t, connect=min(3.0, t)),
            )
            items = sorted(data.get("data") or [], key=lambda item: item.get("index", 0))
            vectors = [list(map(float, item["embedding"])) for item in items]
            span.set_attribute("llm.vector_count", len(vectors))
            return vectors
