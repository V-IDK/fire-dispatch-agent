"""Provider-agnostic OpenAI-compatible LLM gateway built on the official `openai` SDK."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

import openai
from jsonschema import ValidationError

from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.json_utils import StrictValidator, strict_json_loads
from fire_dispatch_agent.observability import get_tracer

_FALLBACK_STATUS = frozenset({400, 422})
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_SCHEMA_HINT_MARKER = "[FDA_JSON_SCHEMA_HINT]"
_JSON_OBJ_HINT_MARKER = "[FDA_JSON_OBJECT_HINT]"
_STRICT_DISALLOWED = frozenset(
    "minLength maxLength pattern minItems maxItems uniqueItems minimum maximum "
    "exclusiveMinimum exclusiveMaximum multipleOf format const oneOf not "
    "patternProperties propertyNames contains minProperties maxProperties".split()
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


def _split_inline_think(text: str) -> tuple[str, str]:
    if "<think>" not in text.lower():
        return "", text
    thoughts = [m.strip() for m in _THINK_RE.findall(text) if m.strip()]
    return ("\n".join(thoughts), _THINK_RE.sub("", text).strip()) if thoughts else ("", text)


def _reasoning_of(obj: Any) -> str:
    return str(getattr(obj, "reasoning_content", None) or getattr(obj, "reasoning", None) or "")


def _status_error_text(exc: openai.APIStatusError) -> str:
    resp = getattr(exc, "response", None)
    return str(getattr(resp, "text", None) or exc or "").strip()


def _check_model_error(obj: Any) -> None:
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict) and extra.get("error"):
        err = extra["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise RuntimeError(f"Provider API error: {msg}")


def _parse_json_block(text: str) -> Any:
    """Extract JSON from raw text, `<think>`-prefixed text, or Markdown fences."""
    _, cleaned = _split_inline_think(text)
    s = cleaned.strip()
    candidates: list[str] = [s] if s.startswith(("{", "[")) else []
    candidates.extend(b.strip() for b in _FENCED_JSON_RE.findall(s) if b.strip())
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start, end = s.find(open_ch), s.rfind(close_ch)
        if 0 <= start < end:
            candidates.append(s[start : end + 1].strip())
    for cand in candidates:
        try:
            return strict_json_loads(cand)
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


def _detect_param_compat_400(body_text: str, kwargs: dict[str, Any]) -> tuple[bool, bool]:
    body = body_text.lower()
    need_mct = "max_tokens" in kwargs and (
        "max_completion_tokens" in body
        or (
            "max_tokens" in body
            and any(t in body for t in ("unsupported", "not supported", "unrecognized"))
        )
    )
    need_no_temp = (
        "temperature" in kwargs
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


def _parse_usage(usage: Any) -> dict[str, int]:
    if usage is None:
        return empty_usage()
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None)
    if reasoning is None:
        reasoning = getattr(usage, "reasoning_tokens", 0)
    return {
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(reasoning or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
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


def _is_schema_specific_400(exc: openai.APIStatusError) -> bool:
    body = _status_error_text(exc).lower()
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


def _auth_kwargs(api_key: str) -> dict[str, Any]:
    """Explicitly omit `Authorization` when targeting unauthenticated local servers."""
    return {} if api_key else {"extra_headers": {"Authorization": openai.Omit()}}


def _finalize_response(
    *,
    content: str,
    reasoning: str,
    tool_calls: list[ToolCallRequest],
    usage: dict[str, int],
    model: str,
    latency_ms: float,
    finish_reason: str | None,
) -> LLMResponse:
    if not reasoning and content:
        inline_r, content = _split_inline_think(content)
        if inline_r:
            reasoning = inline_r
    return LLMResponse(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
        usage=usage,
        model=model,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
    )


class OpenAICompatibleClient:
    """Pooled synchronous OpenAI-compatible gateway backed by `openai.OpenAI`."""

    def __init__(self, settings: Settings, *, http_client: Any | None = None) -> None:
        self.settings = settings
        self._http_client = http_client
        self._owns_http = http_client is None
        self._chat_sdk: openai.OpenAI | None = None
        self._embed_sdk: openai.OpenAI | None = None
        self._lock = threading.RLock()
        self._effective_json_mode: str | None = None
        self._supports_stream_options = True
        self._use_max_completion_tokens = False
        self._omit_temperature = False

    def close(self) -> None:
        with self._lock:
            for sdk in (self._chat_sdk, self._embed_sdk):
                if self._owns_http and sdk is not None:
                    sdk.close()
            self._chat_sdk = self._embed_sdk = None

    def __enter__(self) -> OpenAICompatibleClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _make_sdk(
        self, *, base_url: str, api_key: str, max_retries: int, timeout: Any
    ) -> openai.OpenAI:
        kwargs: dict[str, Any] = {
            "api_key": api_key or "no-key",
            "base_url": base_url,
            "max_retries": max_retries,
            "timeout": timeout,
        }
        if self._http_client is not None:
            kwargs["http_client"] = self._http_client
        return openai.OpenAI(**kwargs)

    def _chat_client(self) -> openai.OpenAI:
        with self._lock:
            if self._chat_sdk is None:
                self._chat_sdk = self._make_sdk(
                    base_url=self.settings.llm_base_url,
                    api_key=self.settings.llm_api_key,
                    max_retries=self.settings.llm_max_retries,
                    timeout=self.settings.llm_timeout_seconds,
                )
            return self._chat_sdk

    def _embed_client(self, api_key: str) -> openai.OpenAI:
        with self._lock:
            if self._embed_sdk is None:
                t = min(15.0, self.settings.llm_timeout_seconds)
                self._embed_sdk = self._make_sdk(
                    base_url=self.settings.embedding_base_url,
                    api_key=api_key,
                    max_retries=0,
                    timeout=openai.Timeout(t, connect=min(3.0, t)),
                )
            return self._embed_sdk

    def _build_kwargs(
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
        use_mct: bool = False,
        no_temp: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "max_completion_tokens" if use_mct else "max_tokens": (
                self.settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
            **_auth_kwargs(self.settings.llm_api_key),
        }
        if not no_temp:
            kwargs["temperature"] = (
                self.settings.llm_temperature if temperature is None else temperature
            )
        if self.settings.llm_reasoning_effort:
            kwargs["reasoning_effort"] = self.settings.llm_reasoning_effort
        if tools:
            kwargs["tools"], kwargs["tool_choice"] = tools, "auto"
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{stage}_output",
                    "strict": _is_openai_strict_compatible(json_schema),
                    "schema": json_schema,
                },
            }
        elif json_object:
            kwargs["response_format"] = {"type": "json_object"}
        if stream:
            kwargs["stream"] = True
            if include_usage:
                kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def _create_with_compat(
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
    ) -> tuple[Any, float]:
        """Call `chat.completions.create` with 400/422 param & `stream_options` auto-adaptation."""
        sdk = self._chat_client()
        with self._lock:
            use_mct = self._use_max_completion_tokens
            no_temp = self._omit_temperature
            include_usage = stream and self._supports_stream_options
        adapted_mct = adapted_temp = retried_no_opts = False

        for _ in range(4):
            kwargs = self._build_kwargs(
                messages,
                stage=stage,
                tools=tools,
                json_schema=json_schema,
                json_object=json_object,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
                include_usage=include_usage,
                use_mct=use_mct,
                no_temp=no_temp,
            )
            started = time.perf_counter()
            try:
                res = sdk.chat.completions.create(**kwargs)
            except openai.APIStatusError as exc:
                if exc.status_code in _FALLBACK_STATUS:
                    need_mct, need_no_temp = _detect_param_compat_400(
                        _status_error_text(exc), kwargs
                    )
                    if (need_mct and not use_mct) or (need_no_temp and not no_temp):
                        use_mct, adapted_mct = use_mct or need_mct, adapted_mct or need_mct
                        no_temp, adapted_temp = (
                            no_temp or need_no_temp,
                            adapted_temp or need_no_temp,
                        )
                        continue
                    if stream and include_usage and not retried_no_opts:
                        include_usage, retried_no_opts = False, True
                        continue
                raise
            if adapted_mct or adapted_temp or retried_no_opts:
                with self._lock:
                    self._use_max_completion_tokens |= adapted_mct
                    self._omit_temperature |= adapted_temp
                    if retried_no_opts:
                        self._supports_stream_options = False
            return res, started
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
        span.set_attributes(
            {
                "llm.model": model,
                "llm.reasoning_effort": self.settings.llm_reasoning_effort or None,
                "llm.input_tokens": usage["input_tokens"],
                "llm.output_tokens": usage["output_tokens"],
                "llm.reasoning_tokens": usage["reasoning_tokens"],
                "llm.reasoning_chars": reasoning_chars,
                "llm.total_tokens": usage["total_tokens"],
                **(extra or {}),
            }
        )
        span.set_content_attribute("llm.response_preview", content)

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
        raw, started = self._create_with_compat(
            messages,
            stage=stage,
            tools=tools,
            json_schema=json_schema,
            json_object=json_object,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        _check_model_error(raw)
        choice = raw.choices[0] if raw.choices else None
        msg = choice.message if choice is not None else None
        tool_calls = [
            ToolCallRequest(
                id=str(tc.id or f"call_{uuid.uuid4().hex[:8]}"),
                name=str(tc.function.name or ""),
                arguments=_parse_tool_args(tc.function.arguments),
            )
            for tc in ((msg.tool_calls or []) if msg is not None else [])
            if getattr(tc, "function", None) is not None
        ]
        raw_fr = choice.finish_reason if choice is not None else None
        return _finalize_response(
            content=(msg.content or "") if msg is not None else "",
            reasoning=_reasoning_of(msg) if msg is not None else "",
            tool_calls=tool_calls,
            usage=_parse_usage(raw.usage),
            model=str(raw.model or self.settings.llm_model),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            finish_reason=str(raw_fr) if raw_fr is not None else None,
        )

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
    ) -> LLMResponse:
        attrs = {
            "llm.stage": stage,
            "llm.model": self.settings.llm_model,
            "llm.has_tools": bool(tools),
            "llm.message_count": len(messages),
        }
        with get_tracer().start_span("llm.complete", kind="llm", attributes=attrs) as span:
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
            call_msgs = messages
            if json_schema is not None and (
                idx > 0 or mode != "json_schema" or not _is_openai_strict_compatible(json_schema)
            ):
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
            except openai.APIStatusError as exc:
                if exc.status_code in _FALLBACK_STATUS and idx + 1 < len(modes):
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
        post_validator: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Request structured JSON with mode fallback, schema validation & self-repair."""
        validator = StrictValidator(json_schema) if json_schema is not None else None
        work_msgs = [dict(m) for m in messages]
        max_repairs = self.settings.llm_json_repair_retries
        totals, reason_chars = empty_usage(), 0
        attrs = {
            "llm.stage": stage,
            "llm.model": self.settings.llm_model,
            "llm.has_schema": json_schema is not None,
            "llm.message_count": len(messages),
        }
        with get_tracer().start_span("llm.complete_json", kind="llm", attributes=attrs) as span:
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
                    work_msgs.extend(
                        [
                            {
                                "role": "assistant",
                                "content": resp.content if resp.content.strip() else "(空输出)",
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"上一次输出的 JSON 未通过校验（{_format_val_err(exc)}）。"
                                    f"{trunc}请修正错误并仅输出一个严格合法的 JSON，"
                                    "不要附加任何解释或多余字符。"
                                ),
                            },
                        ]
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
    ) -> Iterator[StreamChunk]:
        """Stream OpenAI SSE chat completion chunks via `openai` SDK with compat fallback."""
        attrs = {
            "llm.stage": stage,
            "llm.model": self.settings.llm_model,
            "llm.stream": True,
            "llm.has_tools": bool(tools),
            "llm.message_count": len(messages),
        }
        with get_tracer().start_span("llm.stream_complete", kind="llm", attributes=attrs) as span:
            stream, started = self._create_with_compat(
                messages,
                stage=stage,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            model, usage, finish_reason = self.settings.llm_model, empty_usage(), None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_buffers: dict[int, dict[str, str]] = {}

            with stream:
                for chunk in stream:
                    _check_model_error(chunk)
                    if chunk.model:
                        model = str(chunk.model)
                    if chunk.usage is not None:
                        usage = _parse_usage(chunk.usage)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.finish_reason is not None:
                        finish_reason = str(choice.finish_reason)
                    delta = choice.delta
                    if delta is None:
                        continue
                    if r_delta := _reasoning_of(delta):
                        reasoning_parts.append(r_delta)
                        yield StreamChunk(event_type="reasoning", delta=r_delta)
                    if c_delta := (delta.content or ""):
                        content_parts.append(c_delta)
                        yield StreamChunk(event_type="content", delta=c_delta)
                    for tc in delta.tool_calls or []:
                        raw_idx, inc_id = tc.index, str(tc.id or "")
                        if raw_idx is not None:
                            idx = int(raw_idx)
                            if (
                                inc_id
                                and idx in tool_buffers
                                and tool_buffers[idx]["id"]
                                and tool_buffers[idx]["id"] != inc_id
                            ):
                                idx = max(tool_buffers) + 1
                        else:
                            idx = (
                                len(tool_buffers)
                                if (inc_id or not tool_buffers)
                                else max(tool_buffers)
                            )
                        buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if inc_id:
                            buf["id"] = inc_id
                        if tc.function is not None:
                            if tc.function.name:
                                buf["name"] += str(tc.function.name)
                            if tc.function.arguments:
                                buf["arguments"] += str(tc.function.arguments)

            tool_calls = [
                ToolCallRequest(
                    id=buf["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=buf["name"],
                    arguments=_parse_tool_args(buf["arguments"]),
                )
                for _, buf in sorted(tool_buffers.items())
            ]
            final_resp = _finalize_response(
                content="".join(content_parts),
                reasoning="".join(reasoning_parts),
                tool_calls=tool_calls,
                usage=usage,
                model=model,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                finish_reason=finish_reason,
            )
            self._record_span_usage(
                span,
                final_resp.usage,
                reasoning_chars=len(final_resp.reasoning_content),
                model=final_resp.model,
                content=final_resp.content,
                extra={"llm.tool_call_count": len(final_resp.tool_calls)},
            )
            yield StreamChunk(event_type="final", response=final_resp)

    def _embedding_api_key(self) -> str:
        if self.settings.embedding_api_key:
            return self.settings.embedding_api_key
        llm_u, emb_u = (
            urlsplit(self.settings.llm_base_url),
            urlsplit(self.settings.embedding_base_url),
        )
        return (
            self.settings.llm_api_key
            if (llm_u.scheme, llm_u.hostname, llm_u.port)
            == (emb_u.scheme, emb_u.hostname, emb_u.port)
            else ""
        )

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not self.settings.embeddings_enabled or not texts:
            return None
        api_key = self._embedding_api_key()
        attrs = {
            "llm.stage": "embedding",
            "llm.model": self.settings.embedding_model,
            "llm.batch_size": len(texts),
        }
        with get_tracer().start_span("llm.embed", kind="llm", attributes=attrs) as span:
            resp = self._embed_client(api_key).embeddings.create(
                model=self.settings.embedding_model, input=texts, **_auth_kwargs(api_key)
            )
            _check_model_error(resp)
            items = sorted(resp.data or [], key=lambda item: item.index)
            vectors = [list(map(float, item.embedding)) for item in items]
            span.set_attribute("llm.vector_count", len(vectors))
            return vectors


LLMClient = OpenAICompatibleClient
