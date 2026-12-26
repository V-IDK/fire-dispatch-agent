"""Cross-cutting span tracer with contextvars tree propagation, JSONL export & OTel bridge.

Zero mandatory third-party dependencies:
- Propagates `trace_id` and `parent_span_id` across sync calls, async coroutines, and
  `asyncio.to_thread` worker threads via Python stdlib `contextvars`.
- Redacts sensitive attribute keys (e.g. API keys, auth headers, passwords) automatically.
- Maintains a bounded thread-safe in-memory ring buffer for live inspection (`/api/traces`).
- Optionally appends finished spans to a JSONL file (`FDA_TRACE_PATH`) and/or bridges to
  OpenTelemetry (`FDA_TRACE_OTEL_ENABLED=true`, optional `[otel]` extra).
"""

from __future__ import annotations

import contextvars
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from fire_dispatch_agent.config import Settings, get_settings

SpanKind = Literal["internal", "server", "llm", "retrieval", "tool", "db"]
SpanStatus = Literal["ok", "error"]

_CURRENT_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "fda_trace_id", default=None
)
_CURRENT_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "fda_span_id", default=None
)
_ACTIVE_TRACER: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar(
    "fda_active_tracer", default=None
)

_SENSITIVE_KEY_TOKENS = ("api_key", "apikey", "authorization", "password", "passwd", "secret")
_ALLOWED_TOKEN_KEYS = frozenset(
    {"input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"}
)
_DEFAULT_MAX_ATTR_CHARS = 500

_BEARER_VALUE_RE = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}")
_API_KEY_VALUE_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_QUERY_SECRET_RE = re.compile(
    r"(?i)\b(api_key|apikey|access_token|refresh_token|password|passwd|secret|token)=([^&\s'\"`]+)"
)
_URL_BASIC_AUTH_RE = re.compile(r"(https?://)([^:/@\s]+):([^@\s]+)@")


def get_current_trace_id() -> str | None:
    """Return the active trace ID in the current sync/async context, if any."""
    return _CURRENT_TRACE_ID.get()


def get_current_span_id() -> str | None:
    """Return the active span ID in the current sync/async context, if any."""
    return _CURRENT_SPAN_ID.get()


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    leaf = lowered.rsplit(".", 1)[-1]
    if leaf in _ALLOWED_TOKEN_KEYS:
        return False
    if any(tok in lowered for tok in _SENSITIVE_KEY_TOKENS):
        return True
    return leaf in {"token", "access_token", "refresh_token", "bearer"}


def _redact_secret_values(text: str) -> str:
    """Scrub bearer tokens, sk- keys, URL basic auth, and secret query params from strings."""
    cleaned = _BEARER_VALUE_RE.sub(r"\1[REDACTED]", text)
    cleaned = _API_KEY_VALUE_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = _QUERY_SECRET_RE.sub(r"\1=[REDACTED]", cleaned)
    cleaned = _URL_BASIC_AUTH_RE.sub(r"\1[REDACTED]@", cleaned)
    return cleaned


def _sanitize_value(value: Any, *, max_chars: int = _DEFAULT_MAX_ATTR_CHARS) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        redacted = _redact_secret_values(value)
        if len(redacted) > max_chars:
            return f"{redacted[:max_chars]}…(len={len(redacted)})"
        return redacted
    if isinstance(value, Path):
        return _redact_secret_values(str(value))
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v, max_chars=max_chars) for v in list(value)[:30]]
    if isinstance(value, dict):
        return {
            str(k): (
                "[REDACTED]"
                if _is_sensitive_key(str(k))
                else _sanitize_value(v, max_chars=max_chars)
            )
            for k, v in list(value.items())[:30]
        }
    text = _redact_secret_values(str(value))
    return text if len(text) <= max_chars else f"{text[:max_chars]}…(len={len(text)})"


def sanitize_attributes(
    attributes: dict[str, Any] | None,
    *,
    max_chars: int = _DEFAULT_MAX_ATTR_CHARS,
) -> dict[str, Any]:
    """Redact sensitive keys and truncate overly long strings for safe span recording."""
    if not attributes:
        return {}
    cleaned: dict[str, Any] = {}
    for raw_k, raw_v in attributes.items():
        key = str(raw_k)
        if _is_sensitive_key(key):
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = _sanitize_value(raw_v, max_chars=max_chars)
    return cleaned


@dataclass(frozen=True)
class SpanEvent:
    name: str
    timestamp: str
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "timestamp": self.timestamp,
            "attributes": dict(self.attributes),
        }


@dataclass(frozen=True)
class SpanRecord:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: SpanKind
    start_time: str
    end_time: str
    duration_ms: float
    status: SpanStatus
    error_type: str | None = None
    error_message: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: tuple[SpanEvent, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "attributes": dict(self.attributes),
            "events": [e.to_dict() for e in self.events],
        }


class SpanExporter(Protocol):
    def export(self, span: SpanRecord) -> None: ...


class InMemoryTraceStore:
    """Thread-safe bounded ring buffer grouping spans by `trace_id` with tree assembly."""

    def __init__(self, *, max_traces: int = 200, max_spans_per_trace: int = 500) -> None:
        self.max_traces = max(1, max_traces)
        self.max_spans_per_trace = max(1, max_spans_per_trace)
        self._lock = threading.RLock()
        self._traces: OrderedDict[str, list[SpanRecord]] = OrderedDict()

    def export(self, span: SpanRecord) -> None:
        with self._lock:
            spans = self._traces.get(span.trace_id)
            if spans is None:
                spans = []
                self._traces[span.trace_id] = spans
            else:
                self._traces.move_to_end(span.trace_id)
            if len(spans) < self.max_spans_per_trace:
                spans.append(span)
            while len(self._traces) > self.max_traces:
                self._traces.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._traces.clear()

    def get_spans(self, trace_id: str) -> list[SpanRecord]:
        with self._lock:
            return list(self._traces.get(trace_id, []))

    def get_trace_tree(self, trace_id: str) -> dict[str, Any] | None:
        spans = self.get_spans(trace_id)
        if not spans:
            return None
        return build_trace_tree(trace_id, spans)

    def list_traces(
        self,
        *,
        limit: int = 50,
        incident_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(reversed(self._traces.items()))

        summaries: list[dict[str, Any]] = []
        for trace_id, spans in items:
            if not spans:
                continue
            tree = build_trace_tree(trace_id, spans)
            summary = tree["summary"]
            if incident_id and summary.get("incident_id") != incident_id:
                continue
            summaries.append(summary)
            if len(summaries) >= limit:
                break
        return summaries


class JsonlSpanExporter:
    """Thread-safe append-only JSONL span exporter for offline post-mortem inspection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self._dir_ready = False

    def export(self, span: SpanRecord) -> None:
        line = json.dumps(span.to_dict(), ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            if not self._dir_ready:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._dir_ready = True
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")


def load_jsonl_spans(path: str | Path) -> list[SpanRecord]:
    """Load persisted `SpanRecord`s from a JSONL trace file, skipping corrupt/partial lines."""
    file_path = Path(path).resolve()
    if not file_path.is_file():
        return []
    records: list[SpanRecord] = []
    for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError:
            continue
        if not isinstance(raw, dict):
            continue
        try:
            events = tuple(
                SpanEvent(
                    name=str(e["name"]),
                    timestamp=str(e["timestamp"]),
                    attributes=dict(e.get("attributes") or {}),
                )
                for e in raw.get("events") or []
                if isinstance(e, dict) and "name" in e and "timestamp" in e
            )
            records.append(
                SpanRecord(
                    trace_id=str(raw["trace_id"]),
                    span_id=str(raw["span_id"]),
                    parent_span_id=raw.get("parent_span_id"),
                    name=str(raw["name"]),
                    kind=raw.get("kind", "internal"),
                    start_time=str(raw["start_time"]),
                    end_time=str(raw["end_time"]),
                    duration_ms=float(raw["duration_ms"]),
                    status=raw.get("status", "ok"),
                    error_type=raw.get("error_type"),
                    error_message=raw.get("error_message"),
                    attributes=dict(raw.get("attributes") or {}),
                    events=events,
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return records


def build_trace_tree(trace_id: str, spans: list[SpanRecord]) -> dict[str, Any]:
    """Assemble flat spans of a trace into a nested parent-child tree + rollup summary."""
    nodes: dict[str, dict[str, Any]] = {}
    for sp in spans:
        node = sp.to_dict()
        node["children"] = []
        nodes[sp.span_id] = node

    roots: list[dict[str, Any]] = []
    for sp in spans:
        node = nodes[sp.span_id]
        parent_id = sp.parent_span_id
        if parent_id and parent_id in nodes:
            nodes[parent_id]["children"].append(node)
        else:
            roots.append(node)

    def _sort_children(node: dict[str, Any]) -> None:
        node["children"].sort(key=lambda c: c["start_time"])
        for child in node["children"]:
            _sort_children(child)

    roots.sort(key=lambda r: r["start_time"])
    for root in roots:
        _sort_children(root)

    root_span = roots[0] if roots else spans[0].to_dict()
    incident_id = next(
        (
            str(sp.attributes["incident_id"])
            for sp in spans
            if sp.attributes.get("incident_id")
        ),
        None,
    )
    llm_spans = [sp for sp in spans if sp.kind == "llm"]
    tool_spans = [sp for sp in spans if sp.kind == "tool"]
    retrieval_spans = [sp for sp in spans if sp.kind == "retrieval"]
    error_count = sum(1 for sp in spans if sp.status == "error")
    total_tokens = sum(int(sp.attributes.get("llm.total_tokens") or 0) for sp in llm_spans)
    input_tokens = sum(int(sp.attributes.get("llm.input_tokens") or 0) for sp in llm_spans)
    output_tokens = sum(int(sp.attributes.get("llm.output_tokens") or 0) for sp in llm_spans)
    reasoning_tokens = sum(int(sp.attributes.get("llm.reasoning_tokens") or 0) for sp in llm_spans)

    start_iso = min(sp.start_time for sp in spans)
    end_iso = max(sp.end_time for sp in spans)
    duration_ms = root_span["duration_ms"]
    if len(roots) > 1:
        try:
            wall_ms = (
                datetime.fromisoformat(end_iso) - datetime.fromisoformat(start_iso)
            ).total_seconds() * 1000.0
            duration_ms = round(max(wall_ms, max(float(r["duration_ms"]) for r in roots)), 2)
        except ValueError:
            duration_ms = max(float(r["duration_ms"]) for r in roots)

    summary = {
        "trace_id": trace_id,
        "root_name": root_span["name"],
        "incident_id": incident_id,
        "start_time": start_iso,
        "end_time": end_iso,
        "duration_ms": duration_ms,
        "status": "error" if error_count > 0 else "ok",
        "span_count": len(spans),
        "llm_call_count": len(llm_spans),
        "tool_call_count": len(tool_spans),
        "retrieval_count": len(retrieval_spans),
        "error_count": error_count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }
    return {"trace_id": trace_id, "summary": summary, "roots": roots}


class OpenTelemetryBridge:
    """Optional zero-lock-in bridge forwarding spans to OpenTelemetry if installed."""

    def __init__(self, *, service_name: str = "fire-dispatch-agent") -> None:
        self.service_name = service_name
        self._otel_tracer: Any = None
        self._status_code_error: Any = None
        try:
            from opentelemetry import trace as otel_trace  # type: ignore[import-not-found]
            from opentelemetry.trace import StatusCode  # type: ignore[import-not-found]

            self._otel_tracer = otel_trace.get_tracer(service_name)
            self._status_code_error = StatusCode.ERROR
        except ImportError:
            self._otel_tracer = None

    @property
    def active(self) -> bool:
        return self._otel_tracer is not None

    @contextmanager
    def start_span(self, name: str, attributes: dict[str, Any]) -> Iterator[Any]:
        if self._otel_tracer is None:
            yield None
            return
        with self._otel_tracer.start_as_current_span(name) as otel_span:
            for k, v in attributes.items():
                if isinstance(v, (str, bool, int, float)):
                    otel_span.set_attribute(k, v)
            yield otel_span

    def start_detached_span(self, name: str, attributes: dict[str, Any]) -> Any:
        """Start an OTel span without attaching ContextVar tokens (safe for async generators)."""
        if self._otel_tracer is None:
            return None
        otel_span = self._otel_tracer.start_span(name)
        for k, v in attributes.items():
            if isinstance(v, (str, bool, int, float)):
                otel_span.set_attribute(k, v)
        return otel_span

    def end_detached_span(self, otel_span: Any) -> None:
        if otel_span is not None:
            otel_span.end()

    def finish_span(self, otel_span: Any, record: SpanRecord, exc: BaseException | None) -> None:
        if otel_span is None:
            return
        for k, v in record.attributes.items():
            if isinstance(v, (str, bool, int, float)):
                otel_span.set_attribute(k, v)
        for ev in record.events:
            otel_span.add_event(
                ev.name,
                attributes={
                    k: v for k, v in ev.attributes.items() if isinstance(v, (str, bool, int, float))
                },
            )
        if exc is not None:
            otel_span.record_exception(exc)
            if self._status_code_error is not None:
                otel_span.set_status(self._status_code_error, str(exc))


class SpanHandle:
    """Mutable handle exposed inside `with tracer.start_span(...) as span:`."""

    def __init__(
        self,
        *,
        trace_id: str | None,
        span_id: str,
        parent_span_id: str | None,
        name: str,
        kind: SpanKind,
        enabled: bool = True,
        capture_content: bool = False,
        initial_attributes: dict[str, Any] | None = None,
    ) -> None:
        self.trace_id: str | None = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.name = name
        self.kind: SpanKind = kind
        self.enabled = enabled
        self.capture_content = capture_content
        self._attributes: dict[str, Any] = (
            sanitize_attributes(initial_attributes) if enabled else {}
        )
        self._events: list[SpanEvent] = []
        self._status: SpanStatus = "ok"
        self._error_type: str | None = None
        self._error_message: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        if _is_sensitive_key(key):
            self._attributes[key] = "[REDACTED]"
        else:
            self._attributes[key] = _sanitize_value(value)

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        if not self.enabled:
            return
        for k, v in attributes.items():
            self.set_attribute(str(k), v)

    def set_content_attribute(self, key: str, value: Any) -> None:
        """Record potentially verbose prompt/query/answer preview only when capture is enabled."""
        if self.enabled and self.capture_content:
            self.set_attribute(key, value)

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        self._events.append(
            SpanEvent(
                name=name,
                timestamp=datetime.now(UTC).isoformat(),
                attributes=sanitize_attributes(attributes),
            )
        )

    def set_status(self, status: SpanStatus, error_message: str | None = None) -> None:
        if not self.enabled:
            return
        self._status = status
        if error_message is not None:
            self._error_message = _sanitize_value(error_message)

    def record_exception(self, exc: BaseException) -> None:
        if not self.enabled:
            return
        self._status = "error"
        self._error_type = type(exc).__name__
        self._error_message = _sanitize_value(str(exc))
        self.add_event(
            "exception",
            {"exception.type": type(exc).__name__, "exception.message": str(exc)},
        )

    def finalize(self, *, start_iso: str, duration_ms: float) -> SpanRecord:
        return SpanRecord(
            trace_id=self.trace_id or "",
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            name=self.name,
            kind=self.kind,
            start_time=start_iso,
            end_time=datetime.now(UTC).isoformat(),
            duration_ms=round(duration_ms, 2),
            status=self._status,
            error_type=self._error_type,
            error_message=self._error_message,
            attributes=dict(self._attributes),
            events=tuple(self._events),
        )


class Tracer:
    """Process-level structured span tracer supporting sync, async, JSONL & optional OTel."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        store: InMemoryTraceStore | None = None,
        exporters: list[SpanExporter] | None = None,
        capture_content: bool = False,
        otel_enabled: bool = False,
    ) -> None:
        self.enabled = enabled
        self.capture_content = capture_content
        self.store = store if store is not None else InMemoryTraceStore()
        self._exporters: list[SpanExporter] = [self.store, *(exporters or [])]
        self.otel_bridge = OpenTelemetryBridge() if otel_enabled else None

    def _begin(
        self,
        name: str,
        *,
        kind: SpanKind,
        attributes: dict[str, Any] | None,
        trace_id: str | None,
    ) -> tuple[
        SpanHandle,
        contextvars.Token[str | None],
        contextvars.Token[str | None],
        str,
        float,
    ]:
        parent_trace = _CURRENT_TRACE_ID.get()
        parent_span = _CURRENT_SPAN_ID.get()
        effective_trace = trace_id or parent_trace or uuid.uuid4().hex
        span_id = uuid.uuid4().hex[:16]
        t_tok = _CURRENT_TRACE_ID.set(effective_trace)
        s_tok = _CURRENT_SPAN_ID.set(span_id)
        handle = SpanHandle(
            trace_id=effective_trace,
            span_id=span_id,
            parent_span_id=parent_span if effective_trace == parent_trace else None,
            name=name,
            kind=kind,
            enabled=self.enabled,
            capture_content=self.capture_content,
            initial_attributes=attributes,
        )
        return handle, t_tok, s_tok, datetime.now(UTC).isoformat(), time.perf_counter()

    def _emit(self, record: SpanRecord) -> None:
        for exporter in self._exporters:
            try:
                exporter.export(record)
            except Exception:  # pragma: no cover - observability must never crash business logic
                continue

    @staticmethod
    def _safe_reset_tokens(
        s_tok: contextvars.Token[str | None],
        t_tok: contextvars.Token[str | None],
    ) -> None:
        """Reset ContextVars safely even when a generator is finalized in another Context."""
        for var, tok in ((_CURRENT_SPAN_ID, s_tok), (_CURRENT_TRACE_ID, t_tok)):
            try:
                var.reset(tok)
            except ValueError:
                continue

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        kind: SpanKind = "internal",
        attributes: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> Iterator[SpanHandle]:
        if not self.enabled:
            noop = SpanHandle(
                trace_id=_CURRENT_TRACE_ID.get(),
                span_id="",
                parent_span_id=None,
                name=name,
                kind=kind,
                enabled=False,
            )
            yield noop
            return

        handle, t_tok, s_tok, start_iso, started = self._begin(
            name, kind=kind, attributes=attributes, trace_id=trace_id
        )
        caught_exc: BaseException | None = None
        otel_span = (
            self.otel_bridge.start_detached_span(name, handle._attributes)
            if self.otel_bridge is not None
            else None
        )
        try:
            yield handle
        except GeneratorExit:
            handle.add_event("generator_closed")
            raise
        except BaseException as exc:
            caught_exc = exc
            handle.record_exception(exc)
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record = handle.finalize(start_iso=start_iso, duration_ms=elapsed_ms)
            if self.otel_bridge is not None:
                try:
                    self.otel_bridge.finish_span(otel_span, record, caught_exc)
                    self.otel_bridge.end_detached_span(otel_span)
                except Exception:  # pragma: no cover
                    pass
            self._safe_reset_tokens(s_tok, t_tok)
            self._emit(record)

    @asynccontextmanager
    async def astart_span(
        self,
        name: str,
        *,
        kind: SpanKind = "internal",
        attributes: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> AsyncIterator[SpanHandle]:
        if not self.enabled:
            noop = SpanHandle(
                trace_id=_CURRENT_TRACE_ID.get(),
                span_id="",
                parent_span_id=None,
                name=name,
                kind=kind,
                enabled=False,
            )
            yield noop
            return

        handle, t_tok, s_tok, start_iso, started = self._begin(
            name, kind=kind, attributes=attributes, trace_id=trace_id
        )
        caught_exc: BaseException | None = None
        otel_span = (
            self.otel_bridge.start_detached_span(name, handle._attributes)
            if self.otel_bridge is not None
            else None
        )
        try:
            yield handle
        except GeneratorExit:
            handle.add_event("generator_closed")
            raise
        except BaseException as exc:
            caught_exc = exc
            handle.record_exception(exc)
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record = handle.finalize(start_iso=start_iso, duration_ms=elapsed_ms)
            if self.otel_bridge is not None:
                try:
                    self.otel_bridge.finish_span(otel_span, record, caught_exc)
                    self.otel_bridge.end_detached_span(otel_span)
                except Exception:  # pragma: no cover
                    pass
            self._safe_reset_tokens(s_tok, t_tok)
            self._emit(record)


_TRACER_LOCK = threading.RLock()
_DEFAULT_TRACER: Tracer | None = None


def build_tracer_from_settings(settings: Settings) -> Tracer:
    """Create a configured `Tracer` instance from `Settings`, hydrating persisted JSONL spans."""
    store = InMemoryTraceStore(max_traces=settings.trace_max_traces)
    exporters: list[SpanExporter] = []
    trace_path = settings.resolved_trace_path
    if trace_path is not None:
        if trace_path.is_file():
            try:
                for rec in load_jsonl_spans(trace_path):
                    store.export(rec)
            except OSError:
                pass
        exporters.append(JsonlSpanExporter(trace_path))
    return Tracer(
        enabled=settings.trace_enabled,
        store=store,
        exporters=exporters,
        capture_content=settings.trace_capture_content,
        otel_enabled=settings.trace_otel_enabled,
    )


@contextmanager
def use_tracer(tracer: Tracer) -> Iterator[Tracer]:
    """Bind a request- or scope-local `Tracer` via `contextvars` without clobbering globals."""
    token = _ACTIVE_TRACER.set(tracer)
    try:
        yield tracer
    finally:
        try:
            _ACTIVE_TRACER.reset(token)
        except ValueError:
            pass


def get_tracer() -> Tracer:
    """Return the active context-scoped or lazily configured default `Tracer`."""
    scoped = _ACTIVE_TRACER.get()
    if scoped is not None:
        return scoped
    global _DEFAULT_TRACER
    with _TRACER_LOCK:
        if _DEFAULT_TRACER is None:
            _DEFAULT_TRACER = build_tracer_from_settings(get_settings())
        return _DEFAULT_TRACER


def configure_tracer(settings: Settings | None = None, *, tracer: Tracer | None = None) -> Tracer:
    """Configure and install the process-wide default `Tracer`."""
    global _DEFAULT_TRACER
    with _TRACER_LOCK:
        if tracer is not None:
            _DEFAULT_TRACER = tracer
        elif settings is not None:
            _DEFAULT_TRACER = build_tracer_from_settings(settings)
        else:
            _DEFAULT_TRACER = Tracer(enabled=True)
        return _DEFAULT_TRACER


def reset_tracer() -> None:
    """Reset the default tracer (useful in tests)."""
    global _DEFAULT_TRACER
    with _TRACER_LOCK:
        _DEFAULT_TRACER = None
