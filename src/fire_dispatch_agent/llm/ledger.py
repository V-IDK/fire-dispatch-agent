"""Append-only LLM call attempt ledger for auditability and latency/token accounting."""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fire_dispatch_agent.json_utils import json_dumps_canonical

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}


def _lock_for_path(path: Path | None) -> threading.RLock:
    if path is None:
        return threading.RLock()
    key = str(path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


class CallLedger:
    """Thread-safe bounded JSONL attempt ledger recording every LLM invocation.

    Keeps only the most recent `max_memory_records` entries in RAM while preserving
    exact cumulative counters across the entire ledger file and tolerating corrupt lines.
    """

    def __init__(
        self,
        ledger_path: str | Path | None = None,
        *,
        max_memory_records: int = 1000,
    ) -> None:
        self.ledger_path = Path(ledger_path).resolve() if ledger_path is not None else None
        self.max_memory_records = max(1, max_memory_records)
        self._lock = _lock_for_path(self.ledger_path)
        self._records: deque[dict[str, Any]] = deque(maxlen=self.max_memory_records)
        self._attempt_count = 0
        self._success_count = 0
        self._failure_count = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._reasoning_tokens = 0
        self._total_tokens = 0
        self._corrupt_lines = 0

        if self.ledger_path is not None:
            with self._lock:
                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                if self.ledger_path.is_file():
                    with self.ledger_path.open("r", encoding="utf-8", errors="replace") as stream:
                        for line in stream:
                            stripped = line.strip()
                            if not stripped:
                                continue
                            try:
                                entry = json.loads(stripped)
                            except ValueError:
                                self._corrupt_lines += 1
                                continue
                            if not isinstance(entry, dict):
                                self._corrupt_lines += 1
                                continue
                            self._ingest(entry)

    def _ingest(self, entry: dict[str, Any]) -> None:
        self._records.append(entry)
        self._attempt_count += 1
        if entry.get("status") == "success":
            self._success_count += 1
        else:
            self._failure_count += 1
        usage = entry.get("usage")
        if isinstance(usage, dict):
            self._input_tokens += int(usage.get("input_tokens") or 0)
            self._output_tokens += int(usage.get("output_tokens") or 0)
            self._reasoning_tokens += int(usage.get("reasoning_tokens") or 0)
            self._total_tokens += int(usage.get("total_tokens") or 0)

    def append(
        self,
        *,
        request_id: str,
        attempt_id: str,
        stage: str,
        model: str,
        status: str,
        latency_ms: float,
        schema_valid: bool | None = None,
        usage: dict[str, int] | None = None,
        error_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "ledger_version": "attempt-ledger.v2",
            "request_id": request_id,
            "attempt_id": attempt_id,
            "stage": stage,
            "model": model,
            "status": status,
            "latency_ms": round(latency_ms, 2),
            "schema_valid": schema_valid,
            "usage": usage
            or {
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
            },
            "error_type": error_type,
            "metadata": metadata or {},
            "recorded_at": datetime.now(UTC).isoformat(),
        }
        with self._lock:
            self._ingest(entry)
            if self.ledger_path is not None:
                with self.ledger_path.open("a", encoding="utf-8") as stream:
                    stream.write(json_dumps_canonical(entry) + "\n")
        return entry

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "attempt_count": self._attempt_count,
                "success_count": self._success_count,
                "failure_count": self._failure_count,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "reasoning_tokens": self._reasoning_tokens,
                "total_tokens": self._total_tokens,
                "corrupt_lines_skipped": self._corrupt_lines,
            }
