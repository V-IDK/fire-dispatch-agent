"""Append-only LLM call attempt ledger for auditability and latency/token accounting."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fire_dispatch_agent.admission.contracts import json_dumps_canonical


class CallLedger:
    """Thread-safe JSONL attempt ledger recording every LLM invocation (including failures)."""

    def __init__(self, ledger_path: str | Path | None = None) -> None:
        self.ledger_path = Path(ledger_path).resolve() if ledger_path is not None else None
        self._lock = threading.RLock()
        self._records: list[dict[str, Any]] = []
        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            if self.ledger_path.is_file():
                for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        self._records.append(json.loads(line))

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
            "usage": usage or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "error_type": error_type,
            "metadata": metadata or {},
            "recorded_at": datetime.now(UTC).isoformat(),
        }
        with self._lock:
            self._records.append(entry)
            if self.ledger_path is not None:
                with self.ledger_path.open("a", encoding="utf-8") as stream:
                    stream.write(json_dumps_canonical(entry) + "\n")
        return entry

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def summary(self) -> dict[str, Any]:
        rows = self.records()
        total_in = sum((r.get("usage") or {}).get("input_tokens", 0) for r in rows)
        total_out = sum((r.get("usage") or {}).get("output_tokens", 0) for r in rows)
        total_tokens = sum((r.get("usage") or {}).get("total_tokens", 0) for r in rows)
        return {
            "attempt_count": len(rows),
            "success_count": sum(1 for r in rows if r.get("status") == "success"),
            "failure_count": sum(1 for r in rows if r.get("status") != "success"),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": total_tokens,
        }
