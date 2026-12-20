"""Structured exceptions for the admission and contract validation boundary."""

from __future__ import annotations

from typing import Any


class AdmissionError(ValueError):
    """Raised when an input, citation, DAG invariant, or state transition is invalid."""

    def __init__(self, message: str, *, code: str = "invalid_input") -> None:
        self.code = code
        super().__init__(message)


class StateConflictError(AdmissionError):
    """Raised when a batch identity or state version conflicts with committed storage."""

    def __init__(self, message: str, *, code: str = "state_conflict") -> None:
        super().__init__(message, code=code)


class ContractValidationError(ValueError):
    """Raised when an A_v2 business contract fails schema or provenance validation."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        summary = "; ".join(f"{e['code']} at {e['path']}" for e in errors[:8])
        super().__init__(f"Business contract validation failed: {summary}")
