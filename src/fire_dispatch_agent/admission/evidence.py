"""Character-level evidence slice verification and case identity boundary checks."""

from __future__ import annotations

from typing import Any

from fire_dispatch_agent.admission.errors import AdmissionError

CASE_IDENTITY_FIELDS = ("incident_id", "call_id", "text_version", "content_hash")


def verify_case_identity(
    proposal_case: dict[str, Any] | None,
    task_case: dict[str, Any],
    *,
    check_incident_id: bool = True,
) -> None:
    """Verify proposal case identity matches registered task_input case."""
    if not isinstance(proposal_case, dict):
        raise AdmissionError("Proposal case_ref must be a JSON object", code="case_mismatch")
    fields = (
        CASE_IDENTITY_FIELDS if check_incident_id else ("call_id", "text_version", "content_hash")
    )
    for field in fields:
        if proposal_case.get(field) != task_case.get(field):
            raise AdmissionError(
                f"Proposal case identity mismatch on '{field}'",
                code="case_mismatch",
            )


def verify_evidence_slices(
    proposal: dict[str, Any],
    task_input: dict[str, Any],
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    """Verify every evidence item's exact codepoint slice and speaker role against `task_input`.

    Invariants enforced:
    - `turn_id` must exist in `task_input["turns"]`
    - `0 <= start < end <= len(turn["text"])` with strict `int` (not `bool`) coordinates
    - `turn["text"][start:end] == quote`
    - `source_kind == turn["role"]`
    - `location_status == "needs_disambiguation"` is flagged as `quote_location_ambiguous`
    """
    turn_map = {t["turn_id"]: t for t in task_input["turns"]}
    problems: dict[str, list[str]] = {}
    for item in proposal["evidence"]:
        temp_id = item.get("temp_id")
        reasons: list[str] = []
        if item.get("location_status") == "needs_disambiguation":
            reasons.append("quote_location_ambiguous")
        turn = turn_map.get(item.get("turn_id"))
        if turn is None:
            reasons.append("turn_id_not_in_source")
        else:
            text = turn.get("text") or ""
            start, end = item.get("start"), item.get("end")
            if (
                type(start) is not int
                or type(end) is not int
                or not (0 <= start < end <= len(text))
                or text[start:end] != (item.get("quote") or "")
            ):
                reasons.append("quote_slice_mismatch")
            if item.get("source_kind") != turn.get("role"):
                reasons.append("source_kind_mismatch")
        if reasons and isinstance(temp_id, str):
            problems[temp_id] = reasons
    return problems, turn_map
