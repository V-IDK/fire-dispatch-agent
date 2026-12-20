"""Character-level evidence slice verification and whole-turn evidence materialization."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from fire_dispatch_agent.admission.errors import AdmissionError

LEGACY_PROPOSAL = "extraction_proposal.1"
TURN_PROPOSAL = "extraction_proposal.2"
RECORDS = ("subjects", "candidates", "operations")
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


def _source_turns(
    proposal: dict[str, Any], task_input: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    if proposal.get("case_ref") != task_input["case"]:
        raise AdmissionError(
            "Extraction proposal case/version/cutoff differs from registered task_input",
            code="case_mismatch",
        )
    if (
        proposal.get("status") not in {"proposed", "needs_review"}
        or proposal.get("error") is not None
        or proposal.get("structural_validation") != "passed"
    ):
        raise AdmissionError(
            "Proposal did not pass structural validation",
            code="proposal_invalid",
        )
    turns = {turn["turn_id"]: turn for turn in task_input["turns"]}
    if len(turns) != len(task_input["turns"]):
        raise AdmissionError("Duplicate turn_id in task_input", code="duplicate_turn_id")
    return turns


def _original_turn(
    turns: dict[str, dict[str, Any]],
    turn_id: Any,
    cutoff: int,
) -> dict[str, Any]:
    if not isinstance(turn_id, str) or turn_id not in turns:
        raise AdmissionError(f"Unknown evidence turn_id: {turn_id}", code="turn_not_found")
    turn = turns[turn_id]
    if (
        type(turn["turn_index"]) is not int
        or not (1 <= turn["turn_index"] <= cutoff)
        or not isinstance(turn["text"], str)
        or not turn["text"]
        or not turn.get("role")
    ):
        raise AdmissionError(
            f"Evidence turn {turn_id} exceeds cutoff or lacks text/role",
            code="turn_invalid",
        )
    return turn


def use_turn_ids(proposal: dict[str, Any], task_input: dict[str, Any]) -> dict[str, Any]:
    """Convert whole-turn `extraction_proposal.1` into compact `extraction_proposal.2`."""
    if not isinstance(proposal, dict) or proposal.get("schema_version") != LEGACY_PROPOSAL:
        raise AdmissionError(
            "Unsupported proposal schema_version for use_turn_ids", code="proposal_invalid"
        )
    turns = _source_turns(proposal, task_input)
    cutoff = task_input["case"]["cutoff_turn"]
    aliases: dict[str, str] = {}
    for evidence in proposal["evidence"]:
        turn_id = evidence["turn_id"]
        turn = _original_turn(turns, turn_id, cutoff)
        if (
            evidence["location_status"] != "located"
            or evidence["start"] != 0
            or evidence["end"] != len(turn["text"])
            or evidence["quote"] != turn["text"]
            or evidence["source_kind"] != turn["role"]
            or evidence["turn_index"] != turn["turn_index"]
        ):
            raise AdmissionError(
                "Evidence does not match full registered turn; cannot compress to turn_id",
                code="evidence_mismatch",
            )
        aliases[evidence["temp_id"]] = turn_id
    if len(aliases) != len(proposal["evidence"]) or len(set(aliases.values())) != len(aliases):
        raise AdmissionError(
            "Duplicate evidence turn or temp_id in proposal", code="evidence_duplicate"
        )
    result = deepcopy(proposal)
    result["schema_version"] = TURN_PROPOSAL
    result.pop("evidence")
    result["evidence_turn_ids"] = list(aliases.values())
    for kind in RECORDS:
        for record in result[kind]:
            record["evidence_turn_ids"] = [aliases[ref] for ref in record.pop("evidence_refs")]
    for issue in result["issues"]:
        issue["refs"] = [aliases.get(ref, ref) for ref in issue["refs"]]
    return result


def materialize_for_admission(
    proposal: dict[str, Any],
    task_input: dict[str, Any],
) -> dict[str, Any]:
    """Materialize `extraction_proposal.2` whole-turn refs back into `extraction_proposal.1`."""
    if not isinstance(proposal, dict):
        raise AdmissionError("Proposal must be a JSON object", code="proposal_invalid")
    if proposal.get("schema_version") == LEGACY_PROPOSAL:
        return proposal
    if proposal.get("schema_version") != TURN_PROPOSAL or "evidence" in proposal:
        raise AdmissionError(
            "Unsupported proposal schema_version or format", code="proposal_invalid"
        )
    turns = _source_turns(proposal, task_input)
    cutoff = task_input["case"]["cutoff_turn"]
    result = deepcopy(proposal)
    turn_ids = result.pop("evidence_turn_ids")
    if not isinstance(turn_ids, list):
        raise AdmissionError("evidence_turn_ids must be a list", code="proposal_invalid")
    evidence: dict[str, dict[str, Any]] = {}
    for turn_id in turn_ids:
        turn = _original_turn(turns, turn_id, cutoff)
        if turn_id in evidence:
            raise AdmissionError(
                f"Duplicate evidence turn_id: {turn_id}", code="evidence_duplicate"
            )
        end = len(turn["text"])
        evidence[turn_id] = {
            "temp_id": turn_id,
            "turn_id": turn_id,
            "quote": turn["text"],
            "start": 0,
            "end": end,
            "location_status": "located",
            "match_spans": [{"start": 0, "end": end}],
            "turn_index": turn["turn_index"],
            "source_kind": turn["role"],
            "coordinate_system": "unicode_codepoint",
        }
    used: set[str] = set()
    for kind in RECORDS:
        for record in result[kind]:
            refs = record.pop("evidence_turn_ids")
            if (
                "evidence_refs" in record
                or record["temp_id"] in evidence
                or not isinstance(refs, list)
                or any(not isinstance(ref, str) or ref not in evidence for ref in refs)
            ):
                raise AdmissionError("Invalid evidence_turn_ids reference", code="evidence_invalid")
            if kind == "candidates":
                if (
                    not refs
                    or record["raw_value"] != turns[refs[0]]["text"]
                    or record["source_kind"] != turns[refs[0]]["role"]
                ):
                    raise AdmissionError(
                        "Candidate raw_value or source_kind disagrees with primary evidence turn",
                        code="evidence_mismatch",
                    )
            used.update(refs)
            record["evidence_refs"] = refs
    if used != set(evidence):
        raise AdmissionError(
            "Declared evidence_turn_ids do not match referenced turn IDs",
            code="evidence_unused",
        )
    result.update(schema_version=LEGACY_PROPOSAL, evidence=list(evidence.values()))
    return result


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
