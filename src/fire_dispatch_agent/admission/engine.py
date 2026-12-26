"""Deterministic 7-operation topological DAG admission engine & 3-column view projector.

Ported cleanly from the authoritative event-sourced admission architecture:
1. Materialize / validate proposal inputs and identity hash against registered task_input
2. Enforce strict character-level slice verification & speaker-role match
3. Enforce 23-slot anti-hallucination red lines whenever a candidate targets a 23-slot field
4. Execute 7 operations (ADD, CORRECT, CONFIRM, RETRACT, UPDATE_EVENT_STATE,
   LINK_CONFLICT, NO_OP) in topological `depends_on` order with hard cycle rejection
5. Commit append-only events to SQLite `storage/` and immediately replay to verify hash equality
6. Project the authoritative 3-column reportable view (`current` / `unresolved` / `disputed`)
"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fire_dispatch_agent.admission.contracts import canonical_hash
from fire_dispatch_agent.admission.errors import AdmissionError
from fire_dispatch_agent.admission.evidence import (
    materialize_for_admission,
    verify_case_identity,
    verify_evidence_slices,
)
from fire_dispatch_agent.admission.slots import (
    load_field_definitions,
    resolve_slot_name,
    validate_slot_redlines,
)
from fire_dispatch_agent.storage.repository import StorageRepository

OPERATION_TYPES = (
    "ADD",
    "CORRECT",
    "CONFIRM",
    "RETRACT",
    "UPDATE_EVENT_STATE",
    "LINK_CONFLICT",
    "NO_OP",
)

ADVISORY_ISSUES = frozenset(
    {
        "NORMALIZATION_PENDING",
        "NORMALIZATION_CANDIDATES_PENDING",
        "UNKNOWN_SOURCE",
        "EPISTEMIC_UNRESOLVED",
        "TARGET_ALIGNMENT_PENDING",
        "NO_EXTRACTABLE_CONTENT",
        "AMBIGUOUS_QUOTE",
        "CANDIDATE_EVIDENCE_AMBIGUOUS",
        "OPERATION_EVIDENCE_AMBIGUOUS",
        "NON_FACT_SPEECH_ACT",
    }
)


def _fact_identity(fact: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Fact identity triple: (subject_ref, relation, scope)."""
    return fact.get("subject_ref"), fact.get("relation"), fact.get("scope")


def topological_order(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order operations by `depends_on` DAG, breaking ties by `(observed_turn, input_order)`.

    Raises `AdmissionError(code='operation_cycle')` if a cycle or unknown dependency exists.
    """
    remaining: dict[str, tuple[int, dict[str, Any]]] = {
        op["temp_id"]: (idx, op) for idx, op in enumerate(operations)
    }
    done: set[str] = set()
    ordered: list[dict[str, Any]] = []
    while remaining:
        ready = [pair for pair in remaining.values() if set(pair[1]["depends_on"]) <= done]
        if not ready:
            unresolved = ", ".join(sorted(remaining))
            raise AdmissionError(
                f"Operation depends_on graph has a cycle or unknown dependency: {unresolved}",
                code="operation_cycle",
            )
        _, chosen = min(ready, key=lambda pair: (pair[1]["observed_turn"], pair[0]))
        ordered.append(chosen)
        done.add(chosen["temp_id"])
        del remaining[chosen["temp_id"]]
    return ordered


def validate_admission_inputs(
    task_input: dict[str, Any],
    proposal: dict[str, Any],
    knowledge: dict[str, Any],
) -> None:
    """Validate structural prerequisites of task_input, proposal, and knowledge."""
    case = task_input.get("case")
    turns = task_input.get("turns")
    if not isinstance(case, dict) or not case.get("call_id") or not case.get("incident_id"):
        raise AdmissionError(
            "task_input.case requires incident_id and call_id", code="invalid_input"
        )
    if not isinstance(turns, list) or not turns:
        raise AdmissionError("task_input.turns must be a non-empty list", code="invalid_input")

    if not isinstance(proposal, dict):
        raise AdmissionError("proposal must be a JSON object", code="proposal_invalid")
    if proposal.get("schema_version") != "extraction_proposal.1":
        raise AdmissionError(
            f"Unsupported proposal schema_version: {proposal.get('schema_version')}",
            code="proposal_invalid",
        )
    if proposal.get("error") is not None or proposal.get("status") not in (
        "proposed",
        "needs_review",
    ):
        raise AdmissionError(
            f"Failed extraction proposal cannot enter admission (status={proposal.get('status')})",
            code="proposal_failed",
        )
    if proposal.get("structural_validation") != "passed":
        raise AdmissionError(
            "Proposal did not pass structural validation",
            code="proposal_invalid",
        )
    for key in ("subjects", "evidence", "candidates", "operations", "issues"):
        if not isinstance(proposal.get(key), list):
            raise AdmissionError(f"Proposal missing array field '{key}'", code="proposal_invalid")

    verify_case_identity(proposal.get("case_ref"), case, check_incident_id=True)

    if not isinstance(knowledge, dict) or set(knowledge) != {"policy_rules", "knowledge_refs"}:
        raise AdmissionError(
            "knowledge must contain exactly 'policy_rules' and 'knowledge_refs'",
            code="knowledge_invalid",
        )
    if not isinstance(knowledge["policy_rules"], list) or not isinstance(
        knowledge["knowledge_refs"], list
    ):
        raise AdmissionError("knowledge fields must be lists", code="knowledge_invalid")
    rule_ids = [rule.get("rule_id") for rule in knowledge["policy_rules"]]
    if len(set(rule_ids)) != len(rule_ids):
        raise AdmissionError(
            "Duplicate rule_id in knowledge.policy_rules", code="knowledge_duplicate"
        )

    for op in proposal["operations"]:
        if op.get("operation_type") not in OPERATION_TYPES:
            raise AdmissionError(
                f"Unknown operation_type: {op.get('operation_type')}",
                code="operation_invalid",
            )
        for field in ("temp_id", "depends_on", "evidence_refs", "target_refs", "observed_turn"):
            if field not in op:
                raise AdmissionError(
                    f"Operation {op.get('temp_id')} missing field '{field}'",
                    code="operation_invalid",
                )
        if type(op["observed_turn"]) is not int or op["observed_turn"] < 1:
            raise AdmissionError(
                f"Operation {op.get('temp_id')} observed_turn must be a positive int",
                code="operation_invalid",
            )


def execute_admission(
    *,
    task_input: dict[str, Any],
    proposal: dict[str, Any],
    knowledge: dict[str, Any],
    batch_id: str,
    evidence_problems: dict[str, list[str]],
    turn_map: dict[str, dict[str, Any]],
    state_version: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute the 7-operation DAG deterministically and return `(state, execution)`."""
    case = task_input["case"]
    slot_rules = load_field_definitions()

    state: dict[str, Any] = {
        "schema_version": "admission_state.1",
        "case_ref": deepcopy(case),
        "state_version": max(1, int(state_version)),
        "subjects": [],
        "evidence": [],
        "facts": [],
        "relations": [],
        "operations": [],
        "events": [],
        "relation_registry": [],
        "pending_candidates": [],
        "pending_operations": [],
        "knowledge_history": [
            {
                "batch_id": batch_id,
                "observed_turn": case["cutoff_turn"],
                "knowledge_json": deepcopy(knowledge),
            }
        ],
        "proposal_issues": [
            {"batch_id": batch_id, "issue": deepcopy(issue)} for issue in proposal["issues"]
        ],
    }

    prefix = canonical_hash({"call_id": case["call_id"]})[:12]
    counters: dict[str, int] = {}

    def allocate(kind: str) -> str:
        counters[kind] = counters.get(kind, 0) + 1
        return f"{kind}_{prefix}_{counters[kind]:06d}"

    maps = {
        name: {x["temp_id"]: allocate(kind) for x in proposal[name]}
        for name, kind in (
            ("subjects", "S"),
            ("evidence", "E"),
            ("candidates", "F"),
            ("operations", "O"),
        )
    }
    subjects = {x["temp_id"]: x for x in proposal["subjects"]}
    evidences = {x["temp_id"]: x for x in proposal["evidence"]}
    candidates = {x["temp_id"]: x for x in proposal["candidates"]}
    fact_by_id: dict[str, dict[str, Any]] = {}

    def producer_problems(refs: set[Any]) -> list[str]:
        return [
            "producer_issue:" + issue["code"]
            for issue in proposal["issues"]
            if issue["code"] not in ADVISORY_ISSUES
            and (not issue["refs"] or bool(refs.intersection(issue["refs"])))
        ]

    def subject_lineage(temp_id: str | None) -> list[str]:
        lineage: list[str] = []
        seen: set[str] = set()
        curr = temp_id
        while curr in subjects and curr not in seen:
            lineage.append(curr)
            seen.add(curr)
            curr = subjects[curr].get("parent_ref")
        return lineage

    def turn_index_of(evidence_temp_id: str) -> int:
        ev = evidences.get(evidence_temp_id)
        if ev is None:
            return 0
        turn = turn_map.get(ev.get("turn_id", ""))
        return turn["turn_index"] if turn else 0

    all_evidence: list[dict[str, Any]] = []
    for item in proposal["evidence"]:
        record = deepcopy(item)
        temp_id = record.pop("temp_id")
        record["evidence_id"] = maps["evidence"][temp_id]
        record["case_ref"] = deepcopy(case)
        record["turn_index"] = turn_index_of(temp_id)
        record["location_status"] = (
            "located"
            if temp_id not in evidence_problems
            else "unverified:" + "+".join(evidence_problems[temp_id])
        )
        all_evidence.append(record)

    all_subjects: list[dict[str, Any]] = []
    for item in proposal["subjects"]:
        record = deepcopy(item)
        temp_id = record.pop("temp_id")
        record["subject_id"] = maps["subjects"][temp_id]
        record["parent_ref"] = maps["subjects"].get(
            record.get("parent_ref"), record.get("parent_ref")
        )
        record["evidence_refs"] = [maps["evidence"][r] for r in record.get("evidence_refs", [])]
        record["observed_turn"] = max(
            (turn_index_of(r) for r in item.get("evidence_refs", [])),
            default=1,
        )
        record["batch_id"] = batch_id
        all_subjects.append(record)
    subject_by_id = {x["subject_id"]: x for x in all_subjects}
    formal_to_temp_subject = {formal: temp for temp, formal in maps["subjects"].items()}

    def subject_ambiguous(subject_id: str | None) -> bool:
        if not subject_id or subject_id not in subject_by_id:
            return False
        temp = formal_to_temp_subject.get(subject_id)
        if temp and any(r in evidence_problems for r in subjects[temp].get("evidence_refs", [])):
            return True
        parent = subject_by_id[subject_id].get("parent_ref")
        return subject_ambiguous(parent) if parent else False

    # Pre-check candidates (evidence slices, required context, 23-slot red lines)
    candidate_decisions: dict[str, dict[str, Any]] = {}
    operation_decisions: dict[str, dict[str, Any]] = {}
    creators = {
        op["new_candidate_ref"]: op["temp_id"]
        for op in proposal["operations"]
        if op.get("new_candidate_ref") is not None
    }

    for temp_id, candidate in candidates.items():
        refs = candidate.get("evidence_refs", [])
        reasons = producer_problems(
            {temp_id, *refs, *subject_lineage(candidate.get("subject_ref"))}
        )
        if any(r in evidence_problems for r in refs):
            reasons.append("ambiguous_evidence_position")
        if (
            candidate.get("context_required")
            and len({evidences[r]["turn_id"] for r in refs if r in evidences}) < 2
        ):
            reasons.append("required_context_evidence_missing")
        if temp_id not in creators:
            reasons.append("observation_without_fact_operation")

        # 23-slot anti-hallucination red-line guard (covering both direct 23-slot names and
        # mapped `initial.*` upstream relations so `null != 0` / smoke != fire cannot be bypassed)
        relation_name = candidate.get("relation", "")
        mapped_slot, is_initial_alias = resolve_slot_name(relation_name, rules=slot_rules)
        if mapped_slot is not None:
            subj = subjects.get(candidate.get("subject_ref", ""))
            quotes = [evidences[r]["quote"] for r in refs if r in evidences]
            redlines = validate_slot_redlines(
                mapped_slot,
                subject_type=subj.get("subject_type") if subj else None,
                normalized_value=candidate.get("proposed_value"),
                raw_value=candidate.get("raw_value"),
                polarity=candidate.get("polarity", "positive"),
                epistemic=candidate.get("epistemic", "asserted"),
                speech_act=candidate.get("speech_act", "statement"),
                quotes=quotes,
                check_subject_type=not is_initial_alias,
                rules=slot_rules,
            )
            reasons.extend(f"slot_redline:{code}" for code in redlines)

        if reasons:
            candidate_decisions[temp_id] = {
                "temp_id": temp_id,
                "decision": "pending",
                "reasons": list(dict.fromkeys(reasons)),
            }

    def materialize_fact(candidate_temp: str, operation_id: str) -> dict[str, Any]:
        item = deepcopy(candidates[candidate_temp])
        item.pop("temp_id")
        item["fact_id"] = maps["candidates"][candidate_temp]
        item["subject_ref"] = maps["subjects"].get(item.get("subject_ref"), item.get("subject_ref"))
        item["evidence_refs"] = [maps["evidence"][r] for r in item.get("evidence_refs", [])]
        existing = next(
            (r for r in state["relation_registry"] if r["relation"] == item.get("relation")),
            None,
        )
        if existing is None:
            existing = {
                "relation_id": allocate("R"),
                "relation": item.get("relation"),
                "registration_status": "literal_unmapped",
            }
            state["relation_registry"].append(existing)
        item.update(
            relation_id=existing["relation_id"],
            lifecycle="active",
            created_operation=operation_id,
            batch_id=batch_id,
            formal_admission_status="recorded_statement",
            semantic_validation="not_performed",
        )
        return item

    applied_temp: set[str] = set()
    for op in topological_order(proposal["operations"]):
        temp_id, op_type = op["temp_id"], op["operation_type"]
        new_ref = op.get("new_candidate_ref")
        reasons = producer_problems({temp_id, new_ref, *op["target_refs"], *op["evidence_refs"]})
        rejected = False

        if not set(op["depends_on"]) <= applied_temp:
            reasons.append("dependency_not_applied")
        if new_ref in candidate_decisions:
            reasons.extend(candidate_decisions[new_ref]["reasons"])
        if any(r in evidence_problems for r in op["evidence_refs"]):
            reasons.append("ambiguous_operation_evidence")
        if new_ref:
            subject_ref = candidates[new_ref]["subject_ref"]
            lineage = [subject_by_id[maps["subjects"][ref]] for ref in subject_lineage(subject_ref)]
            if any(subject["observed_turn"] > op["observed_turn"] for subject in lineage):
                reasons.append("subject_evidence_after_operation")
            if subject_ambiguous(maps["subjects"].get(subject_ref, subject_ref)):
                reasons.append("subject_evidence_ambiguous")

        targets = [maps["candidates"].get(r, r) for r in op["target_refs"]]
        if any(r not in fact_by_id for r in targets):
            reasons.append("target_not_admitted")
        if state["events"] and op["observed_turn"] < state["events"][-1]["observed_turn"]:
            reasons.append("operation_precedes_committed_history")
            rejected = True
        if not reasons and op_type not in ("NO_OP", "LINK_CONFLICT"):
            if any(fact_by_id[r]["lifecycle"] != "active" for r in targets):
                reasons.append("target_not_active")
                rejected = True
        if not reasons and op_type in ("CORRECT", "UPDATE_EVENT_STATE"):
            candidate = candidates[new_ref]
            proposed_id = (
                maps["subjects"].get(candidate.get("subject_ref"), candidate.get("subject_ref")),
                candidate.get("relation"),
                candidate.get("scope"),
            )
            if targets and _fact_identity(fact_by_id[targets[0]]) != proposed_id:
                reasons.append("replacement_identity_mismatch")
                rejected = True
        if not reasons and op_type == "LINK_CONFLICT":
            selected = [fact_by_id[r] for r in targets if r in fact_by_id]
            if len({_fact_identity(f) for f in selected}) != 1:
                reasons.append("conflict_target_alignment_unresolved")
            if (
                len(
                    {
                        f.get("valid_time_text")
                        for f in selected
                        if f.get("valid_time_status") == "explicit_text"
                    }
                )
                > 1
            ):
                reasons.append("conflict_target_time_unresolved")

        if reasons:
            decision_value = "rejected" if rejected else "pending"
            unique_reasons = list(dict.fromkeys(reasons))
            operation_decisions[temp_id] = {
                "temp_id": temp_id,
                "decision": decision_value,
                "reasons": unique_reasons,
            }
            if new_ref:
                candidate_decisions[new_ref] = {
                    "temp_id": new_ref,
                    "decision": decision_value,
                    "reasons": list(unique_reasons),
                }
            state["pending_operations"].append(
                {
                    "batch_id": batch_id,
                    "operation": deepcopy(op),
                    "decision": decision_value,
                    "reasons": unique_reasons,
                    "source_evidence": [
                        deepcopy(evidences[r]) for r in op["evidence_refs"] if r in evidences
                    ],
                }
            )
            continue

        # All checks passed -> apply operation & append event
        formal_op = deepcopy(op)
        formal_op.pop("temp_id")
        operation_id = maps["operations"][temp_id]
        formal_op.update(
            operation_id=operation_id,
            batch_id=batch_id,
            target_refs=targets,
            new_candidate_ref=maps["candidates"].get(new_ref),
            evidence_refs=[maps["evidence"][r] for r in op["evidence_refs"]],
            depends_on=[maps["operations"][r] for r in op["depends_on"]],
            execution_status="applied",
        )
        event: dict[str, Any] = {
            "sequence": len(state["events"]) + 1,
            "operation_id": operation_id,
            "operation_type": op_type,
            "observed_turn": op["observed_turn"],
            "operation": formal_op,
            "subjects": [
                deepcopy(x)
                for x in all_subjects
                if x["observed_turn"] <= op["observed_turn"]
                and not subject_ambiguous(x["subject_id"])
            ],
            "evidence": [
                deepcopy(x)
                for x in all_evidence
                if x["turn_index"] <= op["observed_turn"]
                and x.get("location_status") == "located"
            ],
            "facts_added": [],
            "fact_changes": [],
            "relations_added": [],
        }

        def _change_fact(
            identifier: str,
            changes: dict[str, Any],
            *,
            _event: dict[str, Any] = event,
        ) -> None:
            _event["fact_changes"].append({"fact_id": identifier, "changes": deepcopy(changes)})
            fact_by_id[identifier].update(deepcopy(changes))

        def _link_relation(
            kind: str,
            *,
            _targets: list[str] = targets,
            _new_ref: str | None = new_ref,
            _operation_id: str = operation_id,
            _observed_turn: int = op["observed_turn"],
            _ev_refs: list[str] = formal_op["evidence_refs"],
            _event: dict[str, Any] = event,
        ) -> None:
            relation = {
                "relation_record_id": allocate("L"),
                "relation_type": kind,
                "target_refs": _targets + ([maps["candidates"][_new_ref]] if _new_ref else []),
                "operation_id": _operation_id,
                "observed_turn": _observed_turn,
                "evidence_refs": _ev_refs,
                "status": "unresolved",
            }
            state["relations"].append(relation)
            _event["relations_added"].append(deepcopy(relation))

        if op_type in ("ADD", "CORRECT", "UPDATE_EVENT_STATE"):
            fact = materialize_fact(new_ref, operation_id)
            state["facts"].append(fact)
            fact_by_id[fact["fact_id"]] = fact
            event["facts_added"].append(deepcopy(fact))
            candidate_decisions[new_ref] = {
                "temp_id": new_ref,
                "decision": "accepted",
                "formal_id": fact["fact_id"],
            }
            if op_type in ("CORRECT", "UPDATE_EVENT_STATE"):
                _change_fact(
                    targets[0],
                    {
                        "lifecycle": "corrected" if op_type == "CORRECT" else "superseded",
                        "replaced_by": fact["fact_id"],
                        "ended_by_operation": operation_id,
                    },
                )
                _link_relation(op_type)
        elif op_type == "CONFIRM":
            target = fact_by_id[targets[0]]
            confirmations = deepcopy(target.get("confirmations", []))
            confirmations.append(
                {
                    "operation_id": operation_id,
                    "evidence_refs": formal_op["evidence_refs"],
                    "observed_turn": op["observed_turn"],
                }
            )
            _change_fact(
                targets[0],
                {
                    "confirmations": confirmations,
                    "evidence_refs": list(
                        dict.fromkeys(target["evidence_refs"] + formal_op["evidence_refs"])
                    ),
                },
            )
        elif op_type == "RETRACT":
            _change_fact(targets[0], {"lifecycle": "retracted", "retracted_by": operation_id})
        elif op_type == "LINK_CONFLICT":
            _link_relation(op_type)
        # NO_OP leaves facts untouched while still recording an audit event.

        for registry, key in (("subjects", "subject_id"), ("evidence", "evidence_id")):
            known = {x[key] for x in state[registry]}
            for record in event[registry]:
                if record[key] not in known:
                    state[registry].append(deepcopy(record))
                    known.add(record[key])

        state["events"].append(event)
        state["operations"].append(formal_op)
        applied_temp.add(temp_id)
        operation_decisions[temp_id] = {
            "temp_id": temp_id,
            "decision": "accepted",
            "formal_id": operation_id,
        }

    for temp_id, item in candidates.items():
        if temp_id not in candidate_decisions:
            candidate_decisions[temp_id] = {
                "temp_id": temp_id,
                "decision": "pending",
                "reasons": ["producing_operation_not_applied"],
            }
        decision = candidate_decisions[temp_id]
        if decision["decision"] != "accepted":
            state["pending_candidates"].append(
                {
                    "batch_id": batch_id,
                    "candidate": deepcopy(item),
                    "decision": decision["decision"],
                    "reasons": deepcopy(decision["reasons"]),
                    "source_evidence": [
                        deepcopy(evidences[r])
                        for r in item.get("evidence_refs", [])
                        if r in evidences
                    ],
                }
            )

    decisions = list(operation_decisions.values()) + list(candidate_decisions.values())
    status = (
        "no_change"
        if not decisions
        else "applied"
        if all(d["decision"] == "accepted" for d in decisions)
        else "partial"
        if applied_temp
        else "pending"
    )
    execution = {
        "decisions": decisions,
        "status": status,
        "applied_operations": [
            d["formal_id"] for d in operation_decisions.values() if d["decision"] == "accepted"
        ],
        "candidate_decisions": candidate_decisions,
        "operation_decisions": operation_decisions,
    }
    return state, execution


def build_reportable_view(state: dict[str, Any]) -> dict[str, Any]:
    """Deterministically project replayed state into 3 columns: current / unresolved / disputed."""
    evidence_by_id = {x["evidence_id"]: x for x in state["evidence"]}
    available_rules = {
        rule["rule_id"]
        for record in state["knowledge_history"]
        for rule in record["knowledge_json"]["policy_rules"]
    }

    def rule_refs(fact: dict[str, Any]) -> set[str]:
        return set(fact.get("knowledge_rule_refs", []))

    def unresolved_reasons(fact: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        if fact.get("epistemic") in {"uncertain", "explicit_unknown"}:
            reasons.append("epistemic_unresolved")
        if fact.get("source_kind") == "unknown":
            reasons.append("source_unknown")
        if fact.get("normalization_candidates"):
            reasons.append("normalization_candidates_unresolved")
        if fact.get("proposed_value") is None:
            reasons.append("value_unresolved")
        if fact.get("polarity") == "undetermined":
            reasons.append("polarity_undetermined")
        if fact.get("speech_act") in {"question", "hypothesis", "instruction"}:
            reasons.append("non_factual_speech_act")
        if rule_refs(fact) - available_rules:
            reasons.append("knowledge_provenance_unavailable")
        refs = fact.get("evidence_refs", [])
        if not refs or any(r not in evidence_by_id for r in refs):
            reasons.append("evidence_unavailable")
        elif any(evidence_by_id[r].get("location_status") != "located" for r in refs):
            reasons.append("evidence_location_unresolved")
        return list(dict.fromkeys(reasons))

    facts_by_id = {x["fact_id"]: x for x in state["facts"]}
    conflicts: list[dict[str, Any]] = []
    conflict_refs: dict[str, list[str]] = {}
    for relation in state["relations"]:
        if relation.get("relation_type") != "LINK_CONFLICT" or relation.get("status") == "resolved":
            continue
        conflict = deepcopy(relation)
        conflict["target_facts"] = [
            deepcopy(facts_by_id[r]) for r in relation["target_refs"] if r in facts_by_id
        ]
        conflicts.append(conflict)
        for target in relation["target_refs"]:
            conflict_refs.setdefault(target, []).append(relation["relation_record_id"])

    current: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    disputed: list[dict[str, Any]] = []
    for fact in state["facts"]:
        if fact.get("lifecycle") != "active":
            continue
        item = deepcopy(fact)
        reasons = unresolved_reasons(fact)
        if fact["fact_id"] in conflict_refs:
            item["conflict_refs"] = conflict_refs[fact["fact_id"]]
            item["unresolved_reasons"] = reasons
            disputed.append(item)
        elif reasons:
            item["unresolved_reasons"] = reasons
            unresolved.append(item)
        else:
            current.append(item)

    unavailable_rules = (
        sorted(set().union(*(rule_refs(f) for f in state["facts"])) - available_rules)
        if state["facts"]
        else []
    )
    return {
        "schema_version": "reportable_view.1",
        "case_ref": deepcopy(state["case_ref"]),
        "state_version": state["state_version"],
        "current_facts": current,
        "unresolved_facts": unresolved,
        "disputed_facts": disputed,
        "unresolved_conflicts": conflicts,
        "subjects": deepcopy(state["subjects"]),
        "evidence": deepcopy(state["evidence"]),
        "pending_candidates": deepcopy(state["pending_candidates"]),
        "pending_operations": deepcopy(state["pending_operations"]),
        "unavailable_knowledge_rule_refs": unavailable_rules,
        "semantic_validation": "not_performed",
    }


def admit_proposal(
    *,
    task_input: dict[str, Any],
    proposal: dict[str, Any],
    knowledge: dict[str, Any],
    db_path: str | Path,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Run full admission pipeline: materialize -> verify -> execute -> commit+replay -> project."""
    prepared = materialize_for_admission(proposal, task_input)
    validate_admission_inputs(task_input, prepared, knowledge)

    case = task_input["case"]
    incident_id = case["incident_id"]
    call_id = case["call_id"]
    effective_batch_id = batch_id or f"batch-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"

    repo = StorageRepository(db_path)
    state_version = repo.get_batch_state_version(call_id, effective_batch_id)
    evidence_problems, turn_map = verify_evidence_slices(prepared, task_input)
    state, execution = execute_admission(
        task_input=task_input,
        proposal=prepared,
        knowledge=knowledge,
        batch_id=effective_batch_id,
        evidence_problems=evidence_problems,
        turn_map=turn_map,
        state_version=state_version,
    )

    request_hash = canonical_hash(
        {
            "proposal": prepared,
            "task_input": task_input,
            "knowledge_json": knowledge,
            "batch_id": effective_batch_id,
        }
    )

    replayed_state = repo.commit_admission_batch(
        incident_id=incident_id,
        call_id=call_id,
        batch_id=effective_batch_id,
        request_hash=request_hash,
        state=state,
        execution=execution,
    )
    view = build_reportable_view(replayed_state)
    repo.save_incident_view(
        incident_id=incident_id,
        call_id=call_id,
        state_version=replayed_state["state_version"],
        view=view,
    )
    repo.upsert_incident_from_upstream(
        incident_id=incident_id,
        call_id=call_id,
        view=view,
    )

    receipt = {
        "schema_version": "admission_receipt.1",
        "incident_id": incident_id,
        "call_id": call_id,
        "batch_id": effective_batch_id,
        "request_hash": request_hash,
        "state_version": replayed_state["state_version"],
        "committed": True,
        "status": execution["status"],
        "applied_operations": execution["applied_operations"],
        "pending_operations": [
            d["temp_id"]
            for d in execution["operation_decisions"].values()
            if d["decision"] != "accepted"
        ],
        "evidence_problems": evidence_problems,
        "created_at": datetime.now(UTC).isoformat(),
    }
    return {
        "state": replayed_state,
        "view": view,
        "receipt": receipt,
        "execution": execution,
    }
