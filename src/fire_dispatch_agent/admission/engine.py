"""Deterministic 7-operation topological DAG admission engine & 3-column view projector."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fire_dispatch_agent.admission.errors import AdmissionError
from fire_dispatch_agent.admission.slots import (
    load_field_definitions,
    resolve_slot_name,
    validate_slot_redlines,
)
from fire_dispatch_agent.json_utils import canonical_hash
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
        "NO_EXTRACTABLE_CONTENT",
        "OPERATION_TARGET_IS_OBSERVATION",
        "NORMALIZATION_PENDING",
        "NORMALIZATION_CANDIDATES_PENDING",
        "UNKNOWN_SOURCE",
        "EPISTEMIC_UNRESOLVED",
        "TARGET_ALIGNMENT_PENDING",
        "NON_FACT_SPEECH_ACT",
    }
)
_ADVISORY_PREFIXES = ("missing_", "unmentioned_", "not_mentioned_")


def _is_advisory_issue(code: str) -> bool:
    return code in ADVISORY_ISSUES or code.lower().startswith(_ADVISORY_PREFIXES)


def _fact_identity(fact: dict[str, Any]) -> tuple[Any, Any, Any]:
    return fact.get("subject_ref"), fact.get("relation"), fact.get("scope")


def topological_order(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order operations by `depends_on` DAG, breaking ties by `(observed_turn, input_order)`."""
    remaining = {op["temp_id"]: (idx, op) for idx, op in enumerate(operations)}
    done: set[str] = set()
    ordered: list[dict[str, Any]] = []
    while remaining:
        ready = [pair for pair in remaining.values() if set(pair[1]["depends_on"]) <= done]
        if not ready:
            raise AdmissionError(
                "Operation depends_on graph has a cycle or unknown dependency: "
                + ", ".join(sorted(remaining)),
                code="operation_cycle",
            )
        _, chosen = min(ready, key=lambda pair: (pair[1]["observed_turn"], pair[0]))
        ordered.append(chosen)
        done.add(chosen["temp_id"])
        del remaining[chosen["temp_id"]]
    return ordered


def execute_admission(
    *,
    task_input: dict[str, Any],
    proposal: dict[str, Any],
    knowledge: dict[str, Any],
    batch_id: str,
    state_version: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute the 7-operation DAG deterministically with 23-slot red-line enforcement."""
    case = task_input["case"]
    slot_rules = load_field_definitions()
    state: dict[str, Any] = {
        "schema_version": "admission_state.1",
        "case_ref": dict(case),
        "state_version": max(1, int(state_version)),
        "subjects": [],
        "evidence": [],
        "facts": [],
        "relations": [],
        "operations": [],
        "events": [],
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
            {"batch_id": batch_id, "issue": deepcopy(i)} for i in proposal["issues"]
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
            if not _is_advisory_issue(str(issue.get("code") or ""))
            and (not issue["refs"] or bool(refs.intersection(issue["refs"])))
        ]

    def subject_lineage(temp_id: str | None) -> list[str]:
        lineage, seen, curr = [], set(), temp_id
        while curr in subjects and curr not in seen:
            lineage.append(curr)
            seen.add(curr)
            curr = subjects[curr].get("parent_ref")
        return lineage

    all_evidence = [
        {
            **{k: v for k, v in item.items() if k != "temp_id"},
            "evidence_id": maps["evidence"][item["temp_id"]],
            "case_ref": dict(case),
        }
        for item in proposal["evidence"]
    ]
    all_subjects = [
        {
            **{k: v for k, v in item.items() if k != "temp_id"},
            "subject_id": maps["subjects"][item["temp_id"]],
            "parent_ref": maps["subjects"].get(item.get("parent_ref"), item.get("parent_ref")),
            "evidence_refs": [maps["evidence"][r] for r in item.get("evidence_refs", [])],
            "observed_turn": max(
                (
                    evidences[r]["turn_index"]
                    for r in item.get("evidence_refs", [])
                    if r in evidences
                ),
                default=1,
            ),
            "batch_id": batch_id,
        }
        for item in proposal["subjects"]
    ]
    subject_by_id = {x["subject_id"]: x for x in all_subjects}

    # Check candidate-level rules (context_required, observation-only, 23-slot red lines)
    cand_decisions: dict[str, dict[str, Any]] = {}
    op_decisions: dict[str, dict[str, Any]] = {}
    creators = {
        op["new_candidate_ref"]: op["temp_id"]
        for op in proposal["operations"]
        if op.get("new_candidate_ref")
    }

    for tid, cand in candidates.items():
        refs = cand.get("evidence_refs", [])
        reasons = producer_problems({tid, *refs, *subject_lineage(cand.get("subject_ref"))})
        if (
            cand.get("context_required")
            and len({evidences[r]["turn_id"] for r in refs if r in evidences}) < 2
        ):
            reasons.append("required_context_evidence_missing")
        if tid not in creators:
            reasons.append("observation_without_fact_operation")
        mapped_slot, is_initial_alias = resolve_slot_name(
            cand.get("relation", ""), rules=slot_rules
        )
        if mapped_slot is not None:
            subj = subjects.get(cand.get("subject_ref", ""))
            redlines = validate_slot_redlines(
                mapped_slot,
                subject_type=subj.get("subject_type") if subj else None,
                normalized_value=cand.get("proposed_value"),
                raw_value=cand.get("raw_value"),
                polarity=cand.get("polarity", "positive"),
                epistemic=cand.get("epistemic", "asserted"),
                speech_act=cand.get("speech_act", "statement"),
                quotes=[evidences[r]["quote"] for r in refs if r in evidences],
                check_subject_type=not is_initial_alias,
                rules=slot_rules,
            )
            reasons.extend(f"slot_redline:{code}" for code in redlines)
        if reasons:
            cand_decisions[tid] = {
                "temp_id": tid,
                "decision": "pending",
                "reasons": list(dict.fromkeys(reasons)),
            }

    applied_temp: set[str] = set()
    emitted_subjects: set[str] = set()
    emitted_evidence: set[str] = set()

    for op in topological_order(proposal["operations"]):
        tid, op_type, new_ref = op["temp_id"], op["operation_type"], op.get("new_candidate_ref")
        reasons = producer_problems({tid, new_ref, *op["target_refs"], *op["evidence_refs"]})
        rejected = False

        if not set(op["depends_on"]) <= applied_temp:
            reasons.append("dependency_not_applied")
        if new_ref in cand_decisions:
            reasons.extend(cand_decisions[new_ref]["reasons"])
        if new_ref:
            lineage = [
                subject_by_id[maps["subjects"][r]]
                for r in subject_lineage(candidates[new_ref]["subject_ref"])
            ]
            if any(s["observed_turn"] > op["observed_turn"] for s in lineage):
                reasons.append("subject_evidence_after_operation")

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
        if not reasons and op_type == "LINK_CONFLICT":
            selected = [fact_by_id[r] for r in targets]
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
            decision = "rejected" if rejected else "pending"
            uniq = list(dict.fromkeys(reasons))
            op_decisions[tid] = {"temp_id": tid, "decision": decision, "reasons": uniq}
            if new_ref:
                cand_decisions[new_ref] = {
                    "temp_id": new_ref,
                    "decision": decision,
                    "reasons": list(uniq),
                }
            state["pending_operations"].append(
                {
                    "batch_id": batch_id,
                    "operation": deepcopy(op),
                    "decision": decision,
                    "reasons": uniq,
                    "source_evidence": [
                        dict(evidences[r]) for r in op["evidence_refs"] if r in evidences
                    ],
                }
            )
            continue

        op_id = maps["operations"][tid]
        formal_op = {
            **{k: v for k, v in op.items() if k != "temp_id"},
            "operation_id": op_id,
            "batch_id": batch_id,
            "target_refs": targets,
            "new_candidate_ref": maps["candidates"].get(new_ref),
            "evidence_refs": [maps["evidence"][r] for r in op["evidence_refs"]],
            "depends_on": [maps["operations"][r] for r in op["depends_on"]],
            "execution_status": "applied",
        }
        new_subjs = [
            x
            for x in all_subjects
            if x["subject_id"] not in emitted_subjects and x["observed_turn"] <= op["observed_turn"]
        ]
        new_evs = [
            x
            for x in all_evidence
            if x["evidence_id"] not in emitted_evidence and x["turn_index"] <= op["observed_turn"]
        ]
        for s in new_subjs:
            emitted_subjects.add(s["subject_id"])
            state["subjects"].append(s)
        for e in new_evs:
            emitted_evidence.add(e["evidence_id"])
            state["evidence"].append(e)

        event: dict[str, Any] = {
            "sequence": len(state["events"]) + 1,
            "operation_id": op_id,
            "operation_type": op_type,
            "observed_turn": op["observed_turn"],
            "operation": formal_op,
            "subjects": new_subjs,
            "evidence": new_evs,
            "facts_added": [],
            "fact_changes": [],
            "relations_added": [],
        }

        def _change(fid: str, changes: dict[str, Any], _ev: dict[str, Any] = event) -> None:
            _ev["fact_changes"].append({"fact_id": fid, "changes": changes})
            fact_by_id[fid].update(changes)

        def _link(
            kind: str,
            _tgts: list[str] = targets,
            _nr: str | None = new_ref,
            _oid: str = op_id,
            _ot: int = op["observed_turn"],
            _evs: list[str] = formal_op["evidence_refs"],
            _ev: dict[str, Any] = event,
        ) -> None:
            rel = {
                "relation_record_id": allocate("L"),
                "relation_type": kind,
                "target_refs": _tgts + ([maps["candidates"][_nr]] if _nr else []),
                "operation_id": _oid,
                "observed_turn": _ot,
                "evidence_refs": _evs,
                "status": "unresolved",
            }
            state["relations"].append(rel)
            _ev["relations_added"].append(rel)

        if op_type in ("ADD", "CORRECT", "UPDATE_EVENT_STATE"):
            fact = {
                **{k: v for k, v in deepcopy(candidates[new_ref]).items() if k != "temp_id"},
                "fact_id": maps["candidates"][new_ref],
                "subject_ref": maps["subjects"].get(
                    candidates[new_ref].get("subject_ref"), candidates[new_ref].get("subject_ref")
                ),
                "evidence_refs": [
                    maps["evidence"][r] for r in candidates[new_ref].get("evidence_refs", [])
                ],
                "lifecycle": "active",
                "created_operation": op_id,
                "batch_id": batch_id,
            }
            state["facts"].append(fact)
            fact_by_id[fact["fact_id"]] = fact
            event["facts_added"].append(deepcopy(fact))
            cand_decisions[new_ref] = {
                "temp_id": new_ref,
                "decision": "accepted",
                "formal_id": fact["fact_id"],
            }
            if op_type in ("CORRECT", "UPDATE_EVENT_STATE"):
                _change(
                    targets[0],
                    {
                        "lifecycle": "corrected" if op_type == "CORRECT" else "superseded",
                        "replaced_by": fact["fact_id"],
                        "ended_by_operation": op_id,
                    },
                )
                _link(op_type)
        elif op_type == "CONFIRM":
            target = fact_by_id[targets[0]]
            confs = [
                *target.get("confirmations", []),
                {
                    "operation_id": op_id,
                    "evidence_refs": formal_op["evidence_refs"],
                    "observed_turn": op["observed_turn"],
                },
            ]
            _change(
                targets[0],
                {
                    "confirmations": confs,
                    "evidence_refs": list(
                        dict.fromkeys(target["evidence_refs"] + formal_op["evidence_refs"])
                    ),
                },
            )
        elif op_type == "RETRACT":
            _change(targets[0], {"lifecycle": "retracted", "retracted_by": op_id})
        elif op_type == "LINK_CONFLICT":
            _link(op_type)

        state["events"].append(event)
        state["operations"].append(formal_op)
        applied_temp.add(tid)
        op_decisions[tid] = {"temp_id": tid, "decision": "accepted", "formal_id": op_id}

    for tid, item in candidates.items():
        dec = cand_decisions.setdefault(
            tid,
            {"temp_id": tid, "decision": "pending", "reasons": ["producing_operation_not_applied"]},
        )
        if dec["decision"] != "accepted":
            state["pending_candidates"].append(
                {
                    "batch_id": batch_id,
                    "candidate": deepcopy(item),
                    "decision": dec["decision"],
                    "reasons": list(dec["reasons"]),
                    "source_evidence": [
                        dict(evidences[r]) for r in item.get("evidence_refs", []) if r in evidences
                    ],
                }
            )

    decisions = list(op_decisions.values()) + list(cand_decisions.values())
    status = (
        "no_change"
        if not decisions
        else "applied"
        if all(d["decision"] == "accepted" for d in decisions)
        else "partial"
        if applied_temp
        else "pending"
    )
    return state, {
        "decisions": decisions,
        "status": status,
        "applied_operations": [
            d["formal_id"] for d in op_decisions.values() if d["decision"] == "accepted"
        ],
        "candidate_decisions": cand_decisions,
        "operation_decisions": op_decisions,
    }


def build_reportable_view(state: dict[str, Any]) -> dict[str, Any]:
    """Project admitted state into 3 columns: current / unresolved / disputed."""
    facts_by_id = {x["fact_id"]: x for x in state["facts"]}
    conflicts: list[dict[str, Any]] = []
    conflict_refs: dict[str, list[str]] = {}
    for rel in state["relations"]:
        if rel.get("relation_type") != "LINK_CONFLICT" or rel.get("status") == "resolved":
            continue
        conflicts.append(
            {
                **rel,
                "target_facts": [facts_by_id[r] for r in rel["target_refs"] if r in facts_by_id],
            }
        )
        for t in rel["target_refs"]:
            conflict_refs.setdefault(t, []).append(rel["relation_record_id"])

    current, unresolved, disputed = [], [], []
    for fact in state["facts"]:
        if fact.get("lifecycle") != "active":
            continue
        reasons = [
            code
            for cond, code in (
                (
                    fact.get("epistemic") in {"uncertain", "explicit_unknown"},
                    "epistemic_unresolved",
                ),
                (fact.get("source_kind") == "unknown", "source_unknown"),
                (bool(fact.get("normalization_candidates")), "normalization_candidates_unresolved"),
                (fact.get("proposed_value") is None, "value_unresolved"),
                (fact.get("polarity") == "undetermined", "polarity_undetermined"),
                (
                    fact.get("speech_act") in {"question", "hypothesis", "instruction"},
                    "non_factual_speech_act",
                ),
            )
            if cond
        ]
        if fact["fact_id"] in conflict_refs:
            disputed.append(
                {
                    **fact,
                    "conflict_refs": conflict_refs[fact["fact_id"]],
                    "unresolved_reasons": reasons,
                }
            )
        elif reasons:
            unresolved.append({**fact, "unresolved_reasons": reasons})
        else:
            current.append(dict(fact))

    return {
        "schema_version": "reportable_view.1",
        "case_ref": state["case_ref"],
        "state_version": state["state_version"],
        "current_facts": current,
        "unresolved_facts": unresolved,
        "disputed_facts": disputed,
        "unresolved_conflicts": conflicts,
        "subjects": state["subjects"],
        "evidence": state["evidence"],
        "pending_candidates": state["pending_candidates"],
        "pending_operations": state["pending_operations"],
    }


def admit_proposal(
    *,
    task_input: dict[str, Any],
    proposal: dict[str, Any],
    knowledge: dict[str, Any],
    db_path: str | Path,
    batch_id: str | None = None,
    repo: StorageRepository | None = None,
    sync_incident: bool = True,
) -> dict[str, Any]:
    """Execute DAG admission -> append-only SQLite ledger -> 3-column reportable view."""
    case = task_input["case"]
    incident_id, call_id = case["incident_id"], case["call_id"]
    effective_batch = batch_id or f"batch-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"

    storage = repo or StorageRepository(db_path)
    state_version = storage.get_batch_state_version(call_id, effective_batch)
    state, execution = execute_admission(
        task_input=task_input,
        proposal=proposal,
        knowledge=knowledge,
        batch_id=effective_batch,
        state_version=state_version,
    )
    request_hash = canonical_hash(
        {
            "proposal": proposal,
            "task_input": task_input,
            "knowledge_json": knowledge,
            "batch_id": effective_batch,
        }
    )
    committed_state = storage.commit_admission_batch(
        incident_id=incident_id,
        call_id=call_id,
        batch_id=effective_batch,
        request_hash=request_hash,
        state=state,
        execution=execution,
    )
    view = build_reportable_view(committed_state)
    storage.save_incident_view(
        incident_id=incident_id,
        call_id=call_id,
        state_version=committed_state["state_version"],
        view=view,
    )
    if sync_incident:
        storage.upsert_incident_from_upstream(incident_id=incident_id, call_id=call_id, view=view)

    return {
        "state": committed_state,
        "view": view,
        "execution": execution,
        "receipt": {
            "schema_version": "admission_receipt.1",
            "incident_id": incident_id,
            "call_id": call_id,
            "batch_id": effective_batch,
            "request_hash": request_hash,
            "state_version": committed_state["state_version"],
            "committed": True,
            "status": execution["status"],
            "applied_operations": execution["applied_operations"],
            "pending_operations": [
                d["temp_id"]
                for d in execution["operation_decisions"].values()
                if d["decision"] != "accepted"
            ],
            "created_at": datetime.now(UTC).isoformat(),
        },
    }
