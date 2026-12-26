"""Zero-Dify end-to-end upstream intake pipeline orchestrator.

Executes:
1. Optional same-cluster speaker-role adjudication (`intake/speaker_roles.py`)
2. Multi-segment append-only prefix consistency verification (`storage/pipeline_checkpoints`)
3. Local hybrid RAG knowledge planning, retrieval, and `rule_id` deduplication (`knowledge/`)
4. Knowledge-augmented `extract_rows.1` proposal generation & compilation (`intake/proposal.py`)
5. Whole-turn ID compression (`extraction_proposal.2`) -> Admission engine (`admission/engine.py`)
6. Optional sealing (`close=True`, `cutoff_id == 'end'`) -> Verified `T001`/`T005` report
"""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fire_dispatch_agent.admission.contracts import assert_valid, canonical_hash
from fire_dispatch_agent.admission.engine import admit_proposal
from fire_dispatch_agent.admission.errors import AdmissionError, ContractValidationError
from fire_dispatch_agent.admission.evidence import use_turn_ids
from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.intake.proposal import (
    EXTRACTION_SYSTEM_PROMPT,
    ROWS_SCHEMA,
    compile_extract_rows,
    prepare_extraction_input,
)
from fire_dispatch_agent.intake.speaker_roles import infer_speaker_roles
from fire_dispatch_agent.knowledge.retriever import (
    UPSTREAM_ROLES,
    LocalHybridRetriever,
    validate_knowledge_queries,
)
from fire_dispatch_agent.llm import LLMClient, create_llm_client
from fire_dispatch_agent.observability import get_tracer
from fire_dispatch_agent.reporting.renderer import generate_and_persist_initial_report
from fire_dispatch_agent.storage.repository import StorageRepository

KNOWLEDGE_PLANNER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["queries"],
    "properties": {
        "queries": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["role", "query"],
                "properties": {
                    "role": {"type": "string", "enum": ["SCENE", "ALIAS", "WRITING", "CASE"]},
                    "query": {"type": "string", "minLength": 1, "maxLength": 250},
                },
            },
        }
    },
}

KNOWLEDGE_PLANNER_PROMPT = (
    "你负责119接警流程中的按需知识检索规划。阅读 task_input 原文，生成最多8条短查询，"
    "role 仅限 SCENE/ALIAS/WRITING/CASE，每条 query 不超过250字符。\n"
    '不要抽取或编造事实，只输出 JSON：{"queries":[{"role":"SCENE","query":"..."}]}。'
)


def _turn_prefix_fingerprint(turns: list[dict[str, Any]]) -> list[list[Any]]:
    return [[t.get("turn_id"), t.get("turn_index"), t.get("role"), t.get("text")] for t in turns]


def _check_prefix_consistency(
    checkpoint: dict[str, Any] | None,
    current_prefix: list[list[Any]],
    *,
    close: bool,
) -> bool:
    """Verify multi-segment input is strictly append-only; return whether text grew."""
    if not checkpoint:
        return True
    last_prefix = checkpoint.get("last_prefix") or []
    if len(current_prefix) < len(last_prefix):
        raise AdmissionError(
            "Input transcript shortened vs previous checkpoint (append-only prefix violated)",
            code="prefix_shortened",
        )
    if current_prefix[: len(last_prefix)] != last_prefix:
        raise AdmissionError(
            f"Historical prefix turns (first {len(last_prefix)} turns) were mutated",
            code="prefix_mutated",
        )
    text_grew = len(current_prefix) > len(last_prefix)
    if checkpoint.get("closed") and text_grew:
        raise AdmissionError(
            "Call is already sealed/closed; cannot append further turns",
            code="call_already_closed",
        )
    if not text_grew and not close and not checkpoint.get("closed"):
        raise AdmissionError(
            "Transcript identical to previous checkpoint without close=True",
            code="no_new_turns",
        )
    return text_grew


def run_intake_pipeline(
    task_input: dict[str, Any],
    *,
    close: bool = True,
    call_label: str | None = None,
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    retriever: LocalHybridRetriever | None = None,
    db_path: str | Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute the full zero-Dify upstream intake, admission, and verified reporting pipeline."""
    cfg = settings or get_settings()
    created_client = llm_client is None
    client = llm_client or create_llm_client(cfg)
    try:
        kb = retriever or LocalHybridRetriever(
            cfg.resolved_data_dir / "knowledge",
            llm_client=client,
            embedding_cache_path=cfg.resolved_embedding_cache_path,
            embedding_model=cfg.embedding_model,
            embedding_batch_size=cfg.embedding_batch_size,
        )
        target_db = Path(db_path).resolve() if db_path is not None else cfg.resolved_sandbox_db
        repo = StorageRepository(target_db)

        working_task = deepcopy(task_input)
        case = working_task.get("case")
        turns = working_task.get("turns")
        if not isinstance(case, dict) or not case.get("call_id") or not case.get("incident_id"):
            raise AdmissionError(
                "task_input.case must include incident_id and call_id", code="invalid_input"
            )
        if not isinstance(turns, list) or not turns:
            raise AdmissionError("task_input.turns must be a non-empty list", code="invalid_input")
        if case.get("cutoff_turn") != turns[-1].get("turn_index"):
            raise AdmissionError(
                f"case.cutoff_turn ({case.get('cutoff_turn')}) != last turn_index "
                f"({turns[-1].get('turn_index')})",
                code="cutoff_mismatch",
            )
        if close and case.get("cutoff_id") != "end":
            raise AdmissionError(
                "Sealing (close=True) requires case.cutoff_id == 'end'",
                code="close_requires_end",
            )
        try:
            assert_valid(working_task, project_root=cfg.project_root)
        except ContractValidationError as exc:
            raise AdmissionError(str(exc), code="invalid_input") from exc

        tracer = get_tracer()
        with tracer.start_span(
            "intake.pipeline",
            kind="internal",
            attributes={
                "incident_id": case["incident_id"],
                "call_id": case["call_id"],
                "intake.close": close,
                "intake.turn_count": len(turns),
                "mode": cfg.mode,
            },
        ) as root_span:
            # Step 1: Speaker-role guard (adjudicate unknown acoustic clusters)
            with tracer.start_span("intake.speaker_roles", kind="internal") as role_span:
                working_task, role_audit = infer_speaker_roles(working_task, client)
                role_span.set_attribute("role_audit.status", role_audit.get("status"))
            case = working_task["case"]
            call_id = case["call_id"]
            incident_id = case["incident_id"]

            # Step 2: Append-only multi-segment prefix consistency check
            with tracer.start_span("intake.prefix_check", kind="internal") as prefix_span:
                current_prefix = _turn_prefix_fingerprint(working_task["turns"])
                checkpoint = repo.get_pipeline_checkpoint(call_id)
                text_grew = _check_prefix_consistency(checkpoint, current_prefix, close=close)
                prefix_span.set_attribute("prefix.text_grew", text_grew)

            effective_run_id = (
                run_id
                or f"run-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
            )
            root_span.set_attribute("run_id", effective_run_id)

            if checkpoint and checkpoint.get("closed") and not text_grew and close:
                existing_views = repo.get_incident_views(incident_id, call_id=call_id)
                existing_reports = repo.get_incident_reports(incident_id, call_id=call_id)
                root_span.set_attribute("intake.reused_closed", True)
                return {
                    "status": checkpoint.get("last_status", "applied"),
                    "reused_closed": True,
                    "run_id": checkpoint.get("last_run_id", effective_run_id),
                    "trace_id": root_span.trace_id,
                    "incident_id": incident_id,
                    "call_id": call_id,
                    "role_audit": role_audit,
                    "handoff_status": checkpoint.get("handoff_status"),
                    "view": existing_views[0]["view"] if existing_views else None,
                    "report": existing_reports[0] if existing_reports else None,
                }

            # Step 3: Local hybrid RAG knowledge retrieval
            with tracer.start_span("intake.knowledge_retrieval", kind="internal"):
                plan_messages = [
                    {"role": "system", "content": KNOWLEDGE_PLANNER_PROMPT},
                    {"role": "user", "content": json.dumps(working_task, ensure_ascii=False)},
                ]
                knowledge_plan = client.complete_json(
                    plan_messages,
                    stage="knowledge_plan",
                    json_schema=KNOWLEDGE_PLANNER_SCHEMA,
                    metadata={"call_id": call_id, "incident_id": incident_id},
                    post_validator=lambda plan: validate_knowledge_queries(
                        plan, allowed_roles=UPSTREAM_ROLES
                    ),
                )
                knowledge_json = kb.execute_plan(knowledge_plan, top_k=5)

            # Step 4: Knowledge-augmented open proposal extraction & compilation
            with tracer.start_span("intake.proposal_extraction", kind="internal") as prop_span:
                model_view, compile_context = prepare_extraction_input(
                    working_task, knowledge_json
                )
                extract_messages = [
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(model_view, ensure_ascii=False)},
                ]
                compiled_holder: dict[str, Any] = {}

                def _validate_and_compile(payload: Any) -> None:
                    compiled_holder["result"] = compile_extract_rows(payload, compile_context)

                rows_payload = client.complete_json(
                    extract_messages,
                    stage="extraction",
                    json_schema=ROWS_SCHEMA,
                    metadata={"call_id": call_id, "incident_id": incident_id},
                    post_validator=_validate_and_compile,
                )
                if "result" in compiled_holder:
                    proposal_v1, transport_audit = compiled_holder["result"]
                else:
                    proposal_v1, transport_audit = compile_extract_rows(
                        rows_payload, compile_context
                    )
                proposal_v2 = use_turn_ids(proposal_v1, working_task)
                prop_span.set_attributes(
                    {
                        "proposal.status": proposal_v1.get("status"),
                        "proposal.operation_count": len(proposal_v2.get("operations", [])),
                        "proposal.candidate_count": len(proposal_v2.get("candidates", [])),
                    }
                )

            # Step 5: Deterministic admission -> SQLite append-only ledger + replay + 3-col view
            with tracer.start_span(
                "admission.admit_proposal",
                kind="internal",
                attributes={"incident_id": incident_id, "call_id": call_id},
            ) as adm_span:
                admission_result = admit_proposal(
                    task_input=working_task,
                    proposal=proposal_v2,
                    knowledge=knowledge_json,
                    db_path=target_db,
                    batch_id=effective_run_id,
                )
                view = admission_result["view"]
                execution = admission_result["execution"]
                adm_span.set_attributes(
                    {
                        "admission.status": execution["status"],
                        "admission.current_facts": len(view.get("current_facts", [])),
                        "admission.unresolved_facts": len(view.get("unresolved_facts", [])),
                        "admission.disputed_facts": len(view.get("disputed_facts", [])),
                        "admission.evidence_count": len(view.get("evidence", [])),
                    }
                )

            # Step 6: Handoff & verified T001/T005 initial report when closing
            handoff_status: str | None = None
            report_result: dict[str, Any] | None = None
            if close:
                with tracer.start_span(
                    "reporting.initial_report",
                    kind="internal",
                    attributes={"incident_id": incident_id, "call_id": call_id},
                ) as rep_span:
                    needs_review = (
                        execution["status"] in {"partial", "pending"}
                        or proposal_v1.get("status") == "needs_review"
                        or any(
                            view.get(key)
                            for key in (
                                "unresolved_facts",
                                "disputed_facts",
                                "unresolved_conflicts",
                                "pending_candidates",
                                "pending_operations",
                                "unavailable_knowledge_rule_refs",
                            )
                        )
                    )
                    handoff_status = "needs_review" if needs_review else "ready_for_report"
                    report_result = generate_and_persist_initial_report(
                        view=view,
                        task_input=working_task,
                        llm_client=client,
                        db_path=target_db,
                        call_label=call_label or call_id,
                        handoff_status=handoff_status,
                    )
                    resolved_template_id = report_result.get("template_id") or (
                        report_result.get("routing") or {}
                    ).get("template_id")
                    rep_span.set_attributes(
                        {
                            "report.handoff_status": handoff_status,
                            "report.template_id": resolved_template_id,
                            "report.review_check_count": len(
                                report_result.get("review_checks", [])
                            ),
                        }
                    )

            new_checkpoint = {
                "call_id": call_id,
                "incident_id": incident_id,
                "last_prefix": current_prefix,
                "last_cutoff": case["cutoff_turn"],
                "last_run_id": effective_run_id,
                "last_status": execution["status"],
                "handoff_status": handoff_status,
                "input_fingerprint": canonical_hash(current_prefix),
                "closed": bool(close),
                "updated_at": datetime.now(UTC).isoformat(),
            }
            repo.save_pipeline_checkpoint(
                call_id=call_id,
                incident_id=incident_id,
                checkpoint=new_checkpoint,
            )

            root_span.set_attributes(
                {
                    "intake.status": execution["status"],
                    "intake.handoff_status": handoff_status,
                }
            )
            return {
                "status": execution["status"],
                "reused_closed": False,
                "run_id": effective_run_id,
                "trace_id": root_span.trace_id,
                "incident_id": incident_id,
                "call_id": call_id,
                "task_input": working_task,
                "role_audit": role_audit,
                "knowledge": knowledge_json,
                "proposal": proposal_v2,
                "transport_audit": transport_audit,
                "admission": admission_result,
                "view": view,
                "handoff_status": handoff_status,
                "report": report_result,
            }
    finally:
        if created_client:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()
