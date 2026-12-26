"""Initial report field projection, LLM/offline routing, T001/T005 rendering & persistence."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fire_dispatch_agent.llm.gateway import LLMClient
from fire_dispatch_agent.reporting.verifier import (
    AUTO_INITIAL_SCHEMA,
    COUNT_FIELDS,
    INCIDENT_CATEGORIES,
    INITIAL_FIELDS,
    REPORT_RELATION_PREFIX,
    REPORT_TEMPLATES,
    ROUTE_REQUEST,
    SLOT_SOURCES,
    count_supported,
    validate_initial_fields,
    validate_route,
)
from fire_dispatch_agent.storage.repository import StorageRepository

ROUTE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "paragraphs", "review_notes", "initial_route"],
    "properties": {
        "schema_version": {"type": "string", "enum": ["summary_model_words.1"]},
        "paragraphs": {"type": "array", "maxItems": 0},
        "review_notes": {"type": "array", "maxItems": 0},
        "initial_route": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "category_code",
                "district",
                "evidence_fields",
                "template_id",
                "template_slots",
            ],
            "properties": {
                "category_code": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "template_id": {"type": "string", "enum": ["T001", "T005"]},
                "evidence_fields": {"type": "array", "items": {"type": "string"}},
                "district": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "template_slots": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["alarm_time", "command_note", "actual_arrival_time"],
                    "properties": {
                        "alarm_time": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "command_note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "actual_arrival_time": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                },
            },
        },
    },
}

ROUTE_SYSTEM_PROMPT = (
    "你是119警情初报路由与模板判定器。仅使用 facts 中已登记陈述，不编造任何事实。\n"
    "输出 summary_model_words.1 JSON（paragraphs=[]，review_notes=[]，填 initial_route）。\n"
    "1. category_code 从 categories 中选，evidence_fields 须含 incident；不足填 null。\n"
    "2. 默认 T001；仅停水/停电/内涝/积水等民生事项且类别为 20000/50000 时选 T005。\n"
    "3. district 必须是 facts.location 中字面出现的真实区/县名，否则填 null。\n"
    "4. template_slots 仅填 status=reported 原文子串；预计到达不得填 actual_arrival_time。"
)


def _initial_records(
    view: dict[str, Any],
) -> Iterator[tuple[dict[str, Any], dict[str, dict[str, Any]], bool, bool]]:
    sources = {entry["evidence_id"]: entry for entry in view["evidence"]}
    reportable_uncertainties = {"epistemic_unresolved", "source_unknown"}
    for fact in [*view["current_facts"], *view["unresolved_facts"]]:
        reasons = set(fact.get("unresolved_reasons", []))
        if reasons <= reportable_uncertainties:
            yield fact, sources, bool(reasons), False
    attribution_reasons = {"subject_evidence_after_operation", "producer_issue:role_unknown"}
    for row in view["pending_candidates"]:
        reasons = set(row["reasons"])
        if row["decision"] == "pending" and reasons and reasons <= attribution_reasons:
            yield (
                row["candidate"],
                {entry["temp_id"]: entry for entry in row["source_evidence"]},
                True,
                True,
            )


def build_automatic_initial_fields(
    view: dict[str, Any],
    task_input: dict[str, Any],
    call_label: str | None = None,
) -> dict[str, Any]:
    """Extract verified `initial.*` sections and pending verification checks from a 3-col view."""
    if view.get("schema_version") != "reportable_view.1" or view["case_ref"] != task_input["case"]:
        raise ValueError("Reportable view does not match task_input case_ref")

    fields: dict[str, dict[str, Any]] = {
        key: {"status": "not_stated", "value": None, "evidence": []} for key, _ in INITIAL_FIELDS
    }
    observations: dict[str, list[tuple[Any, str, list[dict[str, Any]], bool]]] = {
        key: [] for key in fields
    }

    for fact, sources, pending_attribution, pending_candidate in _initial_records(view):
        relation = fact.get("relation", "")
        if not relation.startswith(REPORT_RELATION_PREFIX):
            continue
        key = relation.removeprefix(REPORT_RELATION_PREFIX)
        if key not in fields or fact.get("speech_act") not in {"statement", "answer"}:
            continue
        if fact.get("normalization_basis", {}).get("kind") != "literal" or not fact.get(
            "evidence_refs"
        ):
            continue

        located_evidences = [
            ev
            for ref in fact["evidence_refs"]
            if (ev := sources.get(ref)) is not None and ev.get("location_status") == "located"
        ]
        if not located_evidences:
            continue

        value = fact.get("proposed_value")
        supporting_ev: dict[str, Any] | None = None
        if key in COUNT_FIELDS:
            if pending_candidate or fact.get("polarity") != "positive":
                continue
            supporting_ev = next(
                (ev for ev in located_evidences if count_supported(value, ev["quote"])),
                None,
            )
        else:
            if not isinstance(value, str) or not value.strip():
                continue
            supporting_ev = next(
                (ev for ev in located_evidences if value in ev["quote"]),
                None,
            )
        if supporting_ev is None:
            continue

        role = supporting_ev["source_kind"]
        citations: list[dict[str, Any]] = []
        for ev in located_evidences:
            cit = {k: ev[k] for k in ("turn_id", "start", "end", "quote")}
            cit["role"] = ev["source_kind"]
            citations.append(cit)
        uncertain = pending_attribution or fact.get("epistemic") in {"estimated", "uncertain"}
        observations[key].append((value, role, citations, uncertain))

    role_prefix = {"caller": "来电人称", "dispatcher": "接警员称", "third_party": "第三方称"}
    for key, records in observations.items():
        if not records:
            continue
        ev_list: list[dict[str, Any]] = []
        seen_cits: set[tuple[str, int, int]] = set()
        for row in records:
            for cit in row[2]:
                sig = (cit["turn_id"], cit["start"], cit["end"])
                if sig not in seen_cits:
                    seen_cits.add(sig)
                    ev_list.append(cit)
        uncertain = any(row[3] for row in records)
        if key in COUNT_FIELDS:
            values = {row[0] for row in records}
            value = next(iter(values)) if len(values) == 1 else None
            uncertain |= value is None
        else:
            phrases = dict.fromkeys(
                f"{role_prefix.get(role, '通话中称')}「{val}」" for val, role, _, _ in records
            )
            value = "。".join(phrases)
        fields[key] = {
            "status": "uncertain" if uncertain else "reported",
            "value": value,
            "evidence": ev_list,
        }

    held = [row["candidate"] for row in view["pending_candidates"]] + view["disputed_facts"]
    held_relations = {row.get("relation") for row in held}
    checks = [
        f"核实{label}的未决信息。"
        for key, label in INITIAL_FIELDS
        if fields[key]["status"] == "uncertain" or (REPORT_RELATION_PREFIX + key) in held_relations
    ]
    # Also surface critical unmentioned count fields in pending verification checks
    if fields["trapped_count"]["status"] == "not_stated":
        checks.append("核实现场是否有人被困及具体人数（通话未明确）。")
    if fields["injured_count"]["status"] == "not_stated":
        checks.append("核实现场人员伤亡情况（通话未提及，严禁默认无伤亡）。")

    plan = {
        "schema_version": AUTO_INITIAL_SCHEMA,
        "call_label": call_label or task_input["case"]["call_id"],
        "case_ref": task_input["case"],
        "fields": fields,
        "review_checks": list(dict.fromkeys(checks)),
        "semantic_validation": "not_performed",
    }
    validate_initial_fields(plan, task_input)
    return plan


def route_initial_report(
    plan: dict[str, Any],
    llm_client: LLMClient,
) -> dict[str, Any]:
    """Determine incident category, T001/T005 template, district, and verified slots."""
    facts = {
        key: {"value": field["value"], "status": field["status"]}
        for key, field in plan["fields"].items()
        if field["value"] is not None
    }
    if not facts:
        return {
            "category_code": None,
            "category_name": "待核",
            "template_id": "T001",
            "evidence_fields": [],
            "district": None,
            "template_slots": dict.fromkeys(SLOT_SOURCES),
            "status": "unknown",
        }

    material = {
        "task": ROUTE_REQUEST,
        "facts": facts,
        "categories": INCIDENT_CATEGORIES,
        "templates": list(REPORT_TEMPLATES),
    }
    messages = [
        {"role": "system", "content": ROUTE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(material, ensure_ascii=False)},
    ]
    route_ctx = {
        "facts": facts,
        "categories": INCIDENT_CATEGORIES,
        "templates": list(REPORT_TEMPLATES),
    }
    parsed = llm_client.complete_json(
        messages,
        stage="initial_report_route",
        json_schema=ROUTE_RESPONSE_SCHEMA,
        metadata={
            "call_id": plan["case_ref"].get("call_id"),
            "incident_id": plan["case_ref"].get("incident_id"),
        },
        post_validator=lambda res: validate_route(res["initial_route"], route_ctx),
    )
    route = validate_route(parsed["initial_route"], route_ctx)
    category = route["category_code"]
    # Smoke/preliminary fire stays labeled "疑似火情" unless confirmed
    name = "疑似火情" if category == "10000" else INCIDENT_CATEGORIES.get(category or "", "待核")
    return {**route, "category_name": name, "status": "preliminary" if category else "unknown"}


def render_initial_report(plan: dict[str, Any]) -> str:
    """Render verified `T001` or `T005` Markdown initial report with *Pending Verification* list."""
    automatic = plan["schema_version"] == AUTO_INITIAL_SCHEMA
    source = "接警转写与准入结果" if automatic else "已登记接警转写"
    routing = plan.get("routing")
    title = "警情初报底稿"
    if routing and routing["category_code"]:
        area = routing["district"] or ""
        suffix = "警情报告底稿" if routing["template_id"] == "T005" else "初报底稿"
        title = f"{area}{routing['category_name']}{suffix}"

    lines = [
        f"# {title}",
        "",
        f"**警情ID**　{plan['case_ref'].get('incident_id', '未绑定')}",
        f"**通话**　{plan['call_label']}",
        f"**来源**　{source}",
        "",
        "## 接报要素",
        "",
        "| 项目 | 接报记录 |",
        "|---|---|",
    ]

    def add_row(label: str, value: Any) -> None:
        safe = str(value).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {label} | {safe} |")

    if routing:
        add_row("警情编号", plan["case_ref"].get("police_number") or "未取得")
        add_row("行政区", routing["district"] or "待核")
        category = routing["category_name"]
        add_row("警情类型", f"{category}（初判）" if routing["category_code"] else category)
        add_row("报告模板", routing["template_id"])
        if routing["template_id"] == "T001":
            slots = routing["template_slots"]
            for key, label in (
                ("alarm_time", "报警时间"),
                ("command_note", "全勤指挥部说明"),
                ("actual_arrival_time", "实际到场时间"),
            ):
                add_row(label, slots[key] or "未取得")

    for key, label in INITIAL_FIELDS:
        row_label = label
        if routing:
            if key == "location":
                row_label = "详细地址" if routing["template_id"] == "T001" else "事件地址"
            elif key == "incident" and routing["template_id"] == "T005":
                row_label = "事件性质与描述"
        field = plan["fields"][key]
        if field["status"] == "not_stated":
            if automatic:
                value: Any = "未取得明确人数" if key in COUNT_FIELDS else "未取得可填写信息"
            else:
                value = "通话未报出具体人数" if key in COUNT_FIELDS else "通话未说明"
        else:
            value = field["value"]
            if key in COUNT_FIELDS:
                value = f"{value} 人" if value is not None else "具体人数待核"
            if field["status"] == "uncertain":
                value = str(value).removesuffix("。") + "（待核）"
        add_row(row_label, value)

    if plan["review_checks"]:
        lines.extend(["", "## 重点待核", ""])
        lines.extend(f"- {check}" for check in plan["review_checks"])
    lines.append("")
    return "\n".join(lines)


def generate_and_persist_initial_report(
    *,
    view: dict[str, Any],
    task_input: dict[str, Any],
    llm_client: LLMClient,
    db_path: str | Path,
    call_label: str | None = None,
    handoff_status: str = "ready_for_report",
) -> dict[str, Any]:
    """Build automatic fields, route T001/T005, render Markdown, and persist under `incident_id`."""
    plan = build_automatic_initial_fields(view, task_input, call_label=call_label)
    routing = route_initial_report(plan, llm_client)
    plan["routing"] = routing
    markdown = render_initial_report(plan)

    report_id = f"RPT_{uuid.uuid4().hex[:12]}"
    case = task_input["case"]
    repo = StorageRepository(db_path)
    repo.save_incident_report(
        report_id=report_id,
        incident_id=case["incident_id"],
        call_id=case["call_id"],
        template_id=routing["template_id"],
        category_code=routing["category_code"],
        category_name=routing["category_name"],
        district=routing["district"],
        handoff_status=handoff_status,
        markdown=markdown,
        fact_plan=plan,
        review_checks=plan["review_checks"],
    )
    report_payload = {
        "report_id": report_id,
        "incident_id": case["incident_id"],
        "call_id": case["call_id"],
        "routing": routing,
        "fact_plan": plan,
        "review_checks": plan["review_checks"],
        "markdown": markdown,
    }
    repo.upsert_incident_from_upstream(
        incident_id=case["incident_id"],
        call_id=case["call_id"],
        view=view,
        report=report_payload,
    )
    return report_payload
