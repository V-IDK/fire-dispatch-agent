"""Single-pass knowledge-augmented proposal compiler (`extract_rows.1` -> `extraction_proposal.1`).

Validates the LLM's `extract_rows.1` output once at the boundary, quarantines operations that
erroneously target observation-only rows, binds `source_kind` strictly to registered turn roles,
verifies knowledge rule references & causal turn ordering, and emits `extraction_proposal.1`.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from jsonschema import ValidationError

from fire_dispatch_agent.json_utils import StrictValidator, strict_json_loads


def _obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def _arr(item: dict[str, Any], maximum: int = 100, minimum: int = 0) -> dict[str, Any]:
    return {
        "type": "array",
        "items": item,
        "minItems": minimum,
        "maxItems": maximum,
        "uniqueItems": True,
    }


TEXT = {"type": "string", "minLength": 1, "maxLength": 4000}
IDENTIFIER = {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$"}
VALUE = {
    "anyOf": [
        {"type": "null"},
        TEXT,
        {"type": "integer"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "object"},
        {"type": "array"},
    ]
}
NON_NULL_VALUE = {
    "anyOf": [
        TEXT,
        {"type": "number"},
        {"type": "integer"},
        {"type": "boolean"},
        {"type": "object"},
        {"type": "array"},
    ]
}


def build_rows_schema() -> dict[str, Any]:
    """Construct the strict `extract_rows.1` JSON Schema using `$defs` to keep prompts compact."""
    id_ref = {"$ref": "#/$defs/id"}
    text_ref = {"$ref": "#/$defs/text"}
    null_id_ref = {"$ref": "#/$defs/null_id"}
    null_text_ref = {"$ref": "#/$defs/null_text"}

    claim_base = _obj(
        {
            "key": id_ref,
            "subject_key": null_id_ref,
            "relation": null_text_ref,
            "scope": null_text_ref,
            "value_proposal": {"$ref": "#/$defs/value_proposal"},
            "unit": null_text_ref,
            "normalization_candidates": _arr({"$ref": "#/$defs/alternative"}),
            "knowledge_rule_refs": {"$ref": "#/$defs/text_list"},
            "polarity": {"$ref": "#/$defs/polarity"},
            "epistemic": {"$ref": "#/$defs/epistemic"},
            "speech_act": {"$ref": "#/$defs/speech_act"},
            "source_kind": {"$ref": "#/$defs/source_kind"},
            "source_context": null_text_ref,
            "time_text": null_text_ref,
            "context_required": {"type": "boolean"},
            "evidence_turn_ids": {"$ref": "#/$defs/ev_ids_req"},
        }
    )

    full = deepcopy(claim_base)
    full["properties"]["subject_key"] = id_ref
    full["properties"]["relation"] = text_ref

    factual = deepcopy(full)
    factual["properties"]["speech_act"] = {"$ref": "#/$defs/factual_act"}

    replacement = deepcopy(claim_base)
    replacement["properties"]["speech_act"] = {"$ref": "#/$defs/factual_act"}
    for key in ("subject_key", "relation", "scope"):
        replacement["properties"][key] = {"type": "null"}

    timed = deepcopy(replacement)
    timed["properties"]["time_text"] = text_ref

    def op_variant(
        kind: str, count: int, time_rel: str, cue_required: bool = True
    ) -> dict[str, Any]:
        target_ref = (
            {"$ref": "#/$defs/tgt_2plus"}
            if kind == "LINK_CONFLICT"
            else ({"$ref": "#/$defs/tgt_1"} if count == 1 else {"$ref": "#/$defs/tgt_0"})
        )
        ev_ref = (
            {"$ref": "#/$defs/ev_ids_empty"}
            if kind == "ADD"
            else (
                {"$ref": "#/$defs/ev_ids_req"}
                if cue_required
                else {"$ref": "#/$defs/ev_ids_opt"}
            )
        )
        return _obj(
            {
                "operation_type": {"const": kind},
                "target_claim_keys": target_ref,
                "evidence_turn_ids": ev_ref,
                "time_relation": {"const": time_rel},
                "reason": text_ref if kind == "NO_OP" else null_text_ref,
            }
        )

    alternatives = [
        _obj({"claim": {"$ref": "#/$defs/claim_full"}, "operation": {"type": "null"}}),
        _obj(
            {
                "claim": {"$ref": "#/$defs/claim_factual"},
                "operation": op_variant("ADD", 0, "not_applicable", False),
            }
        ),
        _obj(
            {
                "claim": {"$ref": "#/$defs/claim_replacement"},
                "operation": op_variant("CORRECT", 1, "same_scope"),
            }
        ),
        _obj(
            {
                "claim": {"$ref": "#/$defs/claim_timed"},
                "operation": op_variant("UPDATE_EVENT_STATE", 1, "later_state"),
            }
        ),
    ]
    for kind, count, time_rel in (
        ("CONFIRM", 1, "not_applicable"),
        ("RETRACT", 1, "not_applicable"),
        ("LINK_CONFLICT", 2, "same_scope"),
        ("NO_OP", 0, "not_applicable"),
    ):
        alternatives.append(
            _obj(
                {
                    "claim": {"type": "null"},
                    "operation": op_variant(kind, count, time_rel, kind != "NO_OP"),
                }
            )
        )

    schema = _obj(
        {
            "transport_version": {"const": "extract_rows.1"},
            "subjects": _arr(
                _obj(
                    {
                        "key": id_ref,
                        "subject_type": text_ref,
                        "label": text_ref,
                        "parent_key": null_id_ref,
                        "evidence_turn_ids": {"$ref": "#/$defs/ev_ids_opt"},
                    }
                )
            ),
            "items": {
                "type": "array",
                "items": {"anyOf": alternatives},
                "minItems": 0,
                "maxItems": 100,
                "uniqueItems": True,
            },
            "issues": _arr(
                _obj(
                    {
                        "code": text_ref,
                        "description": text_ref,
                        "refs": _arr(
                            {
                                "anyOf": [
                                    _obj({"claim_key": id_ref}),
                                    _obj({"subject_key": id_ref}),
                                ]
                            }
                        ),
                    }
                )
            ),
        }
    )
    schema["$defs"] = {
        "id": deepcopy(IDENTIFIER),
        "text": deepcopy(TEXT),
        "null_id": {"anyOf": [id_ref, {"type": "null"}]},
        "null_text": {"anyOf": [text_ref, {"type": "null"}]},
        "text_list": _arr(text_ref),
        "ev_ids_req": _arr(id_ref, 200, 1),
        "ev_ids_opt": _arr(id_ref, 200, 0),
        "ev_ids_empty": _arr(id_ref, 0, 0),
        "tgt_0": _arr(id_ref, 0, 0),
        "tgt_1": _arr(id_ref, 1, 1),
        "tgt_2plus": _arr(id_ref, 100, 2),
        "polarity": {"enum": ["positive", "negative", "undetermined"]},
        "epistemic": {"enum": ["asserted", "estimated", "uncertain", "explicit_unknown"]},
        "speech_act": {"enum": ["statement", "answer", "question", "hypothesis", "instruction"]},
        "factual_act": {"enum": ["statement", "answer"]},
        "source_kind": {"enum": ["caller", "dispatcher", "third_party", "system", "unknown"]},
        "value_proposal": {
            "anyOf": [
                {"type": "null"},
                _obj(
                    {
                        "value": deepcopy(NON_NULL_VALUE),
                        "basis": {
                            "anyOf": [
                                _obj(
                                    {
                                        "kind": {"const": "literal"},
                                        "refs": _arr(text_ref, 0),
                                        "explanation": text_ref,
                                    }
                                ),
                                _obj(
                                    {
                                        "kind": {"const": "policy"},
                                        "refs": _arr(text_ref, 100, 1),
                                        "explanation": text_ref,
                                    }
                                ),
                            ]
                        },
                    }
                ),
            ]
        },
        "alternative": _obj(
            {
                "value": deepcopy(VALUE),
                "status": {"const": "unresolved_candidate"},
                "knowledge_rule_refs": {"$ref": "#/$defs/text_list"},
                "explanation": null_text_ref,
            }
        ),
        "claim_full": full,
        "claim_factual": factual,
        "claim_replacement": replacement,
        "claim_timed": timed,
    }
    return schema


ROWS_SCHEMA = build_rows_schema()
_ROWS_VALIDATOR = StrictValidator(ROWS_SCHEMA)

EXTRACTION_SYSTEM_PROMPT = (
    "你是119接警候选事实与操作提议器，只输出 extract_rows.1 JSON，不输出 Markdown 或思考过程。\n"
    "原话是唯一事件证据，保留否定、估计、转述与时间限定。严禁编造未提及的伤亡或将未知补写为 0。\n"
    "问句、假设和指令不得 ADD 为事实，只能作为 operation=null 的观察项保留。\n"
    "说错更正用 CORRECT；现实变化且有明确时间用 UPDATE_EVENT_STATE。\n"
    "说话人角色严格以 task_input.turns[].role 为准，不改写原话。\n"
    "结构铁律（必须严格满足）：\n"
    "1. 所有非替换型 claim（ADD 或 operation=null）的 subject_key 必须先在顶层 subjects[] 中声明，"
    "relation 不能为空；subjects[].evidence_turn_ids 应填写主体首次出现的 turn_id"
    "（避免晚于引用它的操作）。\n"
    "2. 仅 CORRECT / UPDATE_EVENT_STATE 的替换 claim 须将 subject_key、relation、scope 设为 null，"
    "且 target_claim_keys 只能引用前面已通过 ADD/CORRECT/UPDATE_EVENT_STATE 产生的 claim.key。\n"
    "   - ADD 的 operation.evidence_turn_ids 必须为空数组 []；\n"
    "   - CORRECT / UPDATE_EVENT_STATE / CONFIRM / RETRACT / LINK_CONFLICT 的 "
    "operation.evidence_turn_ids 必须填写触发该操作的最新轮次 turn_id（其 turn_index 不得早于 "
    "claim.evidence_turn_ids 及 target_claim_keys 的所有证据轮次，严禁填早期被更正的旧轮次）。\n"
    "3. context_required 默认填 false；仅当某条简短回答脱离上文问句无法独立理解时才填 true，"
    "且此时 evidence_turn_ids 必须同时包含问句与答句至少 2 个不同 turn_id。\n"
    "4. 所有 evidence_turn_ids 必须逐字使用 task_input.turns[].turn_id；"
    "knowledge_rule_refs / basis.refs 仅可引用 knowledge.policy_rules[].rule_id，无引用则填 []。\n"
    "5. 当 task_input.initial_report_profile == 'initial_fields.1' 时，需完整抽取各轮次中实际出现的"
    "初报要素（relation 使用 initial.alarm_time、initial.location、initial.incident、"
    "initial.trapped_count、initial.injured_count、initial.occupancy、initial.dispatch_force、"
    "initial.contact、initial.arrival，以及楼层 incident_floor）：\n"
    "   - 文本类初报字段的 value_proposal.value 须是所引原话逐字子串（basis.kind='literal'）；\n"
    "   - 纯整数类字段：incident_floor（如 4、5，地下室填 -1，严禁填 '4楼'/'5楼' 字符串）、"
    "initial.trapped_count 与 initial.injured_count（仅原话提及具体数字时填纯整数如 2、1，"
    "严禁填 '2人' 或原句字符串；不确定如“好像有2个人”设 epistemic='uncertain'；未提及不要抽取）。\n"
    "   - 预计到达（如“几分钟就到”）须设 epistemic='estimated'，绝不当作已到场。\n"
    "6. 顶层 issues 默认填 []；仅在整通对话无可抽取内容时填 NO_EXTRACTABLE_CONTENT。"
    "严禁将“未提及受伤人数/联系方式/到场时间”等正常缺失字段写入 issues"
    "（缺失字段由下游自动生成《重点待核》，写入 issues 会误拦其他事实准入）。"
)

_INTEGER_SLOT_RELATIONS = frozenset(
    {
        "incident_floor",
        "person_floor",
        "building_total_floors",
        "trapped_count",
        "inside_count",
        "evacuated_count",
        "rescued_count",
        "civilian_injured_count",
        "civilian_dead_count",
        "team_injured_count",
        "team_dead_count",
        "initial.trapped_count",
        "initial.injured_count",
    }
)


def _no_cycles(graph: dict[str, list[str]], label: str) -> None:
    done: set[str] = set()
    visiting: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            raise ValueError(f"{label}: cycle")
        if node in done:
            return
        visiting.add(node)
        for target in graph.get(node, []):
            visit(target)
        visiting.remove(node)
        done.add(node)

    for node in graph:
        visit(node)


def prepare_extraction_input(
    task_input: dict[str, Any],
    knowledge_json: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(model_view, compile_context)` for `extract_rows.1` extraction."""
    turn_ids = [turn["turn_id"] for turn in task_input["turns"]]
    view = {
        "view_version": "extract_model_view.5",
        "input_mode": "whole_call",
        "task_input": task_input,
        "knowledge": knowledge_json,
        "current_delta_turn_ids": turn_ids,
    }
    context = {
        "case": task_input["case"],
        "turns": task_input["turns"],
        "delta_turn_ids": turn_ids,
        "knowledge": knowledge_json,
    }
    return view, context


def quarantine_observation_targets(
    model: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Keep valid rows while holding operations that erroneously target observation-only rows."""
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    target_issues: list[dict[str, Any]] = []
    claimed: set[str] = set()
    produced: set[str] = set()
    observed: set[str] = set()

    for index, item in enumerate(model["items"], 1):
        claim, operation = item["claim"], item["operation"]
        key = claim["key"] if claim is not None else None
        if key is not None:
            if key in claimed:
                raise ValueError(f"duplicate row claim key: {key}")
            claimed.add(key)
        if operation is None:
            if key is not None:
                observed.add(key)
        else:
            invalid = set(operation["target_claim_keys"]) - produced
            if invalid:
                if not invalid <= observed:
                    raise ValueError(
                        "row operation target must be an explicitly produced earlier row"
                    )
                rejected.append({"row": index, "item": deepcopy(item)})
                target_issues.append(
                    {
                        "code": "OPERATION_TARGET_IS_OBSERVATION",
                        "description": (
                            f"Row {index} {operation['operation_type']} held (observation target)."
                        ),
                        "refs": [{"claim_key": t} for t in sorted(invalid)],
                    }
                )
                continue
            if key is not None:
                produced.add(key)
        kept.append(item)

    held_keys = {
        entry["item"]["claim"]["key"] for entry in rejected if entry["item"]["claim"] is not None
    }
    issues = [
        {**issue, "refs": refs}
        for issue in model["issues"]
        if (refs := [r for r in issue["refs"] if r.get("claim_key") not in held_keys])
        or not issue["refs"]
    ]
    return {**model, "items": kept, "issues": issues + target_issues}, rejected


def compile_extract_rows(
    rows_payload: dict[str, Any] | str,
    context: dict[str, Any],
    *,
    validate_schema: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile LLM `extract_rows.1` output directly into `extraction_proposal.1` + audit."""
    parsed = strict_json_loads(rows_payload) if isinstance(rows_payload, str) else rows_payload
    if validate_schema:
        try:
            _ROWS_VALIDATOR.validate(parsed)
        except ValidationError as exc:
            raise ValueError(f"extract_rows.1 schema violation: {exc.message}") from exc

    cleaned, quarantined = quarantine_observation_targets(parsed)
    turns = {t["turn_id"]: t for t in context["turns"]}
    delta = set(context["delta_turn_ids"])
    max_delta_turn = max(turns[tid]["turn_index"] for tid in delta)
    rules = {r["rule_id"] for r in context["knowledge"]["policy_rules"]}

    def _check_rules(refs: list[str]) -> None:
        if not set(refs) <= rules:
            raise ValueError("unknown knowledge rule reference")

    counters = {"s": 0, "e": 0, "c": 0, "o": 0}

    def allocate(kind: str) -> str:
        counters[kind] += 1
        return f"open1_{kind}_{counters[kind]:04d}"

    evidence_ids: dict[str, str] = {}
    evidence_list: list[dict[str, Any]] = []

    def ev_refs(turn_ids: list[str]) -> list[str]:
        refs: list[str] = []
        for tid in turn_ids:
            if tid not in turns:
                raise ValueError(f"unknown source turn_id: {tid}")
            if tid not in evidence_ids:
                turn = turns[tid]
                text = turn["text"]
                if not text or len(text) > 4000:
                    raise ValueError("whole-segment evidence empty or exceeds 4000 codepoints")
                eid = allocate("e")
                evidence_ids[tid] = eid
                end = len(text)
                evidence_list.append(
                    {
                        "temp_id": eid,
                        "turn_id": tid,
                        "quote": text,
                        "start": 0,
                        "end": end,
                        "location_status": "located",
                        "match_spans": [{"start": 0, "end": end}],
                        "turn_index": turn["turn_index"],
                        "source_kind": turn["role"],
                        "coordinate_system": "unicode_codepoint",
                    }
                )
            refs.append(evidence_ids[tid])
        return refs

    # 1. Subjects
    subjects_by_key: dict[str, dict[str, Any]] = {}
    subject_ids: dict[str, str] = {}
    for subj in cleaned["subjects"]:
        key = subj["key"]
        if key in subjects_by_key:
            raise ValueError(f"duplicate subject key: {key}")
        subjects_by_key[key] = subj
        subject_ids[key] = allocate("s")

    for subj in subjects_by_key.values():
        parent = subj["parent_key"]
        if parent is not None and parent not in subjects_by_key:
            raise ValueError(f"unknown parent subject: {parent}")
    _no_cycles(
        {
            k: [s["parent_key"]] if s["parent_key"] is not None else []
            for k, s in subjects_by_key.items()
        },
        "subject parent",
    )

    out_subjects = [
        {
            "temp_id": subject_ids[key],
            "subject_type": subj["subject_type"],
            "label": subj["label"],
            "parent_ref": None if subj["parent_key"] is None else subject_ids[subj["parent_key"]],
            "evidence_refs": ev_refs(subj["evidence_turn_ids"]),
            "proposal_status": "proposed",
        }
        for key, subj in subjects_by_key.items()
    ]

    # 2. Claims & Operations (items are already forward-ordered by quarantine_observation_targets)
    claim_ids: dict[str, str] = {}
    claim_identities: dict[str, dict[str, Any]] = {}
    claim_observed_turn: dict[str, int] = {}
    creators: dict[str, str] = {}  # claim_key -> op_temp_id
    op_sources: dict[str, list[str]] = {}  # op_temp_id -> closure of turn_ids
    op_observed_turn: dict[str, int] = {}
    out_candidates: list[dict[str, Any]] = []
    out_operations: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []

    def note(code: str, description: str, refs: list[str]) -> None:
        notes.append({"code": code, "description": description, "refs": refs})

    for item in cleaned["items"]:
        claim, op = item["claim"], item["operation"]
        cand_id: str | None = None
        cand_turn_ids: list[str] = []

        if claim is not None:
            ckey = claim["key"]
            cand_id = allocate("c")
            claim_ids[ckey] = cand_id
            cand_turn_ids = list(claim["evidence_turn_ids"])
            c_ev_refs = ev_refs(cand_turn_ids)
            if not any(tid in delta for tid in cand_turn_ids):
                raise ValueError("candidate lacks current delta evidence")

            is_replacement = op is not None and op["operation_type"] in {
                "CORRECT",
                "UPDATE_EVENT_STATE",
            }
            if is_replacement:
                identity = deepcopy(claim_identities[op["target_claim_keys"][0]])
            else:
                skey = claim["subject_key"]
                if skey not in subject_ids or claim["relation"] is None:
                    raise ValueError(
                        f"full claim {ckey!r} requires an explicitly declared subject_key in "
                        f"subjects[] and non-null relation (got subject_key={skey!r}, "
                        f"relation={claim['relation']!r}, declared_subjects={sorted(subject_ids)})"
                    )
                identity = {
                    "subject_ref": subject_ids[skey],
                    "relation": claim["relation"],
                    "scope": deepcopy(claim["scope"]),
                }
            claim_identities[ckey] = identity

            _check_rules(claim["knowledge_rule_refs"])
            vp = claim["value_proposal"]
            proposed_value = None if vp is None else deepcopy(vp["value"])
            basis = (
                {"kind": "none", "refs": [], "explanation": None}
                if vp is None
                else deepcopy(vp["basis"])
            )
            if basis["kind"] == "policy":
                _check_rules(basis["refs"])
            for alt in claim["normalization_candidates"]:
                _check_rules(alt["knowledge_rule_refs"])

            if claim["epistemic"] == "explicit_unknown" and proposed_value is not None:
                raise ValueError("explicit_unknown declaration requires null proposed value")
            if identity["relation"] in _INTEGER_SLOT_RELATIONS and proposed_value is not None:
                is_valid_range = (
                    isinstance(proposed_value, dict)
                    and proposed_value.get("kind") == "range"
                    and type(proposed_value.get("min")) is int
                    and type(proposed_value.get("max")) is int
                )
                if type(proposed_value) is not int and not is_valid_range:
                    raise ValueError(
                        f"claim {ckey!r} 的 relation={identity['relation']!r} 要求纯整数值"
                        f"（如 4、5、2，地下室用负整数），禁止填字符串 {proposed_value!r}"
                    )
            time_text = claim["time_text"]
            if time_text is not None and not any(
                time_text in turns[tid]["text"] for tid in cand_turn_ids
            ):
                raise ValueError("explicit valid time absent from cited source")

            primary_turn = turns[cand_turn_ids[0]]
            obs_turn = max(turns[tid]["turn_index"] for tid in cand_turn_ids)
            claim_observed_turn[ckey] = obs_turn

            if proposed_value is not None:
                note("NORMALIZATION_PENDING", "Proposed value remains pending admission", [cand_id])
            if claim["normalization_candidates"]:
                note(
                    "NORMALIZATION_CANDIDATES_PENDING",
                    "External candidates unresolved",
                    [cand_id],
                )
            if claim["speech_act"] not in ("statement", "answer"):
                note("NON_FACT_SPEECH_ACT", "Non-factual speech act retained", [cand_id])
            if primary_turn["role"] == "unknown":
                note("UNKNOWN_SOURCE", "Unresolved source retained", [cand_id])
            if claim["epistemic"] in ("uncertain", "explicit_unknown"):
                note("EPISTEMIC_UNRESOLVED", "Uncertainty/unknown retained", [cand_id])

            out_candidates.append(
                {
                    "temp_id": cand_id,
                    **identity,
                    "raw_value": primary_turn["text"],
                    "proposed_value": proposed_value,
                    "unit": claim["unit"],
                    "normalization_basis": basis,
                    "knowledge_rule_refs": list(claim["knowledge_rule_refs"]),
                    "normalization_candidates": deepcopy(claim["normalization_candidates"]),
                    "polarity": claim["polarity"],
                    "epistemic": claim["epistemic"],
                    "speech_act": claim["speech_act"],
                    "source_kind": primary_turn["role"],
                    "source_context": claim["source_context"],
                    "valid_time_status": "unspecified" if time_text is None else "explicit_text",
                    "valid_time_text": time_text,
                    "context_required": claim["context_required"],
                    "evidence_refs": c_ev_refs,
                    "observed_turn": obs_turn,
                    "observed_turn_basis": "max_evidence_turn",
                    "proposal_status": "proposed",
                }
            )

        if op is not None:
            op_id = allocate("o")
            op_type = op["operation_type"]
            cue_ids = list(op["evidence_turn_ids"])
            all_op_tids = list(cue_ids)
            if cand_turn_ids:
                all_op_tids.extend(cand_turn_ids)
            target_refs: list[str] = []
            deps: list[str] = []
            for tkey in op["target_claim_keys"]:
                target_refs.append(claim_ids[tkey])
                dep_op_id = creators[tkey]
                if dep_op_id not in deps:
                    deps.append(dep_op_id)
                all_op_tids.extend(op_sources[dep_op_id])

            all_op_tids = list(dict.fromkeys(all_op_tids))
            o_ev_refs = ev_refs(all_op_tids)

            if cue_ids:
                cue_cutoff = max(turns[tid]["turn_index"] for tid in cue_ids)
                if any(turns[tid]["turn_index"] > cue_cutoff for tid in all_op_tids):
                    latest_tid = max(all_op_tids, key=lambda tid: turns[tid]["turn_index"])
                    raise ValueError(
                        f"explicit operation cue precedes selected claim or dependency: "
                        f"{op_type} targeting {op['target_claim_keys']} has "
                        f"operation.evidence_turn_ids={cue_ids} (max turn_index={cue_cutoff}), "
                        f"must include latest turn_id {latest_tid!r} "
                        f"(turn_index={turns[latest_tid]['turn_index']})"
                    )
            if op_type != "NO_OP" and not any(tid in delta for tid in all_op_tids):
                raise ValueError("operation lacks current delta evidence")

            obs_turn = (
                max(turns[tid]["turn_index"] for tid in all_op_tids)
                if all_op_tids
                else max_delta_turn
            )
            if claim is not None and claim_observed_turn[claim["key"]] > obs_turn:
                raise ValueError("new candidate evidence occurs after operation")
            if any(claim_observed_turn[tkey] > obs_turn for tkey in op["target_claim_keys"]):
                raise ValueError("operation targets a future observation")
            if any(op_observed_turn[d] > obs_turn for d in deps):
                raise ValueError("operation depends on future observation")

            op_sources[op_id] = all_op_tids
            op_observed_turn[op_id] = obs_turn
            if claim is not None:
                creators[claim["key"]] = op_id
            if op_type == "LINK_CONFLICT":
                note(
                    "TARGET_ALIGNMENT_PENDING",
                    "Conflict targets require alignment at admission",
                    [op_id],
                )

            out_operations.append(
                {
                    "temp_id": op_id,
                    "operation_type": op_type,
                    "target_refs": target_refs,
                    "new_candidate_ref": cand_id,
                    "evidence_refs": o_ev_refs,
                    "depends_on": deps,
                    "time_relation": op["time_relation"],
                    "reason": op["reason"],
                    "observed_turn": obs_turn,
                    "observed_turn_basis": (
                        "max_evidence_turn" if all_op_tids else "max_delta_turn_for_no_op"
                    ),
                    "proposal_status": "proposed",
                }
            )

    # 3. Issues & review status
    resolved_issues: list[dict[str, Any]] = []
    for issue in cleaned["issues"]:
        refs: list[str] = []
        for ref in issue["refs"]:
            if "claim_key" in ref:
                ckey = ref["claim_key"]
                if ckey not in claim_ids:
                    raise ValueError(f"unknown issue claim_key: {ckey}")
                refs.append(claim_ids[ckey])
            else:
                skey = ref["subject_key"]
                if skey not in subject_ids:
                    raise ValueError(f"unknown issue subject_key: {skey}")
                refs.append(subject_ids[skey])
        resolved_issues.append(
            {"code": issue["code"], "description": issue["description"], "refs": refs}
        )

    if (
        not out_candidates
        and not out_operations
        and not any(i["code"] == "NO_EXTRACTABLE_CONTENT" for i in resolved_issues)
    ):
        raise ValueError("empty proposal needs explicit NO_EXTRACTABLE_CONTENT")

    combined: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for issue in resolved_issues + notes:
        sig = json.dumps(issue, sort_keys=True, ensure_ascii=False)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            combined.append(issue)

    flagged_refs = {ref for issue in combined for ref in issue["refs"]}
    for bucket in (out_subjects, out_candidates, out_operations):
        for rec in bucket:
            rec["review_status"] = (
                "needs_review" if rec["temp_id"] in flagged_refs else "pending_admission"
            )

    proposal = {
        "schema_version": "extraction_proposal.1",
        "status": "needs_review" if combined else "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": context["case"],
        "extraction_status": "complete",
        "completion_reason": None,
        "subjects": out_subjects,
        "evidence": evidence_list,
        "candidates": out_candidates,
        "operations": out_operations,
        "issues": combined,
        "error": None,
    }
    audit = {
        "model_transport": "extract_rows.1",
        "status": "expanded_and_checked",
        "rejected_observation_target_rows": quarantined,
    }
    return proposal, audit
