"""Single-pass LLM proposal compiler (`extract_rows.1` -> admission proposal).

Validates the LLM's `extract_rows.1` output once at the boundary, quarantines operations
targeting observation-only rows, verifies knowledge refs/integer slots/causal turns, and
materializes whole-turn evidence directly from `task_input["turns"]`.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from jsonschema import ValidationError

from fire_dispatch_agent.json_utils import StrictValidator, strict_json_loads


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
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


_TEXT = {"type": "string", "minLength": 1, "maxLength": 4000}
_ID = {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$"}
_NON_NULL = {
    "anyOf": [
        _TEXT,
        {"type": "number"},
        {"type": "integer"},
        {"type": "boolean"},
        {"type": "object"},
        {"type": "array"},
    ]
}
_ANY_VAL = {"anyOf": [{"type": "null"}, *_NON_NULL["anyOf"]]}


def build_rows_schema() -> dict[str, Any]:
    """Construct the `$defs`-compact `extract_rows.1` JSON Schema."""
    id_ref, text_ref = {"$ref": "#/$defs/id"}, {"$ref": "#/$defs/text"}
    null_id, null_text = {"$ref": "#/$defs/null_id"}, {"$ref": "#/$defs/null_text"}

    base_claim = _obj(
        {
            "key": id_ref,
            "subject_key": null_id,
            "relation": null_text,
            "scope": null_text,
            "value_proposal": {"$ref": "#/$defs/value_proposal"},
            "unit": null_text,
            "normalization_candidates": _arr({"$ref": "#/$defs/alternative"}),
            "knowledge_rule_refs": {"$ref": "#/$defs/text_list"},
            "polarity": {"enum": ["positive", "negative", "undetermined"]},
            "epistemic": {"enum": ["asserted", "estimated", "uncertain", "explicit_unknown"]},
            "speech_act": {
                "enum": ["statement", "answer", "question", "hypothesis", "instruction"]
            },
            "source_kind": {"enum": ["caller", "dispatcher", "third_party", "system", "unknown"]},
            "source_context": null_text,
            "time_text": null_text,
            "context_required": {"type": "boolean"},
            "evidence_turn_ids": {"$ref": "#/$defs/ev_req"},
        }
    )

    def _claim(**overrides: Any) -> dict[str, Any]:
        c = deepcopy(base_claim)
        c["properties"].update(overrides)
        return c

    def _op(kind: str, tgt_ref: str, ev_ref: str, time_rel: str) -> dict[str, Any]:
        return _obj(
            {
                "operation_type": {"const": kind},
                "target_claim_keys": {"$ref": f"#/$defs/{tgt_ref}"},
                "evidence_turn_ids": {"$ref": f"#/$defs/{ev_ref}"},
                "time_relation": {"const": time_rel},
                "reason": text_ref if kind == "NO_OP" else null_text,
            }
        )

    factual_act = {"enum": ["statement", "answer"]}
    alternatives = [
        _obj({"claim": {"$ref": "#/$defs/claim_full"}, "operation": {"type": "null"}}),
        _obj(
            {
                "claim": {"$ref": "#/$defs/claim_factual"},
                "operation": _op("ADD", "tgt_0", "ev_empty", "not_applicable"),
            }
        ),
        _obj(
            {
                "claim": {"$ref": "#/$defs/claim_repl"},
                "operation": _op("CORRECT", "tgt_1", "ev_req", "same_scope"),
            }
        ),
        _obj(
            {
                "claim": {"$ref": "#/$defs/claim_timed"},
                "operation": _op("UPDATE_EVENT_STATE", "tgt_1", "ev_req", "later_state"),
            }
        ),
        _obj(
            {
                "claim": {"type": "null"},
                "operation": _op("CONFIRM", "tgt_1", "ev_req", "not_applicable"),
            }
        ),
        _obj(
            {
                "claim": {"type": "null"},
                "operation": _op("RETRACT", "tgt_1", "ev_req", "not_applicable"),
            }
        ),
        _obj(
            {
                "claim": {"type": "null"},
                "operation": _op("LINK_CONFLICT", "tgt_2p", "ev_req", "same_scope"),
            }
        ),
        _obj(
            {
                "claim": {"type": "null"},
                "operation": _op("NO_OP", "tgt_0", "ev_opt", "not_applicable"),
            }
        ),
    ]

    schema = _obj(
        {
            "transport_version": {"const": "extract_rows.1"},
            "subjects": _arr(
                _obj(
                    {
                        "key": id_ref,
                        "subject_type": text_ref,
                        "label": text_ref,
                        "parent_key": null_id,
                        "evidence_turn_ids": {"$ref": "#/$defs/ev_opt"},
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
                            {"anyOf": [_obj({"claim_key": id_ref}), _obj({"subject_key": id_ref})]}
                        ),
                    }
                )
            ),
        }
    )
    schema["$defs"] = {
        "id": _ID,
        "text": _TEXT,
        "null_id": {"anyOf": [id_ref, {"type": "null"}]},
        "null_text": {"anyOf": [text_ref, {"type": "null"}]},
        "text_list": _arr(text_ref),
        "ev_req": _arr(id_ref, 200, 1),
        "ev_opt": _arr(id_ref, 200, 0),
        "ev_empty": _arr(id_ref, 0, 0),
        "tgt_0": _arr(id_ref, 0, 0),
        "tgt_1": _arr(id_ref, 1, 1),
        "tgt_2p": _arr(id_ref, 100, 2),
        "value_proposal": {
            "anyOf": [
                {"type": "null"},
                _obj(
                    {
                        "value": _NON_NULL,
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
                "value": _ANY_VAL,
                "status": {"const": "unresolved_candidate"},
                "knowledge_rule_refs": {"$ref": "#/$defs/text_list"},
                "explanation": null_text,
            }
        ),
        "claim_full": _claim(subject_key=id_ref, relation=text_ref),
        "claim_factual": _claim(subject_key=id_ref, relation=text_ref, speech_act=factual_act),
        "claim_repl": _claim(
            subject_key={"type": "null"},
            relation={"type": "null"},
            scope={"type": "null"},
            speech_act=factual_act,
        ),
        "claim_timed": _claim(
            subject_key={"type": "null"},
            relation={"type": "null"},
            scope={"type": "null"},
            speech_act=factual_act,
            time_text=text_ref,
        ),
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
    "严禁将“未提及受伤人数/联系方式/到场时间”等正常缺失字段写入 issues。"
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


def _check_acyclic(parents: dict[str, str | None]) -> None:
    done, visiting = set(), set()

    def visit(node: str) -> None:
        if node in visiting:
            raise ValueError(f"subject parent cycle at {node}")
        if node in done:
            return
        visiting.add(node)
        if (parent := parents.get(node)) is not None:
            visit(parent)
        visiting.remove(node)
        done.add(node)

    for k in parents:
        visit(k)


def prepare_extraction_input(
    task_input: dict[str, Any], knowledge_json: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    turn_ids = [t["turn_id"] for t in task_input["turns"]]
    view = {
        "view_version": "extract_model_view.5",
        "input_mode": "whole_call",
        "task_input": task_input,
        "knowledge": knowledge_json,
        "current_delta_turn_ids": turn_ids,
    }
    ctx = {
        "case": task_input["case"],
        "turns": task_input["turns"],
        "delta_turn_ids": turn_ids,
        "knowledge": knowledge_json,
    }
    return view, ctx


def quarantine_observation_targets(
    model: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Hold operations that mistakenly target observation-only rows while keeping valid rows."""
    kept, rejected, target_issues = [], [], []
    claimed, produced, observed = set(), set(), set()

    for idx, item in enumerate(model["items"], 1):
        claim, op = item["claim"], item["operation"]
        key = claim["key"] if claim is not None else None
        if key is not None:
            if key in claimed:
                raise ValueError(f"duplicate row claim key: {key}")
            claimed.add(key)
        if op is None:
            if key is not None:
                observed.add(key)
        else:
            invalid = set(op["target_claim_keys"]) - produced
            if invalid:
                if not invalid <= observed:
                    raise ValueError(
                        "row operation target must be an explicitly produced earlier row"
                    )
                rejected.append({"row": idx, "item": deepcopy(item)})
                target_issues.append(
                    {
                        "code": "OPERATION_TARGET_IS_OBSERVATION",
                        "description": (
                            f"Row {idx} {op['operation_type']} held (observation target)."
                        ),
                        "refs": [{"claim_key": t} for t in sorted(invalid)],
                    }
                )
                continue
            if key is not None:
                produced.add(key)
        kept.append(item)

    held = {e["item"]["claim"]["key"] for e in rejected if e["item"]["claim"] is not None}
    issues = [
        {**i, "refs": refs}
        for i in model["issues"]
        if (refs := [r for r in i["refs"] if r.get("claim_key") not in held]) or not i["refs"]
    ]
    return {**model, "items": kept, "issues": issues + target_issues}, rejected


def compile_extract_rows(
    rows_payload: dict[str, Any] | str,
    context: dict[str, Any],
    *,
    validate_schema: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate LLM `extract_rows.1` once at the boundary and compile into admission proposal."""
    parsed = strict_json_loads(rows_payload) if isinstance(rows_payload, str) else rows_payload
    if validate_schema:
        try:
            _ROWS_VALIDATOR.validate(parsed)
        except ValidationError as exc:
            raise ValueError(f"extract_rows.1 schema violation: {exc.message}") from exc

    cleaned, quarantined = quarantine_observation_targets(parsed)
    turns = {t["turn_id"]: t for t in context["turns"]}
    max_delta_turn = max(turns[tid]["turn_index"] for tid in context["delta_turn_ids"])
    rules = {r["rule_id"] for r in context["knowledge"]["policy_rules"]}

    def _check_rules(refs: list[str]) -> None:
        if not set(refs) <= rules:
            raise ValueError("unknown knowledge rule reference")

    counters = {"s": 0, "e": 0, "c": 0, "o": 0}

    def alloc(kind: str) -> str:
        counters[kind] += 1
        return f"open1_{kind}_{counters[kind]:04d}"

    ev_ids: dict[str, str] = {}
    evidence_list: list[dict[str, Any]] = []

    def ev_refs(turn_ids: list[str]) -> list[str]:
        refs: list[str] = []
        for tid in turn_ids:
            if tid not in turns:
                raise ValueError(f"unknown source turn_id: {tid}")
            if tid not in ev_ids:
                turn = turns[tid]
                text = turn["text"]
                eid = alloc("e")
                ev_ids[tid] = eid
                evidence_list.append(
                    {
                        "temp_id": eid,
                        "turn_id": tid,
                        "quote": text,
                        "start": 0,
                        "end": len(text),
                        "location_status": "located",
                        "turn_index": turn["turn_index"],
                        "source_kind": turn["role"],
                    }
                )
            refs.append(ev_ids[tid])
        return refs

    # 1. Subjects
    subjects_by_key: dict[str, dict[str, Any]] = {}
    subject_ids: dict[str, str] = {}
    for subj in cleaned["subjects"]:
        k = subj["key"]
        if k in subjects_by_key:
            raise ValueError(f"duplicate subject key: {k}")
        subjects_by_key[k] = subj
        subject_ids[k] = alloc("s")
    for subj in subjects_by_key.values():
        if subj["parent_key"] is not None and subj["parent_key"] not in subjects_by_key:
            raise ValueError(f"unknown parent subject: {subj['parent_key']}")
    _check_acyclic({k: s["parent_key"] for k, s in subjects_by_key.items()})

    out_subjects = [
        {
            "temp_id": subject_ids[k],
            "subject_type": s["subject_type"],
            "label": s["label"],
            "parent_ref": None if s["parent_key"] is None else subject_ids[s["parent_key"]],
            "evidence_refs": ev_refs(s["evidence_turn_ids"]),
        }
        for k, s in subjects_by_key.items()
    ]

    # 2. Claims & Operations
    claim_ids: dict[str, str] = {}
    claim_identities: dict[str, dict[str, Any]] = {}
    claim_obs_turn: dict[str, int] = {}
    creators: dict[str, str] = {}
    op_sources: dict[str, list[str]] = {}
    out_candidates: list[dict[str, Any]] = []
    out_operations: list[dict[str, Any]] = []

    for item in cleaned["items"]:
        claim, op = item["claim"], item["operation"]
        cand_id: str | None = None
        cand_tids: list[str] = []

        if claim is not None:
            ckey = claim["key"]
            cand_id = alloc("c")
            claim_ids[ckey] = cand_id
            cand_tids = list(claim["evidence_turn_ids"])
            c_ev_refs = ev_refs(cand_tids)

            if op is not None and op["operation_type"] in {"CORRECT", "UPDATE_EVENT_STATE"}:
                identity = deepcopy(claim_identities[op["target_claim_keys"][0]])
            else:
                skey = claim["subject_key"]
                if skey not in subject_ids or claim["relation"] is None:
                    raise ValueError(
                        f"full claim {ckey!r} requires declared subject_key and non-null relation "
                        f"(got subject_key={skey!r}, declared={sorted(subject_ids)})"
                    )
                identity = {
                    "subject_ref": subject_ids[skey],
                    "relation": claim["relation"],
                    "scope": deepcopy(claim["scope"]),
                }
            claim_identities[ckey] = identity

            _check_rules(claim["knowledge_rule_refs"])
            vp = claim["value_proposal"]
            val = None if vp is None else deepcopy(vp["value"])
            basis = (
                {"kind": "none", "refs": [], "explanation": None}
                if vp is None
                else deepcopy(vp["basis"])
            )
            if basis["kind"] == "policy":
                _check_rules(basis["refs"])
            for alt in claim["normalization_candidates"]:
                _check_rules(alt["knowledge_rule_refs"])

            if claim["epistemic"] == "explicit_unknown" and val is not None:
                raise ValueError("explicit_unknown declaration requires null proposed value")
            if identity["relation"] in _INTEGER_SLOT_RELATIONS and val is not None:
                is_range = (
                    isinstance(val, dict)
                    and val.get("kind") == "range"
                    and type(val.get("min")) is int
                    and type(val.get("max")) is int
                )
                if type(val) is not int and not is_range:
                    raise ValueError(
                        f"claim {ckey!r} 的 relation={identity['relation']!r} 要求纯整数值"
                        f"（如 4、5、2，地下室用负整数），禁止填字符串 {val!r}"
                    )
            time_text = claim["time_text"]
            if time_text is not None and not any(time_text in turns[t]["text"] for t in cand_tids):
                raise ValueError("explicit valid time absent from cited source")

            primary = turns[cand_tids[0]]
            obs_turn = max(turns[t]["turn_index"] for t in cand_tids)
            claim_obs_turn[ckey] = obs_turn
            out_candidates.append(
                {
                    "temp_id": cand_id,
                    **identity,
                    "raw_value": primary["text"],
                    "proposed_value": val,
                    "unit": claim["unit"],
                    "normalization_basis": basis,
                    "knowledge_rule_refs": list(claim["knowledge_rule_refs"]),
                    "normalization_candidates": deepcopy(claim["normalization_candidates"]),
                    "polarity": claim["polarity"],
                    "epistemic": claim["epistemic"],
                    "speech_act": claim["speech_act"],
                    "source_kind": primary["role"],
                    "source_context": claim["source_context"],
                    "valid_time_status": "unspecified" if time_text is None else "explicit_text",
                    "valid_time_text": time_text,
                    "context_required": claim["context_required"],
                    "evidence_refs": c_ev_refs,
                    "observed_turn": obs_turn,
                }
            )

        if op is not None:
            op_id, op_type = alloc("o"), op["operation_type"]
            cue_ids = list(op["evidence_turn_ids"])
            all_tids = list(cue_ids) + list(cand_tids)
            target_refs, deps = [], []
            for tkey in op["target_claim_keys"]:
                target_refs.append(claim_ids[tkey])
                dep_id = creators[tkey]
                if dep_id not in deps:
                    deps.append(dep_id)
                all_tids.extend(op_sources[dep_id])
            all_tids = list(dict.fromkeys(all_tids))
            o_ev_refs = ev_refs(all_tids)

            if cue_ids:
                cutoff = max(turns[t]["turn_index"] for t in cue_ids)
                if any(turns[t]["turn_index"] > cutoff for t in all_tids):
                    latest = max(all_tids, key=lambda t: turns[t]["turn_index"])
                    raise ValueError(
                        f"{op_type} targeting {op['target_claim_keys']} has "
                        f"operation.evidence_turn_ids={cue_ids} (max turn_index={cutoff}), "
                        f"must include latest turn_id {latest!r} "
                        f"(turn_index={turns[latest]['turn_index']})"
                    )

            obs_turn = max(turns[t]["turn_index"] for t in all_tids) if all_tids else max_delta_turn
            op_sources[op_id] = all_tids
            if claim is not None:
                creators[claim["key"]] = op_id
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
                }
            )

    resolved_issues: list[dict[str, Any]] = []
    for issue in cleaned["issues"]:
        refs: list[str] = []
        for ref in issue["refs"]:
            if "claim_key" in ref:
                if ref["claim_key"] not in claim_ids:
                    raise ValueError(f"unknown issue claim_key: {ref['claim_key']}")
                refs.append(claim_ids[ref["claim_key"]])
            else:
                if ref["subject_key"] not in subject_ids:
                    raise ValueError(f"unknown issue subject_key: {ref['subject_key']}")
                refs.append(subject_ids[ref["subject_key"]])
        resolved_issues.append(
            {"code": issue["code"], "description": issue["description"], "refs": refs}
        )

    if (
        not out_candidates
        and not out_operations
        and not any(i["code"] == "NO_EXTRACTABLE_CONTENT" for i in resolved_issues)
    ):
        raise ValueError("empty proposal needs explicit NO_EXTRACTABLE_CONTENT")

    proposal = {
        "schema_version": "extraction_proposal.1",
        "case_ref": context["case"],
        "subjects": out_subjects,
        "evidence": evidence_list,
        "candidates": out_candidates,
        "operations": out_operations,
        "issues": resolved_issues,
    }
    return proposal, {
        "model_transport": "extract_rows.1",
        "rejected_observation_target_rows": quarantined,
    }
