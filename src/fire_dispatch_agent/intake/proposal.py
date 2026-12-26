"""Knowledge-augmented open proposal compiler (`extract_rows.1` -> `extraction_proposal.1/.2`).

Pure-Python open-proposal compilation pipeline:
- Validates `task_input` & `knowledge_json` boundaries
- Quarantines operations targeting non-factual observations instead of fabricating facts
- Expands `extract_rows.1` -> `extract_flat.1` -> `extract_actions.3` -> `extraction_proposal.1`
- Binds `source_kind` strictly to registered `task_input.turns[].role`
- Computes exact Unicode codepoint coordinates (`start`, `end`, `match_spans`)
- Enforces operation causal boundaries and DAG acyclicity
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from typing import Any

from fire_dispatch_agent.admission.contracts import strict_json_loads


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
NULL_TEXT = {"anyOf": [TEXT, {"type": "null"}]}
NULL_ID = {"anyOf": [IDENTIFIER, {"type": "null"}]}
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

EVIDENCE_SCHEMA = _obj({"turn_id": IDENTIFIER, "quote": TEXT})
SUBJECT_REFERENCE = {"anyOf": [_obj({"subject_id": IDENTIFIER}), _obj({"subject_key": IDENTIFIER})]}
SUBJECT_SCHEMA = _obj(
    {
        "key": IDENTIFIER,
        "subject_type": TEXT,
        "label": TEXT,
        "parent": {"anyOf": [SUBJECT_REFERENCE, {"type": "null"}]},
        "evidence": _arr(EVIDENCE_SCHEMA, 200),
    }
)
TARGET_SCHEMA = {"anyOf": [_obj({"fact_id": IDENTIFIER}), _obj({"claim_key": IDENTIFIER})]}
ISSUE_REF_SCHEMA = {
    "anyOf": [
        _obj({key: IDENTIFIER}) for key in ("fact_id", "claim_key", "subject_id", "subject_key")
    ]
}
NORMALIZATION_SCHEMA = _obj(
    {
        "kind": {"enum": ["none", "literal", "policy"]},
        "refs": _arr(TEXT),
        "explanation": NULL_TEXT,
    }
)
NORMALIZATION_CANDIDATE_SCHEMA = _obj(
    {
        "value": VALUE,
        "status": {"const": "unresolved_candidate"},
        "knowledge_rule_refs": _arr(TEXT),
        "explanation": NULL_TEXT,
    }
)

CLAIM_VALUE_PROPERTIES: dict[str, Any] = {
    "key": IDENTIFIER,
    "raw_value": TEXT,
    "proposed_value": VALUE,
    "unit": NULL_TEXT,
    "normalization_basis": NORMALIZATION_SCHEMA,
    "knowledge_rule_refs": _arr(TEXT),
    "normalization_candidates": _arr(NORMALIZATION_CANDIDATE_SCHEMA),
    "polarity": {"enum": ["positive", "negative", "undetermined"]},
    "epistemic": {"enum": ["asserted", "estimated", "uncertain", "explicit_unknown"]},
    "speech_act": {"enum": ["statement", "answer", "question", "hypothesis", "instruction"]},
    "source_kind": {"enum": ["caller", "dispatcher", "third_party", "system", "unknown"]},
    "source_context": NULL_TEXT,
    "valid_time_status": {"enum": ["unspecified", "explicit_text"]},
    "valid_time_text": NULL_TEXT,
    "context_required": {"type": "boolean"},
    "evidence": _arr(EVIDENCE_SCHEMA, 200, 1),
}
CLAIM_SCHEMA = _obj(
    {
        **CLAIM_VALUE_PROPERTIES,
        "subject": {"anyOf": [SUBJECT_REFERENCE, _obj({"new_subject": SUBJECT_SCHEMA})]},
        "relation": TEXT,
        "scope": NULL_TEXT,
    }
)
REPLACEMENT_SCHEMA = _obj(CLAIM_VALUE_PROPERTIES)
OPERATION_ENUM = {
    "enum": ["ADD", "CONFIRM", "CORRECT", "RETRACT", "UPDATE_EVENT_STATE", "LINK_CONFLICT", "NO_OP"]
}
TIME_REL_ENUM = {"enum": ["not_applicable", "same_scope", "later_state", "unresolved"]}
ACTION_SCHEMA = _obj(
    {
        "operation_type": OPERATION_ENUM,
        "targets": _arr(TARGET_SCHEMA),
        "evidence": _arr(EVIDENCE_SCHEMA, 200),
        "time_relation": TIME_REL_ENUM,
        "reason": NULL_TEXT,
        "change": {
            "anyOf": [
                _obj({"new_claim": CLAIM_SCHEMA}),
                _obj({"replacement": REPLACEMENT_SCHEMA}),
                {"type": "null"},
            ]
        },
    }
)
ACTIONS_SCHEMA = _obj(
    {
        "transport_version": {"const": "extract_actions.3"},
        "extraction_status": {"enum": ["complete", "incomplete"]},
        "completion_reason": NULL_TEXT,
        "auxiliary_subjects": _arr(SUBJECT_SCHEMA),
        "observations": _arr(CLAIM_SCHEMA),
        "actions": _arr(ACTION_SCHEMA),
        "issues": _arr(_obj({"code": TEXT, "description": TEXT, "refs": _arr(ISSUE_REF_SCHEMA)})),
    },
    [
        "transport_version",
        "extraction_status",
        "completion_reason",
        "observations",
        "actions",
        "issues",
    ],
)

CANDIDATE_PROPERTIES = {
    k: v for k, v in CLAIM_VALUE_PROPERTIES.items() if k not in ("key", "evidence")
}
CANDIDATE_PROPERTIES.update(
    temp_id=IDENTIFIER,
    subject_ref=IDENTIFIER,
    relation=TEXT,
    scope=NULL_TEXT,
    evidence_refs=_arr(IDENTIFIER, 200, 1),
)
BATCH_SCHEMA = _obj(
    {
        "extraction_status": {"enum": ["complete", "incomplete"]},
        "completion_reason": NULL_TEXT,
        "subjects": _arr(
            _obj(
                {
                    "temp_id": IDENTIFIER,
                    "subject_type": TEXT,
                    "label": TEXT,
                    "parent_ref": NULL_ID,
                    "evidence_refs": _arr(IDENTIFIER, 200),
                }
            )
        ),
        "evidence": _arr(_obj({"temp_id": IDENTIFIER, "turn_id": IDENTIFIER, "quote": TEXT}), 200),
        "candidates": _arr(_obj(CANDIDATE_PROPERTIES)),
        "operations": _arr(
            _obj(
                {
                    "temp_id": IDENTIFIER,
                    "operation_type": OPERATION_ENUM,
                    "target_refs": _arr(IDENTIFIER),
                    "new_candidate_ref": NULL_ID,
                    "evidence_refs": _arr(IDENTIFIER, 200),
                    "depends_on": _arr(IDENTIFIER),
                    "time_relation": TIME_REL_ENUM,
                    "reason": NULL_TEXT,
                }
            )
        ),
        "issues": _arr(_obj({"code": TEXT, "description": TEXT, "refs": _arr(IDENTIFIER)})),
    }
)

_FLAT_BASIS = {
    "anyOf": [
        _obj({"kind": {"const": "literal"}, "refs": _arr(TEXT, 0), "explanation": TEXT}),
        _obj({"kind": {"const": "policy"}, "refs": _arr(TEXT, 100, 1), "explanation": TEXT}),
    ]
}
_FLAT_VALUE_PROPOSAL = {
    "anyOf": [{"type": "null"}, _obj({"value": NON_NULL_VALUE, "basis": _FLAT_BASIS})]
}
_FLAT_ALTERNATIVE = _obj(
    {
        "value": VALUE,
        "status": {"const": "unresolved_candidate"},
        "knowledge_rule_refs": _arr(TEXT),
        "explanation": NULL_TEXT,
    }
)
FLAT_SCHEMA = _obj(
    {
        "transport_version": {"const": "extract_flat.1"},
        "subjects": _arr(
            _obj(
                {
                    "key": IDENTIFIER,
                    "subject_type": TEXT,
                    "label": TEXT,
                    "parent_key": NULL_ID,
                    "evidence_turn_ids": _arr(IDENTIFIER, 200),
                }
            )
        ),
        "claims": _arr(
            _obj(
                {
                    "key": IDENTIFIER,
                    "subject_key": NULL_ID,
                    "relation": NULL_TEXT,
                    "scope": NULL_TEXT,
                    "value_proposal": _FLAT_VALUE_PROPOSAL,
                    "unit": NULL_TEXT,
                    "normalization_candidates": _arr(_FLAT_ALTERNATIVE),
                    "knowledge_rule_refs": _arr(TEXT),
                    "polarity": {"enum": ["positive", "negative", "undetermined"]},
                    "epistemic": {
                        "enum": ["asserted", "estimated", "uncertain", "explicit_unknown"]
                    },
                    "speech_act": {
                        "enum": ["statement", "answer", "question", "hypothesis", "instruction"]
                    },
                    "source_kind": {
                        "enum": ["caller", "dispatcher", "third_party", "system", "unknown"]
                    },
                    "source_context": NULL_TEXT,
                    "time_text": NULL_TEXT,
                    "context_required": {"type": "boolean"},
                    "evidence_turn_ids": _arr(IDENTIFIER, 200, 1),
                }
            )
        ),
        "observation_keys": _arr(IDENTIFIER),
        "operations": _arr(
            _obj(
                {
                    "operation_type": OPERATION_ENUM,
                    "target_claim_keys": _arr(IDENTIFIER),
                    "new_claim_key": NULL_ID,
                    "evidence_turn_ids": _arr(IDENTIFIER, 200),
                    "time_relation": TIME_REL_ENUM,
                    "reason": NULL_TEXT,
                }
            )
        ),
        "issues": _arr(
            _obj(
                {
                    "code": TEXT,
                    "description": TEXT,
                    "refs": _arr(
                        {
                            "anyOf": [
                                _obj({"claim_key": IDENTIFIER}),
                                _obj({"subject_key": IDENTIFIER}),
                            ]
                        }
                    ),
                }
            )
        ),
    }
)


def build_rows_schema() -> dict[str, Any]:
    """Construct the strict `extract_rows.1` JSON Schema using `$defs` to keep prompts compact."""
    id_ref = {"$ref": "#/$defs/id"}
    text_ref = {"$ref": "#/$defs/text"}
    null_id_ref = {"$ref": "#/$defs/null_id"}
    null_text_ref = {"$ref": "#/$defs/null_text"}

    def _ref_arr(item: dict[str, Any], maximum: int = 100, minimum: int = 0) -> dict[str, Any]:
        return {
            "type": "array",
            "items": item,
            "minItems": minimum,
            "maxItems": maximum,
            "uniqueItems": True,
        }

    claim_base = _obj(
        {
            "key": id_ref,
            "subject_key": null_id_ref,
            "relation": null_text_ref,
            "scope": null_text_ref,
            "value_proposal": {"$ref": "#/$defs/value_proposal"},
            "unit": null_text_ref,
            "normalization_candidates": _ref_arr({"$ref": "#/$defs/alternative"}),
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
        if kind == "ADD":
            ev_ref = {"$ref": "#/$defs/ev_ids_empty"}
        elif cue_required:
            ev_ref = {"$ref": "#/$defs/ev_ids_req"}
        else:
            ev_ref = {"$ref": "#/$defs/ev_ids_opt"}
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
            "subjects": _ref_arr(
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
            "issues": _ref_arr(
                _obj(
                    {
                        "code": text_ref,
                        "description": text_ref,
                        "refs": _ref_arr(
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
        "text_list": _ref_arr(text_ref),
        "ev_ids_req": _ref_arr(id_ref, 200, 1),
        "ev_ids_opt": _ref_arr(id_ref, 200, 0),
        "ev_ids_empty": _ref_arr(id_ref, 0, 0),
        "tgt_0": _ref_arr(id_ref, 0, 0),
        "tgt_1": _ref_arr(id_ref, 1, 1),
        "tgt_2plus": _ref_arr(id_ref, 100, 2),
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
                                        "refs": _ref_arr(text_ref, 0),
                                        "explanation": text_ref,
                                    }
                                ),
                                _obj(
                                    {
                                        "kind": {"const": "policy"},
                                        "refs": _ref_arr(text_ref, 100, 1),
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
    "3. context_required 默认填 false；仅当某条简短回答脱离上文问句无法独立理解时才填 true，"
    "且此时 evidence_turn_ids 必须同时包含问句与答句至少 2 个不同 turn_id。\n"
    "4. 所有 evidence_turn_ids 必须逐字使用 task_input.turns[].turn_id；"
    "knowledge_rule_refs / basis.refs 仅可引用 knowledge.policy_rules[].rule_id，无引用则填 []。\n"
    "5. 当 task_input.initial_report_profile == 'initial_fields.1' 时，需完整抽取各轮次中实际出现的"
    "初报要素（relation 使用 initial.alarm_time、initial.location、initial.incident、"
    "initial.trapped_count、initial.injured_count、initial.occupancy、initial.dispatch_force、"
    "initial.contact、initial.arrival，以及楼层 incident_floor）：\n"
    "   - 文本类初报字段的 value_proposal.value 须是所引原话逐字子串（basis.kind='literal'）；\n"
    "   - 人数类（initial.trapped_count / initial.injured_count）仅在原话提及具体数字时抽取整数，"
    "不确定的估计（如“好像有2个人”）设 epistemic='uncertain'；未提及则不要抽取。\n"
    "   - 预计到达（如“几分钟就到”）须设 epistemic='estimated'，绝不当作已到场。"
)


def check_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
    *,
    root: dict[str, Any] | None = None,
) -> None:
    """Strict structural checker matching the original open-proposal compiler."""
    root_schema = schema if root is None else root
    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{path}: unsupported $ref")
        target: Any = root_schema
        for part in ref[2:].split("/"):
            target = target[part]
        check_schema(value, target, path, root=root_schema)
        return
    if "anyOf" in schema:
        for alt in schema["anyOf"]:
            try:
                check_schema(value, alt, path, root=root_schema)
                return
            except ValueError:
                pass
        raise ValueError(f"{path}: no allowed type/shape")
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"{path}: bad const")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: unknown enum")
    typ = schema.get("type")
    good = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": type(value) is int,
        "number": type(value) in (int, float) and (type(value) is int or math.isfinite(value)),
        "boolean": type(value) is bool,
        "null": value is None,
    }
    if typ and not good.get(typ, False):
        raise ValueError(f"{path}: wrong type")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if not set(schema.get("required", [])) <= set(value):
            raise ValueError(f"{path}: missing required keys")
        if schema.get("additionalProperties") is False and set(value) - set(props):
            raise ValueError(f"{path}: unknown keys")
        for key, item in value.items():
            if key in props:
                check_schema(item, props[key], f"{path}.{key}", root=root_schema)
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 100000):
            raise ValueError(f"{path}: array size")
        if schema.get("uniqueItems") and len(
            {json.dumps(x, sort_keys=True, ensure_ascii=False) for x in value}
        ) != len(value):
            raise ValueError(f"{path}: duplicate array value")
        for idx, item in enumerate(value):
            check_schema(item, schema.get("items", {}), f"{path}[{idx}]", root=root_schema)
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 1000000):
            raise ValueError(f"{path}: string length")
        if schema.get("pattern") and not re.fullmatch(schema["pattern"], value):
            raise ValueError(f"{path}: string pattern")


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
    """Validate task_input & knowledge_json and build `(model_view, compile_context)`."""
    if not isinstance(task_input, dict) or not isinstance(knowledge_json, dict):
        raise ValueError("task_input and knowledge_json must be JSON objects")
    case = task_input.get("case")
    turns = task_input.get("turns")
    if (
        not isinstance(case, dict)
        or type(case.get("cutoff_turn")) is not int
        or case["cutoff_turn"] < 1
    ):
        raise ValueError("task_input.case.cutoff_turn must be a positive integer")
    if not isinstance(turns, list) or not turns:
        raise ValueError("task_input.turns must be a non-empty list")

    cutoff = case["cutoff_turn"]
    turn_ids: list[str] = []
    seen_turns: set[str] = set()
    last_idx = 0
    for turn in turns:
        tid = turn.get("turn_id")
        idx = turn.get("turn_index")
        if (
            not isinstance(tid, str)
            or not tid
            or not isinstance(turn.get("text"), str)
            or not turn["text"]
        ):
            raise ValueError("Each turn requires non-empty turn_id and text")
        if type(idx) is not int or not (last_idx < idx <= cutoff):
            raise ValueError("Turn indices must strictly increase within cutoff_turn")
        if tid in seen_turns:
            raise ValueError(f"Duplicate turn_id: {tid}")
        seen_turns.add(tid)
        turn_ids.append(tid)
        last_idx = idx
    if last_idx != cutoff:
        raise ValueError("Last turn_index must equal case.cutoff_turn")

    if set(knowledge_json) != {"policy_rules", "knowledge_refs"}:
        raise ValueError("knowledge_json must contain only policy_rules and knowledge_refs")
    rule_ids = [r["rule_id"] for r in knowledge_json["policy_rules"]]
    if len(set(rule_ids)) != len(rule_ids):
        raise ValueError("Duplicate knowledge rule_id")

    view = {
        "view_version": "extract_model_view.5",
        "input_mode": "whole_call",
        "task_input": deepcopy(task_input),
        "knowledge": deepcopy(knowledge_json),
        "current_delta_turn_ids": turn_ids,
        "prior_reference_catalog": {
            "allowed_prior_fact_refs": [],
            "allowed_prior_subject_refs": [],
            "facts": [],
            "subjects": [],
            "evidence": [],
            "relations": [],
        },
    }
    context = {
        "case": deepcopy(case),
        "turns": deepcopy(turns),
        "delta_turn_ids": turn_ids,
        "prior_state": None,
        "knowledge": deepcopy(knowledge_json),
        "task_input": deepcopy(task_input),
    }
    return view, context


def quarantine_observation_targets(
    model: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Keep valid rows while holding operations that erroneously target observation-only rows."""
    check_schema(model, ROWS_SCHEMA)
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
    issues: list[dict[str, Any]] = []
    for issue in model["issues"]:
        refs = [ref for ref in issue["refs"] if ref.get("claim_key") not in held_keys]
        if refs or not issue["refs"]:
            issues.append({**issue, "refs": refs})
    return {**model, "items": kept, "issues": issues + target_issues}, rejected


def rows_to_flat(model: dict[str, Any]) -> dict[str, Any]:
    check_schema(model, ROWS_SCHEMA)
    flat: dict[str, Any] = {
        "transport_version": "extract_flat.1",
        "subjects": deepcopy(model["subjects"]),
        "claims": [],
        "observation_keys": [],
        "operations": [],
        "issues": deepcopy(model["issues"]),
    }
    claimed: set[str] = set()
    produced: set[str] = set()
    producing = {"ADD", "CORRECT", "UPDATE_EVENT_STATE"}

    for item in model["items"]:
        claim, operation = item["claim"], item["operation"]
        if claim is not None:
            key = claim["key"]
            if key in claimed:
                raise ValueError(f"duplicate row claim key: {key}")
            claimed.add(key)
            flat["claims"].append(deepcopy(claim))
        if operation is None:
            if claim is None:
                raise ValueError("empty row is not an explicit proposal")
            flat["observation_keys"].append(claim["key"])
            continue
        op = deepcopy(operation)
        is_producing = op["operation_type"] in producing
        if is_producing != (claim is not None):
            raise ValueError("row operation/claim pairing is inconsistent")
        if not set(op["target_claim_keys"]) <= produced:
            raise ValueError("row operation target must be an explicitly produced earlier row")
        op["new_claim_key"] = claim["key"] if claim is not None else None
        flat["operations"].append(op)
        if claim is not None:
            produced.add(claim["key"])
    return flat


def expand_flat(
    flat: dict[str, Any], context: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    check_schema(flat, FLAT_SCHEMA)
    if context.get("prior_state"):
        raise ValueError("extract_flat.1 has no external prior interface")
    turns = {t["turn_id"]: t for t in context["turns"]}
    cutoff = context["case"]["cutoff_turn"]
    if any(not 1 <= t["turn_index"] <= cutoff for t in turns.values()):
        raise ValueError("flat context includes an illegal source prefix")

    def _reg(items: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for item in items:
            if item["key"] in out:
                raise ValueError(f"duplicate flat {label} key: {item['key']}")
            out[item["key"]] = item
        return out

    subjects = _reg(flat["subjects"], "subject")
    claims = _reg(flat["claims"], "claim")
    producing = {"ADD", "CORRECT", "UPDATE_EVENT_STATE"}
    creators: dict[str, int] = {}
    for i, op in enumerate(flat["operations"]):
        key = op["new_claim_key"]
        if (op["operation_type"] in producing) != (key is not None):
            raise ValueError("flat operation must explicitly identify its produced claim")
        if key is not None:
            if key not in claims or key in creators:
                raise ValueError(f"unknown or multiply produced flat claim: {key}")
            creators[key] = i
        for target in op["target_claim_keys"]:
            if target not in claims:
                raise ValueError(f"unknown flat target claim: {target}")
        if op["operation_type"] not in {"ADD", "NO_OP"} and not op["evidence_turn_ids"]:
            raise ValueError("reference/change operation requires explicit cue source")

    observations = set(flat["observation_keys"])
    if (
        not observations <= set(claims)
        or (observations & set(creators))
        or (observations | set(creators)) != set(claims)
    ):
        raise ValueError("every flat claim must be an observation or have one producing operation")

    def _ev(ids: list[str]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for identifier in ids:
            if identifier not in turns:
                raise ValueError(f"unknown flat source segment: {identifier}")
            text = turns[identifier]["text"]
            if not isinstance(text, str) or not text or len(text) > 4000:
                raise ValueError("whole-segment evidence empty or exceeds 4000 codepoints")
            out.append({"turn_id": identifier, "quote": text})
        return out

    auxiliary = []
    for subj in flat["subjects"]:
        parent = subj["parent_key"]
        if parent is not None and parent not in subjects:
            raise ValueError(f"unknown flat parent subject: {parent}")
        auxiliary.append(
            {
                "key": subj["key"],
                "subject_type": subj["subject_type"],
                "label": subj["label"],
                "parent": None if parent is None else {"subject_key": parent},
                "evidence": _ev(subj["evidence_turn_ids"]),
            }
        )

    converted: dict[str, dict[str, Any]] = {}
    replacements = {
        key
        for key, idx in creators.items()
        if flat["operations"][idx]["operation_type"] in {"CORRECT", "UPDATE_EVENT_STATE"}
    }
    raw_derivations: dict[str, Any] = {}
    for key, claim in claims.items():
        is_rep = key in replacements
        if is_rep:
            if any(claim[field] is not None for field in ("subject_key", "relation", "scope")):
                raise ValueError(
                    f"replacement claim {key!r} identity fields (subject_key/relation/scope) "
                    "must be null"
                )
        elif claim["subject_key"] not in subjects or claim["relation"] is None:
            raise ValueError(
                f"full claim {key!r} requires an explicitly declared subject_key in subjects[] "
                f"and non-null relation (got subject_key={claim['subject_key']!r}, "
                f"relation={claim['relation']!r}, declared_subjects={sorted(subjects)})"
            )
        selected = _ev(claim["evidence_turn_ids"])
        proposed = claim["value_proposal"]
        record: dict[str, Any] = {
            "key": key,
            "raw_value": selected[0]["quote"],
            "proposed_value": None if proposed is None else deepcopy(proposed["value"]),
            "normalization_basis": (
                {"kind": "none", "refs": [], "explanation": None}
                if proposed is None
                else deepcopy(proposed["basis"])
            ),
            "unit": claim["unit"],
            "normalization_candidates": deepcopy(claim["normalization_candidates"]),
            "knowledge_rule_refs": deepcopy(claim["knowledge_rule_refs"]),
            "polarity": claim["polarity"],
            "epistemic": claim["epistemic"],
            "speech_act": claim["speech_act"],
            "source_kind": claim["source_kind"],
            "source_context": claim["source_context"],
            "valid_time_status": "unspecified" if claim["time_text"] is None else "explicit_text",
            "valid_time_text": claim["time_text"],
            "context_required": claim["context_required"],
            "evidence": selected,
        }
        if not is_rep:
            record.update(
                subject={"subject_key": claim["subject_key"]},
                relation=claim["relation"],
                scope=claim["scope"],
            )
        converted[key] = record
        raw_derivations[key] = {
            "primary_turn_id": claim["evidence_turn_ids"][0],
            "scope": "whole_original_segment",
        }

    visiting: set[int] = set()
    sources: dict[int, list[str]] = {}

    def _op_sources(index: int) -> list[str]:
        if index in sources:
            return sources[index]
        if index in visiting:
            raise ValueError("flat operation reference cycle")
        visiting.add(index)
        op = flat["operations"][index]
        ids = list(op["evidence_turn_ids"])
        if op["new_claim_key"] is not None:
            ids.extend(claims[op["new_claim_key"]]["evidence_turn_ids"])
        for target in op["target_claim_keys"]:
            if target not in creators:
                raise ValueError("flat operation target is only an observation")
            ids.extend(_op_sources(creators[target]))
        if op["evidence_turn_ids"]:
            _ev(op["evidence_turn_ids"])
            cue_cutoff = max(turns[t]["turn_index"] for t in op["evidence_turn_ids"])
            _ev(ids)
            if any(turns[t]["turn_index"] > cue_cutoff for t in ids):
                raise ValueError("explicit operation cue precedes selected claim or dependency")
        result = list(dict.fromkeys(ids))
        _ev(result)
        sources[index] = result
        visiting.remove(index)
        return result

    actions = []
    for i, op in enumerate(flat["operations"]):
        key = op["new_claim_key"]
        change = (
            None
            if key is None
            else {
                "new_claim" if op["operation_type"] == "ADD" else "replacement": deepcopy(
                    converted[key]
                )
            }
        )
        actions.append(
            {
                "operation_type": op["operation_type"],
                "targets": [{"claim_key": t} for t in op["target_claim_keys"]],
                "evidence": _ev(_op_sources(i)),
                "time_relation": op["time_relation"],
                "reason": op["reason"],
                "change": change,
            }
        )

    expanded = {
        "transport_version": "extract_actions.3",
        "extraction_status": "complete",
        "completion_reason": None,
        "auxiliary_subjects": auxiliary,
        "observations": [deepcopy(converted[k]) for k in flat["observation_keys"]],
        "actions": actions,
        "issues": deepcopy(flat["issues"]),
    }
    audit = {
        "model_transport": "extract_flat.1",
        "consumer_transport": "extract_actions.3",
        "semantic_validation": "not_performed",
        "raw_value_derivations": raw_derivations,
        "operation_source_dependency_closure": {str(i): sources[i] for i in sources},
    }
    return expanded, audit


def bind_registered_roles(expanded: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Bind every claim's `source_kind` strictly to the registered role of its first turn."""
    roles = {turn["turn_id"]: turn["role"] for turn in context["turns"]}
    claims = list(expanded["observations"])
    for action in expanded["actions"]:
        change = action["change"]
        if change is not None:
            field = "new_claim" if action["operation_type"] == "ADD" else "replacement"
            claims.append(change[field])

    bindings: dict[str, Any] = {}
    for claim in claims:
        primary = claim["evidence"][0]["turn_id"]
        role = roles[primary]
        bindings[claim["key"]] = {
            "primary_turn_id": primary,
            "model_source_kind": claim["source_kind"],
            "registered_source_kind": role,
        }
        claim["source_kind"] = role
    return bindings


def compile_actions(proposal: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Expand `extract_actions.3` into raw `BATCH_SCHEMA` with deterministic temp IDs."""
    check_schema(proposal, ACTIONS_SCHEMA)
    prior = context.get("prior_state") or {}
    prior_subjects = {x["subject_id"]: x for x in prior.get("subjects", [])}
    prior_facts = {x["fact_id"]: x for x in prior.get("facts", [])}
    prior_ids = {
        item[field]
        for name, field in (
            ("subjects", "subject_id"),
            ("facts", "fact_id"),
            ("evidence", "evidence_id"),
            ("operations", "operation_id"),
        )
        for item in prior.get(name, [])
    }
    taken = set(prior_ids)
    counters = {"s": 0, "e": 0, "c": 0, "o": 0}

    def allocate(kind: str) -> str:
        while True:
            counters[kind] += 1
            ident = f"open1_{kind}_{counters[kind]:04d}"
            if ident not in taken:
                taken.add(ident)
                return ident

    claims: dict[str, dict[str, Any]] = {}
    subjects: dict[str, dict[str, Any]] = {}
    subject_ids: dict[str, str] = {}
    claim_ids: dict[str, str] = {}
    creators: dict[str, str] = {}
    replacements: dict[str, dict[str, Any]] = {}
    operation_ids = [allocate("o") for _ in proposal["actions"]]

    def register_subject(subj: dict[str, Any]) -> None:
        key = subj["key"]
        if key in subjects:
            raise ValueError(f"duplicate new subject declaration: {key}")
        subjects[key] = subj
        subject_ids[key] = allocate("s")

    def register_claim(
        record: dict[str, Any],
        creator: str | None = None,
        replacement_target: dict[str, Any] | None = None,
    ) -> None:
        key = record["key"]
        if key in claims:
            raise ValueError(f"duplicate local claim key: {key}")
        claims[key] = record
        claim_ids[key] = allocate("c")
        if creator is not None:
            creators[key] = creator
        if replacement_target is not None:
            replacements[key] = replacement_target
        if "subject" in record and "new_subject" in record["subject"]:
            register_subject(record["subject"]["new_subject"])

    for subj in proposal.get("auxiliary_subjects", []):
        register_subject(subj)
    for rec in proposal["observations"]:
        register_claim(rec)
    for idx, action in enumerate(proposal["actions"]):
        typ, change = action["operation_type"], action["change"]
        if typ == "ADD":
            if not isinstance(change, dict) or set(change) != {"new_claim"}:
                raise ValueError("ADD requires explicit new_claim")
            register_claim(change["new_claim"], operation_ids[idx])
        elif typ in ("CORRECT", "UPDATE_EVENT_STATE"):
            if (
                not isinstance(change, dict)
                or set(change) != {"replacement"}
                or len(action["targets"]) != 1
            ):
                raise ValueError("replacement requires one explicit target")
            register_claim(change["replacement"], operation_ids[idx], action["targets"][0])
        elif change is not None:
            raise ValueError("reference-only operation requires null change")

    def resolve_subject(ref: dict[str, Any]) -> str:
        if "subject_id" in ref:
            ident = ref["subject_id"]
            if ident not in prior_subjects:
                raise ValueError(f"unknown selected prior subject_id: {ident}")
            return ident
        key = ref["new_subject"]["key"] if "new_subject" in ref else ref.get("subject_key")
        if key not in subject_ids:
            raise ValueError(f"unknown selected local subject_key: {key}")
        return subject_ids[key]

    identities: dict[str, dict[str, Any]] = {}
    visiting: set[str] = set()

    def identity_for_claim(key: str) -> dict[str, Any]:
        if key in identities:
            return identities[key]
        if key in visiting:
            raise ValueError("replacement identity dependency cycle")
        visiting.add(key)
        rec = claims[key]
        if key in replacements:
            target = replacements[key]
            if "fact_id" in target:
                ident = target["fact_id"]
                if ident not in prior_facts:
                    raise ValueError(f"unknown model-selected fact_id: {ident}")
                ident_obj = {
                    f: deepcopy(prior_facts[ident][f]) for f in ("subject_ref", "relation", "scope")
                }
            else:
                tkey = target["claim_key"]
                if tkey not in claims:
                    raise ValueError(f"unknown model-selected claim_key: {tkey}")
                ident_obj = deepcopy(identity_for_claim(tkey))
        else:
            ident_obj = {
                "subject_ref": resolve_subject(rec["subject"]),
                "relation": rec["relation"],
                "scope": deepcopy(rec["scope"]),
            }
        visiting.remove(key)
        identities[key] = ident_obj
        return ident_obj

    batch: dict[str, Any] = {
        "extraction_status": proposal["extraction_status"],
        "completion_reason": proposal["completion_reason"],
        "subjects": [],
        "evidence": [],
        "candidates": [],
        "operations": [],
        "issues": [],
    }
    evidence_ids: dict[tuple[str, str], str] = {}

    def _ev_refs(records: list[dict[str, str]]) -> list[str]:
        refs: list[str] = []
        for rec in records:
            ekey = (rec["turn_id"], rec["quote"])
            if ekey not in evidence_ids:
                ident = allocate("e")
                evidence_ids[ekey] = ident
                batch["evidence"].append({"temp_id": ident, **deepcopy(rec)})
            refs.append(evidence_ids[ekey])
        return refs

    for key, rec in subjects.items():
        batch["subjects"].append(
            {
                "temp_id": subject_ids[key],
                "subject_type": rec["subject_type"],
                "label": rec["label"],
                "parent_ref": None if rec["parent"] is None else resolve_subject(rec["parent"]),
                "evidence_refs": _ev_refs(rec["evidence"]),
            }
        )
    for key, rec in claims.items():
        candidate = {
            name: deepcopy(val)
            for name, val in rec.items()
            if name not in ("key", "subject", "relation", "scope", "evidence")
        }
        candidate.update(
            temp_id=claim_ids[key],
            evidence_refs=_ev_refs(rec["evidence"]),
            **identity_for_claim(key),
        )
        batch["candidates"].append(candidate)

    def resolve_target(target: dict[str, str]) -> tuple[str, str | None]:
        if "fact_id" in target:
            ident = target["fact_id"]
            if ident not in prior_facts:
                raise ValueError(f"unknown model-selected fact_id: {ident}")
            return ident, None
        key = target["claim_key"]
        if key not in claim_ids or key not in creators:
            raise ValueError(f"selected local claim needs an explicit creating action: {key}")
        return claim_ids[key], creators[key]

    for idx, action in enumerate(proposal["actions"]):
        targets: list[str] = []
        deps: list[str] = []
        for target in action["targets"]:
            resolved, dep = resolve_target(target)
            targets.append(resolved)
            if dep is not None and dep not in deps:
                deps.append(dep)
        change = action["change"]
        new_key = next(iter(change.values()))["key"] if change is not None else None
        batch["operations"].append(
            {
                "temp_id": operation_ids[idx],
                "operation_type": action["operation_type"],
                "target_refs": targets,
                "new_candidate_ref": None if new_key is None else claim_ids[new_key],
                "evidence_refs": _ev_refs(action["evidence"]),
                "depends_on": deps,
                "time_relation": action["time_relation"],
                "reason": action["reason"],
            }
        )

    for issue in proposal["issues"]:
        refs = []
        for ref in issue["refs"]:
            if "fact_id" in ref:
                ident, _ = resolve_target(ref)
            elif "claim_key" in ref:
                if ref["claim_key"] not in claim_ids:
                    raise ValueError("unknown issue claim_key")
                ident = claim_ids[ref["claim_key"]]
            else:
                ident = resolve_subject(ref)
            refs.append(ident)
        batch["issues"].append(
            {"code": issue["code"], "description": issue["description"], "refs": refs}
        )
    return batch


def validate_batch(batch: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Locate codepoint spans, enforce causal invariants, and emit `extraction_proposal.1`."""
    check_schema(batch, BATCH_SCHEMA)
    if batch["extraction_status"] != "complete" or batch["completion_reason"] is not None:
        raise ValueError("incomplete model proposal")
    if (
        not batch["candidates"]
        and not batch["operations"]
        and not any(issue["code"] == "NO_EXTRACTABLE_CONTENT" for issue in batch["issues"])
    ):
        raise ValueError("empty proposal needs explicit NO_EXTRACTABLE_CONTENT")

    turns = {turn["turn_id"]: turn for turn in context["turns"]}
    delta = set(context["delta_turn_ids"])
    if not delta or not delta <= set(turns):
        raise ValueError("invalid delta references")
    cutoff = context["case"]["cutoff_turn"]
    if any(
        type(t["turn_index"]) is not int or not 1 <= t["turn_index"] <= cutoff
        for t in turns.values()
    ):
        raise ValueError("context contains future or invalid turn")

    prior = context.get("prior_state") or {}
    prior_subjects = {x["subject_id"]: x for x in prior.get("subjects", [])}
    prior_facts = {x["fact_id"]: x for x in prior.get("facts", [])}
    prior_ids = {
        item[field]
        for name, field in (
            ("subjects", "subject_id"),
            ("facts", "fact_id"),
            ("evidence", "evidence_id"),
            ("operations", "operation_id"),
        )
        for item in prior.get(name, [])
    }

    registries = {
        name: {x["temp_id"]: x for x in batch[name]}
        for name in ("subjects", "evidence", "candidates", "operations")
    }
    all_ids = set().union(*(set(reg) for reg in registries.values()))
    if len(all_ids) != sum(len(batch[name]) for name in registries) or (all_ids & prior_ids):
        raise ValueError("temporary ID collision")
    subjects, evidence, candidates, operations = (
        registries[name] for name in ("subjects", "evidence", "candidates", "operations")
    )
    notes: list[dict[str, Any]] = []

    def note(code: str, description: str, refs: list[str]) -> None:
        notes.append({"code": code, "description": description, "refs": refs})

    for ev in evidence.values():
        if ev["turn_id"] not in turns:
            raise ValueError("evidence refers to unknown/future turn")
        turn = turns[ev["turn_id"]]
        matches: list[dict[str, int]] = []
        pos = turn["text"].find(ev["quote"])
        while pos >= 0:
            matches.append({"start": pos, "end": pos + len(ev["quote"])})
            pos = turn["text"].find(ev["quote"], pos + 1)
        if not matches:
            raise ValueError("quote absent from exact source text")
        ev.update(
            start=matches[0]["start"] if len(matches) == 1 else None,
            end=matches[0]["end"] if len(matches) == 1 else None,
            location_status="located" if len(matches) == 1 else "needs_disambiguation",
            match_spans=matches,
            turn_index=turn["turn_index"],
            source_kind=turn["role"],
            coordinate_system="unicode_codepoint",
        )
        if len(matches) > 1:
            note("AMBIGUOUS_QUOTE", "Repeated quote has not been disambiguated", [ev["temp_id"]])

    def _check_ev(item: dict[str, Any], require_delta: bool = True, observed: bool = False) -> None:
        refs = item["evidence_refs"]
        if not set(refs) <= set(evidence):
            raise ValueError("unknown evidence reference")
        if require_delta and not any(evidence[ref]["turn_id"] in delta for ref in refs):
            raise ValueError("proposal lacks current delta evidence")
        if observed:
            item["observed_turn"] = (
                max(evidence[ref]["turn_index"] for ref in refs)
                if refs
                else max(turns[t]["turn_index"] for t in delta)
            )
            item["observed_turn_basis"] = (
                "max_evidence_turn" if refs else "max_delta_turn_for_no_op"
            )

    for subj in subjects.values():
        _check_ev(subj, False)
        if (
            subj["parent_ref"] is not None
            and subj["parent_ref"] not in subjects
            and subj["parent_ref"] not in prior_subjects
        ):
            raise ValueError("unresolved subject parent")
    _no_cycles(
        {k: [v["parent_ref"]] if v["parent_ref"] in subjects else [] for k, v in subjects.items()},
        "subject parent",
    )

    rules = {rule["rule_id"] for rule in context["knowledge"]["policy_rules"]}

    def _check_rules(refs: list[str]) -> None:
        if not set(refs) <= rules:
            raise ValueError("unknown knowledge rule reference")

    for cand in candidates.values():
        _check_ev(cand, observed=True)
        if cand["subject_ref"] not in subjects and cand["subject_ref"] not in prior_subjects:
            raise ValueError("unknown candidate subject")
        if not any(cand["raw_value"] in evidence[ref]["quote"] for ref in cand["evidence_refs"]):
            raise ValueError("raw_value absent from cited source quote")
        _check_rules(cand["knowledge_rule_refs"])
        basis, proposed = cand["normalization_basis"], cand["proposed_value"]
        if basis["kind"] == "none" and (
            proposed is not None or basis["refs"] or basis["explanation"] is not None
        ):
            raise ValueError("none basis requires null proposed value and empty basis")
        if basis["kind"] == "literal" and (basis["refs"] or not basis["explanation"]):
            raise ValueError("literal basis requires explanation and no policy refs")
        if basis["kind"] == "policy":
            _check_rules(basis["refs"])
            if not basis["refs"] or not basis["explanation"]:
                raise ValueError("policy basis requires actual knowledge refs and explanation")
        for alt in cand["normalization_candidates"]:
            _check_rules(alt["knowledge_rule_refs"])
        if proposed is not None:
            note(
                "NORMALIZATION_PENDING",
                "Proposed value remains pending admission",
                [cand["temp_id"]],
            )
        if cand["normalization_candidates"]:
            note(
                "NORMALIZATION_CANDIDATES_PENDING",
                "External candidates unresolved",
                [cand["temp_id"]],
            )
        if cand["epistemic"] == "explicit_unknown" and proposed is not None:
            raise ValueError("explicit_unknown declaration requires null proposed value")
        if cand["valid_time_status"] == "unspecified" and cand["valid_time_text"] is not None:
            raise ValueError("unspecified valid time requires null text")
        if cand["valid_time_status"] == "explicit_text" and not any(
            cand["valid_time_text"] and cand["valid_time_text"] in evidence[ref]["quote"]
            for ref in cand["evidence_refs"]
        ):
            raise ValueError("explicit valid time absent from cited source")
        if cand["speech_act"] not in ("statement", "answer"):
            note("NON_FACT_SPEECH_ACT", "Non-factual speech act retained", [cand["temp_id"]])
        if cand["source_kind"] == "unknown":
            note("UNKNOWN_SOURCE", "Unresolved source retained", [cand["temp_id"]])
        if cand["epistemic"] in ("uncertain", "explicit_unknown"):
            note("EPISTEMIC_UNRESOLVED", "Uncertainty/unknown retained", [cand["temp_id"]])

    for op in operations.values():
        if not set(op["depends_on"]) <= set(operations):
            raise ValueError("unresolved operation dependency")
    _no_cycles({k: v["depends_on"] for k, v in operations.items()}, "operation dependency")

    creators: dict[str, str] = {}
    cardinality: dict[str, tuple[int | None, bool, str]] = {
        "ADD": (0, True, "not_applicable"),
        "CONFIRM": (1, False, "not_applicable"),
        "CORRECT": (1, True, "same_scope"),
        "RETRACT": (1, False, "not_applicable"),
        "UPDATE_EVENT_STATE": (1, True, "later_state"),
        "LINK_CONFLICT": (None, False, "same_scope"),
        "NO_OP": (None, False, "not_applicable"),
    }
    for op in operations.values():
        typ, targets, new = op["operation_type"], op["target_refs"], op["new_candidate_ref"]
        _check_ev(op, typ != "NO_OP", True)
        exp_targets, exp_new, exp_time = cardinality[typ]
        if (
            (exp_targets is not None and len(targets) != exp_targets)
            or exp_new != (new is not None)
            or op["time_relation"] != exp_time
        ):
            raise ValueError("operation cardinality/change/time relation invalid")
        if typ == "LINK_CONFLICT" and len(targets) < 2:
            raise ValueError("LINK_CONFLICT needs at least two targets")
        if typ == "NO_OP" and not op["reason"]:
            raise ValueError("NO_OP needs explicit reason")
        if new is not None:
            if new not in candidates or new in creators:
                raise ValueError("new candidate must have exactly one producing action")
            if candidates[new]["speech_act"] not in ("statement", "answer"):
                raise ValueError("non-factual declaration cannot produce a fact operation")
            creators[new] = op["temp_id"]
            if candidates[new]["observed_turn"] > op["observed_turn"]:
                raise ValueError("new candidate evidence occurs after operation")
        for target in targets:
            if target not in candidates and target not in prior_facts:
                raise ValueError("unknown target fact/candidate")
            if (candidates.get(target) or prior_facts[target])["observed_turn"] > op[
                "observed_turn"
            ]:
                raise ValueError("operation targets a future observation")
        if typ == "UPDATE_EVENT_STATE" and candidates[new]["valid_time_status"] != "explicit_text":
            raise ValueError("UPDATE_EVENT_STATE requires explicit time")
        if typ == "LINK_CONFLICT":
            note(
                "TARGET_ALIGNMENT_PENDING",
                "Conflict targets require alignment at admission",
                [op["temp_id"]],
            )

    def ancestors(identifier: str) -> set[str]:
        found: set[str] = set()
        todo = list(operations[identifier]["depends_on"])
        while todo:
            dep = todo.pop()
            if dep not in found:
                found.add(dep)
                todo.extend(operations[dep]["depends_on"])
        return found

    for op in operations.values():
        deps = ancestors(op["temp_id"])
        if any(operations[d]["observed_turn"] > op["observed_turn"] for d in deps):
            raise ValueError("operation depends on future observation")
        for target in op["target_refs"]:
            if target in candidates and (target not in creators or creators[target] not in deps):
                raise ValueError("batch target must have prior creating dependency")

    for issue in batch["issues"]:
        if not set(issue["refs"]) <= all_ids | prior_ids:
            raise ValueError("unresolved issue reference")

    combined: list[dict[str, Any]] = []
    seen_issues: set[str] = set()
    for issue in batch["issues"] + notes:
        sig = json.dumps(issue, sort_keys=True, ensure_ascii=False)
        if sig not in seen_issues:
            combined.append(issue)
            seen_issues.add(sig)

    for name in ("subjects", "candidates", "operations"):
        for item in batch[name]:
            item["proposal_status"] = "proposed"
            item["review_status"] = (
                "needs_review"
                if any(item["temp_id"] in issue["refs"] for issue in combined)
                else "pending_admission"
            )

    return {
        "schema_version": "extraction_proposal.1",
        "status": "needs_review" if combined else "proposed",
        "structural_validation": "passed",
        "semantic_validation": "not_performed",
        "canonical_admission_performed": False,
        "case_ref": context["case"],
        **{
            key: batch[key]
            for key in (
                "extraction_status",
                "completion_reason",
                "subjects",
                "evidence",
                "candidates",
                "operations",
            )
        },
        "issues": combined,
        "error": None,
    }


def compile_extract_rows(
    rows_payload: dict[str, Any] | str,
    context: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile model `extract_rows.1` output into verified `extraction_proposal.1` + audit."""
    parsed = (
        strict_json_loads(rows_payload) if isinstance(rows_payload, str) else deepcopy(rows_payload)
    )
    cleaned_rows, quarantined = quarantine_observation_targets(parsed)
    flat = rows_to_flat(cleaned_rows)
    expanded, audit = expand_flat(flat, context)
    audit["registered_role_bindings"] = bind_registered_roles(expanded, context)
    proposal = validate_batch(compile_actions(expanded, context), context)
    audit["rejected_observation_target_rows"] = quarantined
    audit.update(
        model_transport="extract_rows.1",
        status="expanded_and_checked",
        observations_from_explicit_null_operation=True,
    )
    return proposal, audit
