"""Strict same-cluster speaker-role adjudication (`caller` / `dispatcher` / `unknown`).

Enforces:
- Cross-cluster and unassigned-turn citations are rejected
- Mixed caller + dispatcher evidence within one acoustic cluster downgrades to `unknown`
- Already-assigned non-`unknown` roles are never overwritten
- `case.content_hash` and `case.text_version` are recomputed when roles change
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from fire_dispatch_agent.json_utils import canonical_hash
from fire_dispatch_agent.llm.gateway import LLMClient

SPEAKER_ROLES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["groups"],
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["speaker_id", "caller_turn_ids", "dispatcher_turn_ids"],
                "properties": {
                    "speaker_id": {"type": "string"},
                    "caller_turn_ids": {"type": "array", "items": {"type": "string"}},
                    "dispatcher_turn_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

SPEAKER_ROLES_SYSTEM_PROMPT = (
    "你判断单通119电话的说话人角色。输入 turns 按原顺序排列，speaker_id 是声纹分组，"
    "null 表示该段无可靠归组，只能供理解上下文。\n"
    "只判断 speaker_ids 中的组，每组输出一次。不同组可以是同一角色。"
    "输出 groups，每组含 speaker_id、caller_turn_ids、dispatcher_turn_ids。\n"
    "分别列出本组内能支持两种角色的原始 turn_id。若同一组同时出现两种角色的明显语句，"
    "必须把双方证据都列出；证据不足的数组留空。\n"
    "严禁引用无分组的段、其他组的段或不存在的 turn_id。只输出 JSON。"
)


def make_role_input(task_input: dict[str, Any]) -> dict[str, Any]:
    """Build eligible speaker-cluster payload excluding already-assigned clusters."""
    turns = task_input["turns"]
    speakers = {turn["speaker_id"] for turn in turns if turn.get("speaker_id")}
    already_assigned = {turn.get("speaker_id") for turn in turns if turn.get("role") != "unknown"}
    return {
        "speaker_ids": sorted(speakers - already_assigned),
        "turns": [
            {
                "turn_id": turn["turn_id"],
                "speaker_id": turn.get("speaker_id"),
                "text": turn["text"],
            }
            for turn in turns
        ],
    }


def validate_role_evidence(
    result: dict[str, Any],
    role_input: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Verify every cited turn belongs strictly to the claimed speaker cluster.

    Mixed caller+dispatcher evidence or empty evidence downgrades to `unknown`.
    """
    if not isinstance(result, dict) or set(result) != {"groups"} or not isinstance(
        result["groups"], list
    ):
        raise ValueError("Expected a JSON object with a single 'groups' array")

    expected = set(role_input["speaker_ids"])
    source = {turn["turn_id"]: turn["speaker_id"] for turn in role_input["turns"]}
    decisions: dict[str, dict[str, Any]] = {}

    for group in result["groups"]:
        if not isinstance(group, dict) or set(group) != {
            "speaker_id",
            "caller_turn_ids",
            "dispatcher_turn_ids",
        }:
            raise ValueError("Invalid role evidence group fields")
        speaker = group["speaker_id"]
        if not isinstance(speaker, str) or speaker not in expected or speaker in decisions:
            raise ValueError(f"Missing, foreign or duplicate speaker group: {speaker}")
        caller_refs = group["caller_turn_ids"]
        dispatcher_refs = group["dispatcher_turn_ids"]
        for refs in (caller_refs, dispatcher_refs):
            if (
                not isinstance(refs, list)
                or any(not isinstance(ref, str) or source.get(ref) != speaker for ref in refs)
                or len(refs) != len(set(refs))
            ):
                raise ValueError(
                    f"Role evidence for {speaker} must cite distinct turns of the same cluster"
                )
        if bool(caller_refs) == bool(dispatcher_refs):
            role = "unknown"
            reason = "mixed_role_evidence" if caller_refs else "insufficient_evidence"
        else:
            role = "caller" if caller_refs else "dispatcher"
            reason = "role_evidence"
        decisions[speaker] = {
            "role": role,
            "reason": reason,
            "caller_turn_ids": list(caller_refs),
            "dispatcher_turn_ids": list(dispatcher_refs),
        }

    if set(decisions) != expected:
        raise ValueError("Role result does not cover all eligible speaker groups")
    return decisions


def recompute_task_content_hash(
    task_input: dict[str, Any],
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Deterministically recompute `case.content_hash` and `case.text_version` from turns."""
    updated = task_input if in_place else deepcopy(task_input)
    canonical_turns = [
        {
            "turn_id": t["turn_id"],
            "turn_index": t["turn_index"],
            "role": t["role"],
            "text": t["text"],
        }
        for t in updated["turns"]
    ]
    digest = canonical_hash(canonical_turns)
    updated["case"]["content_hash"] = digest
    updated["case"]["text_version"] = f"text_v1_{digest[:16]}"
    return updated


def infer_speaker_roles(
    task_input: dict[str, Any],
    llm_client: LLMClient,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Adjudicate unknown speaker clusters via `llm_client` with strict evidence guard."""
    role_input = make_role_input(task_input)
    if not role_input["speaker_ids"]:
        return task_input, {"status": "no_eligible_groups", "groups": {}}

    case = task_input["case"]
    messages = [
        {"role": "system", "content": SPEAKER_ROLES_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(role_input, ensure_ascii=False)},
    ]
    captured: list[dict[str, dict[str, Any]]] = []

    def _validate_once(res: Any) -> None:
        captured[:] = [validate_role_evidence(res, role_input)]

    try:
        raw_result = llm_client.complete_json(
            messages,
            stage="speaker_roles",
            json_schema=SPEAKER_ROLES_SCHEMA,
            metadata={"call_id": case.get("call_id"), "incident_id": case.get("incident_id")},
            post_validator=_validate_once,
        )
        decisions = captured[0] if captured else validate_role_evidence(raw_result, role_input)
    except Exception as exc:
        return task_input, {
            "status": "rejected",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "groups": {},
            "source_case": dict(case),
        }

    updated = deepcopy(task_input)
    changed = False
    for turn in updated["turns"]:
        decision = decisions.get(turn.get("speaker_id", ""))
        if turn.get("role") == "unknown" and decision and decision["role"] != "unknown":
            turn["role"] = decision["role"]
            changed = True

    if changed:
        recompute_task_content_hash(updated, in_place=True)

    return updated, {
        "status": "success",
        "changed": changed,
        "groups": decisions,
        "source_case": dict(case),
        "updated_case": dict(updated["case"]),
    }
