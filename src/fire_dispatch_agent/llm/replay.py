"""Deterministic offline replay LLM client (`FDA_MODE=offline`).

Guarantees zero network calls and zero API keys for all tests, demos, and replays.
Supports both explicit scripted stage overrides and rule-based deterministic synthesis
that strictly obeys every citation, anti-hallucination, and JSON Schema contract.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from jsonschema import ValidationError

from fire_dispatch_agent.json_utils import StrictValidator, strict_json_loads
from fire_dispatch_agent.llm.gateway import LLMResponse, StreamChunk
from fire_dispatch_agent.llm.ledger import CallLedger
from fire_dispatch_agent.observability import get_tracer

_CHINESE_NUMS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_DISPATCHER_CUES = (
    "119",
    "指挥中心",
    "请问",
    "已调派",
    "已派",
    "几分钟",
    "正在赶往",
    "保持电话",
    "请撤离",
    "有没有人被困",
)
_CALLER_CUES = (
    "着火",
    "冒烟",
    "冒浓烟",
    "小区",
    "积水",
    "内涝",
    "赶紧来",
    "楼道",
    "车库",
    "刚才说错了",
    "刚才看错了",
    "不是",
    "好像有",
)
_UNCERTAIN_CUES = ("好像", "可能", "估计", "大概", "不清楚", "不知道", "听不清", "不确定")

_DISTRICT_RE = re.compile(r"(?:[\u4e00-\u9fa5]{2,4}市)?([^\s，。！？市省「」]{2,4}(?:区|县))")
_FLOOR_RE = re.compile(r"(?:地下)?(\d{1,2}|[一二三四五六七八九十]{1,2})(?:楼|层)")
_AFFIRMED_FLOOR_RE = re.compile(
    r"(?<!不)是\s*(?:地下)?(\d{1,2}|[一二三四五六七八九十]{1,2})(?:楼|层)"
)
_TRAPPED_NUM_RE = re.compile(r"(\d+|[一二两三四五六七八九])\s*(?:个)?人(?:被困|困在|出不来)")
_INJURED_NUM_RE = re.compile(r"(\d+|[一二两三四五六七八九])\s*(?:个)?人(?:受伤|烫伤|烧伤|伤)")
_TIME_RE = re.compile(r"(\d{1,2}[点时:]\d{1,2}分?)")
_CORRECTION_RE = re.compile(r"说错了|看错了|不是.{1,6}[，, ]?是")
_LOC_RE = re.compile(
    r"(?:[\u4e00-\u9fa5]{2,5}市)?[\u4e00-\u9fa5]{2,5}(?:区|县)"
    r"[\u4e00-\u9fa5A-Za-z0-9号栋单元层楼路街大道小区车库广场大厦厂房]+"
)
_INC_RE = re.compile(
    r"(?:楼道|窗户|阳台|厨房|地下车库|配电房|仓库|房间|屋里)?(?:正在|一直在|突然)?"
    r"(?:冒浓烟|冒黑烟|冒烟|起火|着火|明火|积水|内涝|停电|停水|电梯困人|燃气泄漏)[^，。！？]*"
)
_OCC_RE = re.compile(
    r"(?:好像|大概|估计|不清楚)?(?:有人被困|有[^，。！？]{1,8}人被困|没人|没有人|家里没人|不清楚有没有人|里面有人)[^，。！？]*"
)
_DISP_RE = re.compile(r"已(?:调派|派出)[^，。！？]+")
_CONTACT_RE = re.compile(r"(?:保持电话畅通|稍后[^，。！？]*联系)[^，。！？]*")
_ETA_RE = re.compile(r"(?:预计)?(?:几分钟|约\d+分钟|马上)[^，。！？]*(?:到|赶到)[^，。！？]*")

_CALLER_ROLES = frozenset({"caller", "third_party"})
_SIMPLE_SLOT_RULES: tuple[
    tuple[frozenset[str], re.Pattern[str], str, str, str, str, str, str], ...
] = (
    # (roles, regex, prefix, subject_key, relation, explanation, op_reason, epistemic_override)
    (
        _CALLER_ROLES,
        _LOC_RE,
        "loc",
        "subj_building",
        "initial.location",
        "来电人原话陈述事发地点",
        "抽取事发地点",
        "asserted",
    ),
    (
        _CALLER_ROLES,
        _INC_RE,
        "inc",
        "subj_event",
        "initial.incident",
        "来电人原话描述现场现象",
        "抽取警情现象描述",
        "asserted",
    ),
    (
        frozenset({"dispatcher"}),
        _DISP_RE,
        "disp",
        "subj_event",
        "initial.dispatch_force",
        "接警员明确告知出动力量",
        "抽取出动力量",
        "asserted",
    ),
    (
        frozenset({"dispatcher"}),
        _CONTACT_RE,
        "contact",
        "subj_event",
        "initial.contact",
        "接警员明确告知后续联络安排",
        "抽取处置沟通安排",
        "asserted",
    ),
    (
        frozenset({"dispatcher"}),
        _ETA_RE,
        "eta",
        "subj_event",
        "initial.arrival",
        "接警员告知预计到达时间，非实际到场",
        "抽取预计到场信息",
        "estimated",
    ),
)


def _parse_small_num(token: str) -> int | None:
    if token.isdigit():
        return int(token)
    if token in _CHINESE_NUMS:
        return _CHINESE_NUMS[token]
    if token == "十":
        return 10
    if token.startswith("十") and len(token) == 2 and token[1] in _CHINESE_NUMS:
        return 10 + _CHINESE_NUMS[token[1]]
    return None


class OfflineReplayLLMClient:
    """Deterministic zero-network LLM client for `FDA_MODE=offline`."""

    def __init__(
        self,
        *,
        ledger: CallLedger | None = None,
        scripted_responses: dict[str, Any] | None = None,
        model_name: str = "offline-replay-v1",
    ) -> None:
        self.ledger = ledger or CallLedger()
        self.scripted_responses: dict[str, Any] = dict(scripted_responses or {})
        self.model_name = model_name
        self._stage_handlers: dict[str, Callable[[str], Any]] = {
            "speaker_roles": self._replay_speaker_roles,
            "knowledge_plan": self._replay_knowledge_plan,
            "extraction": self._replay_extraction,
            "initial_report_route": self._replay_initial_report_route,
            "context_compaction": self._replay_context_compaction,
        }

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        json_object: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        del tools, json_object, temperature, max_tokens
        with get_tracer().start_span(
            "llm.complete",
            kind="llm",
            attributes={
                "llm.mode": "offline",
                "llm.stage": stage,
                "llm.model": self.model_name,
                "llm.has_schema": json_schema is not None,
                "llm.message_count": len(messages),
            },
        ) as span:
            started = time.perf_counter()
            request_id = f"REQ_{uuid.uuid4().hex[:12]}"
            attempt_id = f"ATT_{uuid.uuid4().hex[:12]}"
            user_text = next(
                (
                    str(m.get("content") or "")
                    for m in reversed(messages)
                    if m.get("role") == "user"
                ),
                "",
            )

            payload = self._resolve_scripted(stage, metadata)
            if payload is None:
                handler = self._stage_handlers.get(stage)
                payload = (
                    handler(user_text)
                    if handler is not None
                    else {"message": "offline replay response", "stage": stage}
                )

            if isinstance(payload, (dict, list)):
                content, parsed = json.dumps(payload, ensure_ascii=False), payload
            else:
                content, parsed = str(payload), None

            schema_valid: bool | None = None
            usage = {
                "input_tokens": max(1, len(user_text) // 4),
                "output_tokens": max(1, len(content) // 4),
                "reasoning_tokens": 0,
                "total_tokens": max(2, (len(user_text) + len(content)) // 4),
            }
            if json_schema is not None:
                try:
                    to_validate = parsed if parsed is not None else strict_json_loads(content)
                    StrictValidator(json_schema).validate(to_validate)
                    parsed = to_validate
                    schema_valid = True
                except (ValueError, ValidationError) as exc:
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.model_name,
                        status="schema_failed",
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        schema_valid=False,
                        usage=usage,
                        error_type=type(exc).__name__,
                        metadata=metadata,
                    )
                    span.set_attribute("llm.schema_valid", False)
                    raise

            elapsed = (time.perf_counter() - started) * 1000.0
            self.ledger.append(
                request_id=request_id,
                attempt_id=attempt_id,
                stage=stage,
                model=self.model_name,
                status="success",
                latency_ms=elapsed,
                schema_valid=schema_valid,
                usage=usage,
                metadata=metadata,
            )
            span.set_attributes(
                {
                    "llm.schema_valid": schema_valid,
                    "llm.input_tokens": usage["input_tokens"],
                    "llm.output_tokens": usage["output_tokens"],
                    "llm.reasoning_tokens": 0,
                    "llm.reasoning_chars": 0,
                    "llm.total_tokens": usage["total_tokens"],
                }
            )
            span.set_content_attribute("llm.response_preview", content)
            return LLMResponse(
                content=content,
                parsed_json=parsed,
                usage=usage,
                model=self.model_name,
                latency_ms=elapsed,
            )

    def complete_json(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
        post_validator: Callable[[Any], Any] | None = None,
    ) -> Any:
        resp = self.complete(
            messages,
            stage=stage,
            json_schema=json_schema,
            json_object=(json_schema is None),
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        data = resp.parsed_json if resp.parsed_json is not None else strict_json_loads(resp.content)
        if post_validator is not None:
            post_validator(data)
        return data

    def stream_complete(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> Iterator[StreamChunk]:
        resp = self.complete(messages, **kwargs)
        if resp.reasoning_content:
            yield StreamChunk(event_type="reasoning", delta=resp.reasoning_content)
        if resp.content:
            yield StreamChunk(event_type="content", delta=resp.content)
        yield StreamChunk(event_type="final", response=resp)

    async def acomplete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        return self.complete(messages, **kwargs)

    async def acomplete_json(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return self.complete_json(messages, **kwargs)

    async def astream_complete(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamChunk]:
        for chunk in self.stream_complete(messages, **kwargs):
            yield chunk

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        return None

    async def aembed(self, texts: list[str]) -> list[list[float]] | None:
        return None

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None

    def _resolve_scripted(self, stage: str, metadata: dict[str, Any] | None) -> Any:
        call_id = (metadata or {}).get("call_id")
        for key in (f"{stage}:{call_id}", stage) if call_id else (stage,):
            if key in self.scripted_responses:
                value = self.scripted_responses[key]
                return value() if callable(value) else value
        return None

    def _replay_speaker_roles(self, user_text: str) -> dict[str, Any]:
        role_input = json.loads(user_text)
        turns_by_speaker: dict[str, list[dict[str, Any]]] = {
            sid: [] for sid in role_input.get("speaker_ids", [])
        }
        for turn in role_input.get("turns", []):
            if (sid := turn.get("speaker_id")) in turns_by_speaker:
                turns_by_speaker[sid].append(turn)

        groups = []
        for sid in role_input.get("speaker_ids", []):
            caller_ids: list[str] = []
            dispatcher_ids: list[str] = []
            for turn in turns_by_speaker.get(sid, []):
                text = str(turn.get("text") or "")
                if any(cue in text for cue in _DISPATCHER_CUES):
                    dispatcher_ids.append(turn["turn_id"])
                elif any(cue in text for cue in _CALLER_CUES):
                    caller_ids.append(turn["turn_id"])
            groups.append(
                {
                    "speaker_id": sid,
                    "caller_turn_ids": caller_ids,
                    "dispatcher_turn_ids": dispatcher_ids,
                }
            )
        return {"groups": groups}

    def _replay_knowledge_plan(self, user_text: str) -> dict[str, Any]:
        task = json.loads(user_text)
        joined = " ".join(str(t.get("text") or "") for t in task.get("turns", []))
        queries = [{"role": "WRITING", "query": "接警摘要 初报模板 T001 T005 未提及不等于无伤亡"}]
        if any(w in joined for w in ("烟", "火", "着火", "明火")):
            queries.append({"role": "SCENE", "query": "冒烟与确认火灾区分 被困人数核实 接警规范"})
        if any(w in joined for w in ("积水", "内涝", "停水", "停电", "电梯")):
            queries.append({"role": "SCENE", "query": "社会民生救助 积水内涝 电梯困人 接警核实"})
        if m := _DISTRICT_RE.search(joined):
            queries.append({"role": "ALIAS", "query": f"{m.group(1)} 地名 辖区 道路"})
        return {"queries": queries[:8]}

    def _replay_extraction(self, user_text: str) -> dict[str, Any]:
        turns = json.loads(user_text)["task_input"]["turns"]
        if not turns:
            return {
                "transport_version": "extract_rows.1",
                "subjects": [],
                "items": [],
                "issues": [
                    {
                        "code": "NO_EXTRACTABLE_CONTENT",
                        "description": "空转写无可抽取内容",
                        "refs": [],
                    }
                ],
            }

        event_tid = next(
            (t["turn_id"] for t in turns if t.get("role") == "caller"), turns[0]["turn_id"]
        )
        subjects = [
            {
                "key": k,
                "subject_type": st,
                "label": lbl,
                "parent_key": pk,
                "evidence_turn_ids": [event_tid],
            }
            for k, st, lbl, pk in (
                ("subj_event", "event", "当前接报警情", None),
                ("subj_building", "incident_building", "事发建筑或场所", "subj_event"),
                ("subj_person", "trapped_person", "现场涉及人员", "subj_building"),
            )
        ]

        items: list[dict[str, Any]] = []
        seq = 0

        def next_key(prefix: str) -> str:
            nonlocal seq
            seq += 1
            return f"{prefix}_{seq}"

        def make_claim(
            *,
            key: str,
            subject_key: str | None,
            relation: str | None,
            scope: str | None,
            value: Any,
            explanation: str | None,
            turn: dict[str, Any],
            epistemic: str = "asserted",
            unit: str | None = None,
        ) -> dict[str, Any]:
            return {
                "key": key,
                "subject_key": subject_key,
                "relation": relation,
                "scope": scope,
                "value_proposal": None
                if value is None
                else {
                    "value": value,
                    "basis": {
                        "kind": "literal",
                        "refs": [],
                        "explanation": explanation or "直接来自原话字面陈述",
                    },
                },
                "unit": unit,
                "normalization_candidates": [],
                "knowledge_rule_refs": [],
                "polarity": "positive",
                "epistemic": epistemic,
                "speech_act": "statement",
                "source_kind": turn["role"],
                "source_context": None,
                "time_text": None,
                "context_required": False,
                "evidence_turn_ids": [turn["turn_id"]],
            }

        def emit_add(
            prefix: str,
            subject_key: str,
            relation: str,
            value: Any,
            explanation: str | None,
            turn: dict[str, Any],
            op_reason: str,
            *,
            scope: str = "initial",
            epistemic: str = "asserted",
            unit: str | None = None,
        ) -> str:
            key = next_key(prefix)
            items.append(
                {
                    "claim": make_claim(
                        key=key,
                        subject_key=subject_key,
                        relation=relation,
                        scope=scope,
                        value=value,
                        explanation=explanation,
                        turn=turn,
                        epistemic=epistemic,
                        unit=unit,
                    ),
                    "operation": {
                        "operation_type": "ADD",
                        "target_claim_keys": [],
                        "evidence_turn_ids": [],
                        "time_relation": "not_applicable",
                        "reason": op_reason,
                    },
                }
            )
            return key

        floor_claim_key: str | None = None
        for turn in turns:
            text = str(turn.get("text") or "")
            role = str(turn.get("role") or "unknown")
            if text.endswith(("？", "?")) and role == "dispatcher":
                continue

            epistemic = "uncertain" if any(c in text for c in _UNCERTAIN_CUES) else "asserted"

            # 1. Alarm time
            if (tm := _TIME_RE.search(text)) and any(
                k in text for k in ("接报", "报警", "现在", "分")
            ):
                emit_add(
                    "alarm_time",
                    "subj_event",
                    "initial.alarm_time",
                    tm.group(0),
                    "原话明确报出时间",
                    turn,
                    "抽取接报/报警时间",
                )

            # 2. Declarative single-regex slots (location, incident, dispatch, contact, arrival)
            for (
                allowed_roles,
                pattern,
                pfx,
                skey,
                rel,
                expl,
                reason,
                ep_override,
            ) in _SIMPLE_SLOT_RULES:
                if role in allowed_roles and (m := pattern.search(text)):
                    emit_add(pfx, skey, rel, m.group(0), expl, turn, reason, epistemic=ep_override)

            # 3. Floor with self-correction support (ADD then CORRECT)
            floor_matches = list(_FLOOR_RE.finditer(text))
            if floor_matches and role in _CALLER_ROLES:
                if _CORRECTION_RE.search(text) and floor_claim_key is not None:
                    target_m = _AFFIRMED_FLOOR_RE.search(text) or floor_matches[-1]
                    floor_num = _parse_small_num(target_m.group(1))
                    if floor_num is not None:
                        if "地下" in target_m.group(0):
                            floor_num = -abs(floor_num)
                        corr_key = next_key("floor_corr")
                        items.append(
                            {
                                "claim": make_claim(
                                    key=corr_key,
                                    subject_key=None,
                                    relation=None,
                                    scope=None,
                                    value=floor_num,
                                    explanation="来电人明确更正楼层",
                                    turn=turn,
                                    unit="floor",
                                ),
                                "operation": {
                                    "operation_type": "CORRECT",
                                    "target_claim_keys": [floor_claim_key],
                                    "evidence_turn_ids": [turn["turn_id"]],
                                    "time_relation": "same_scope",
                                    "reason": "来电人更正楼层信息",
                                },
                            }
                        )
                        floor_claim_key = corr_key
                elif floor_claim_key is None:
                    first_m = floor_matches[0]
                    floor_num = _parse_small_num(first_m.group(1))
                    if floor_num is not None:
                        if "地下" in first_m.group(0):
                            floor_num = -abs(floor_num)
                        floor_claim_key = emit_add(
                            "floor",
                            "subj_building",
                            "incident_floor",
                            floor_num,
                            "来电人陈述事发楼层",
                            turn,
                            "抽取事发楼层",
                            scope="scene",
                            unit="floor",
                        )

            # 4. Trapped count, injured count, occupancy (NEVER fabricate 0!)
            if role in _CALLER_ROLES:
                for regex, pfx, rel, expl, reason in (
                    (
                        _TRAPPED_NUM_RE,
                        "trapped",
                        "initial.trapped_count",
                        "原话明确提及被困人数",
                        "抽取被困人数陈述",
                    ),
                    (
                        _INJURED_NUM_RE,
                        "injured",
                        "initial.injured_count",
                        "原话明确提及受伤人数",
                        "抽取受伤人数陈述",
                    ),
                ):
                    if (cm := regex.search(text)) and (
                        cnt := _parse_small_num(cm.group(1))
                    ) is not None:
                        emit_add(
                            pfx,
                            "subj_person",
                            rel,
                            cnt,
                            expl,
                            turn,
                            reason,
                            epistemic=epistemic,
                            unit="person",
                        )
                if occ_m := _OCC_RE.search(text):
                    occ_val = occ_m.group(0)
                    occ_ep = (
                        "explicit_unknown"
                        if ("不清楚" in occ_val or "不知道" in occ_val)
                        else epistemic
                    )
                    emit_add(
                        "occ",
                        "subj_person",
                        "initial.occupancy",
                        None if occ_ep == "explicit_unknown" else occ_val,
                        None if occ_ep == "explicit_unknown" else "原话人员在场陈述",
                        turn,
                        "抽取人员在场情况",
                        epistemic=occ_ep,
                    )

        issues = (
            []
            if items
            else [
                {
                    "code": "NO_EXTRACTABLE_CONTENT",
                    "description": "当前转写无明确可抽取陈述",
                    "refs": [],
                }
            ]
        )
        return {
            "transport_version": "extract_rows.1",
            "subjects": subjects,
            "items": items,
            "issues": issues,
        }

    def _replay_initial_report_route(self, user_text: str) -> dict[str, Any]:
        facts = json.loads(user_text).get("facts") or {}
        incident_text = str((facts.get("incident") or {}).get("value") or "")
        location_text = str((facts.get("location") or {}).get("value") or "")

        m = _DISTRICT_RE.search(location_text)
        district = m.group(1) if (m and m.group(1) in location_text) else None

        category_code: str | None = None
        template_id = "T001"
        evidence_fields: list[str] = []
        if incident_text:
            evidence_fields = ["incident"]
            if any(w in incident_text for w in ("积水", "内涝", "停水", "停电")):
                category_code, template_id = "50000", "T005"
            elif any(w in incident_text for w in ("电梯", "坍塌", "车祸", "救援", "被困", "泄漏")):
                category_code = "20000"
            elif any(w in incident_text for w in ("火", "烟", "燃", "焦糊")):
                category_code = "10000"
            else:
                category_code = "60000"

        def _reported_str(field_key: str, required_substr: str | None = None) -> str | None:
            fact = facts.get(field_key) or {}
            val = fact.get("value")
            if fact.get("status") == "reported" and isinstance(val, str):
                if required_substr is None or required_substr in val:
                    return val
            return None

        return {
            "schema_version": "summary_model_words.1",
            "paragraphs": [],
            "review_notes": [],
            "initial_route": {
                "category_code": category_code,
                "template_id": template_id,
                "evidence_fields": evidence_fields,
                "district": district,
                "template_slots": {
                    "alarm_time": _reported_str("alarm_time"),
                    "command_note": _reported_str("dispatch_force", "全勤指挥部"),
                    "actual_arrival_time": _reported_str("arrival", "已到场"),
                },
            },
        }

    def _replay_context_compaction(self, user_text: str) -> str:
        """Deterministic offline summary synthesis for `stage='context_compaction'`."""
        lines = [ln.strip() for ln in user_text.splitlines() if ln.strip()]
        kept: list[str] = []
        for ln in lines:
            if ln.startswith(
                ("- ", "* ", "• ", "[ENT_", "[CMP_", "警情ID", "历史摘要", "工具调用")
            ):
                kept.append(ln[:220])
            elif any(
                kw in ln
                for kw in (
                    "待核",
                    "被困",
                    "伤亡",
                    "消火栓",
                    "消防站",
                    "出动",
                    "群消息",
                    "初报",
                    "INC_",
                )
            ):
                kept.append(f"- {ln[:220]}")
            if len(kept) >= 12:
                break
        if not kept:
            kept = [f"- {' '.join(lines)[:400] or '已归档中间历史对话。'}"]
        return (
            "【历史上下文压缩摘要（离线确定性汇总）】\n"
            + "\n".join(kept)
            + "\n【防幻觉红线】未核实或为 null 的被困/伤亡人数严禁补写为 0；"
            "须继续区分群众来电(caller_unverified)、群聊动态(group_live)与现场正式反馈(field_confirmed)。"
        )
