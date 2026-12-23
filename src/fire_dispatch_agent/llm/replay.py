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
_DISTRICT_RE = re.compile(r"(?:[\u4e00-\u9fa5]{2,4}市)?([^\s，。！？市省「」]{2,4}(?:区|县))")
_FLOOR_RE = re.compile(r"(?:地下)?(\d{1,2}|[一二三四五六七八九十]{1,2})(?:楼|层)")
_TRAPPED_NUM_RE = re.compile(r"(\d+|[一二两三四五六七八九])\s*(?:个)?人(?:被困|困在|出不来)")
_INJURED_NUM_RE = re.compile(r"(\d+|[一二两三四五六七八九])\s*(?:个)?人(?:受伤|烫伤|烧伤|伤)")
_UNCERTAIN_CUES = ("好像", "可能", "估计", "大概", "不清楚", "不知道", "听不清", "不确定")
_TIME_RE = re.compile(r"(\d{1,2}[点时:]\d{1,2}分?)")
_CORRECTION_RE = re.compile(r"说错了|看错了|不是.{1,6}[，, ]?是")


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


def _find_verbatim_span(text: str, pattern: re.Pattern[str]) -> str | None:
    match = pattern.search(text)
    return match.group(0) if match else None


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

    def register_response(self, key: str, payload: Any) -> None:
        """Register an explicit deterministic response for a stage or `(stage:call_id)` key."""
        self.scripted_responses[key] = payload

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
                if stage == "speaker_roles":
                    payload = self._replay_speaker_roles(user_text)
                elif stage == "knowledge_plan":
                    payload = self._replay_knowledge_plan(user_text)
                elif stage == "extraction":
                    payload = self._replay_extraction(user_text)
                elif stage == "initial_report_route":
                    payload = self._replay_initial_report_route(user_text)
                elif stage == "context_compaction":
                    payload = self._replay_context_compaction(user_text)
                else:
                    payload = {"message": "offline replay response", "stage": stage}

            if isinstance(payload, (dict, list)):
                content = json.dumps(payload, ensure_ascii=False)
                parsed = payload
            else:
                content = str(payload)
                parsed = None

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
                    elapsed = (time.perf_counter() - started) * 1000.0
                    self.ledger.append(
                        request_id=request_id,
                        attempt_id=attempt_id,
                        stage=stage,
                        model=self.model_name,
                        status="schema_failed",
                        latency_ms=elapsed,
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
                    "llm.reasoning_tokens": usage["reasoning_tokens"],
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
        if json_schema is not None:
            StrictValidator(json_schema).validate(data)
        if post_validator is not None:
            post_validator(data)
        return data

    async def acomplete_json(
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
        return self.complete_json(
            messages,
            stage=stage,
            json_schema=json_schema,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
            post_validator=post_validator,
        )

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[StreamChunk]:
        resp = self.complete(
            messages,
            stage=stage,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        if resp.reasoning_content:
            yield StreamChunk(event_type="reasoning", delta=resp.reasoning_content)
        if resp.content:
            yield StreamChunk(event_type="content", delta=resp.content)
        yield StreamChunk(event_type="final", response=resp)

    async def acomplete(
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
        return self.complete(
            messages,
            stage=stage,
            tools=tools,
            json_schema=json_schema,
            json_object=json_object,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
        )

    async def astream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        stage: str = "generic",
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        for chunk in self.stream_complete(
            messages,
            stage=stage,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata,
        ):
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
        if call_id and f"{stage}:{call_id}" in self.scripted_responses:
            value = self.scripted_responses[f"{stage}:{call_id}"]
            return value() if callable(value) else value
        if stage in self.scripted_responses:
            value = self.scripted_responses[stage]
            return value() if callable(value) else value
        return None

    def _replay_speaker_roles(self, user_text: str) -> dict[str, Any]:
        role_input = json.loads(user_text)
        turns_by_speaker: dict[str, list[dict[str, Any]]] = {
            sid: [] for sid in role_input.get("speaker_ids", [])
        }
        for turn in role_input.get("turns", []):
            sid = turn.get("speaker_id")
            if sid in turns_by_speaker:
                turns_by_speaker[sid].append(turn)

        groups = []
        for sid in role_input.get("speaker_ids", []):
            caller_ids: list[str] = []
            dispatcher_ids: list[str] = []
            for turn in turns_by_speaker.get(sid, []):
                text = str(turn.get("text") or "")
                is_disp = any(cue in text for cue in _DISPATCHER_CUES)
                is_caller = (not is_disp) and any(cue in text for cue in _CALLER_CUES)
                if is_disp:
                    dispatcher_ids.append(turn["turn_id"])
                if is_caller:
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
        queries: list[dict[str, str]] = [
            {"role": "WRITING", "query": "接警摘要 初报模板 T001 T005 未提及不等于无伤亡"}
        ]
        if any(w in joined for w in ("烟", "火", "着火", "明火")):
            queries.append({"role": "SCENE", "query": "冒烟与确认火灾区分 被困人数核实 接警规范"})
        if any(w in joined for w in ("积水", "内涝", "停水", "停电", "电梯")):
            queries.append({"role": "SCENE", "query": "社会民生救助 积水内涝 电梯困人 接警核实"})
        district_match = _DISTRICT_RE.search(joined)
        if district_match:
            queries.append({"role": "ALIAS", "query": f"{district_match.group(1)} 地名 辖区 道路"})
        return {"queries": queries[:8]}

    def _replay_extraction(self, user_text: str) -> dict[str, Any]:
        view = json.loads(user_text)
        task = view["task_input"]
        turns = task["turns"]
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

        subjects: list[dict[str, Any]] = []
        items: list[dict[str, Any]] = []
        issues: list[dict[str, Any]] = []
        seq = 0

        def next_key(prefix: str) -> str:
            nonlocal seq
            seq += 1
            return f"{prefix}_{seq}"

        event_turn_id = next(
            (t["turn_id"] for t in turns if t.get("role") == "caller"),
            turns[0]["turn_id"],
        )
        subjects.append(
            {
                "key": "subj_event",
                "subject_type": "event",
                "label": "当前接报警情",
                "parent_key": None,
                "evidence_turn_ids": [event_turn_id],
            }
        )
        subjects.append(
            {
                "key": "subj_building",
                "subject_type": "incident_building",
                "label": "事发建筑或场所",
                "parent_key": "subj_event",
                "evidence_turn_ids": [event_turn_id],
            }
        )
        subjects.append(
            {
                "key": "subj_person",
                "subject_type": "trapped_person",
                "label": "现场涉及人员",
                "parent_key": "subj_building",
                "evidence_turn_ids": [event_turn_id],
            }
        )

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
            polarity: str = "positive",
            speech_act: str = "statement",
            unit: str | None = None,
            time_text: str | None = None,
            extra_turn_ids: list[str] | None = None,
            context_required: bool = False,
        ) -> dict[str, Any]:
            ev_ids = [turn["turn_id"]]
            for extra in extra_turn_ids or []:
                if extra not in ev_ids:
                    ev_ids.append(extra)
            value_proposal = (
                None
                if value is None
                else {
                    "value": value,
                    "basis": {
                        "kind": "literal",
                        "refs": [],
                        "explanation": explanation or "直接来自原话字面陈述",
                    },
                }
            )
            return {
                "key": key,
                "subject_key": subject_key,
                "relation": relation,
                "scope": scope,
                "value_proposal": value_proposal,
                "unit": unit,
                "normalization_candidates": [],
                "knowledge_rule_refs": [],
                "polarity": polarity,
                "epistemic": epistemic,
                "speech_act": speech_act,
                "source_kind": turn["role"],
                "source_context": None,
                "time_text": time_text,
                "context_required": context_required,
                "evidence_turn_ids": ev_ids,
            }

        def add_op(reason: str) -> dict[str, Any]:
            return {
                "operation_type": "ADD",
                "target_claim_keys": [],
                "evidence_turn_ids": [],
                "time_relation": "not_applicable",
                "reason": reason,
            }

        floor_claim_key: str | None = None
        for turn in turns:
            text = str(turn.get("text") or "")
            role = str(turn.get("role") or "unknown")
            # Pure questions are kept out of ADD facts
            if text.endswith(("？", "?")) and role == "dispatcher":
                continue

            is_uncertain = any(c in text for c in _UNCERTAIN_CUES)
            epistemic = "uncertain" if is_uncertain else "asserted"

            # 1. Alarm time (explicit time expression)
            time_span = _find_verbatim_span(text, _TIME_RE)
            if time_span and any(k in text for k in ("接报", "报警", "现在", "分")):
                items.append(
                    {
                        "claim": make_claim(
                            key=next_key("alarm_time"),
                            subject_key="subj_event",
                            relation="initial.alarm_time",
                            scope="initial",
                            value=time_span,
                            explanation="原话明确报出时间",
                            turn=turn,
                        ),
                        "operation": add_op("抽取接报/报警时间"),
                    }
                )

            # 2. Location (district / road / community / garage)
            loc_match = re.search(
                r"(?:[\u4e00-\u9fa5]{2,5}市)?[\u4e00-\u9fa5]{2,5}(?:区|县)[\u4e00-\u9fa5A-Za-z0-9号栋单元层楼路街大道小区车库广场大厦厂房]+",
                text,
            )
            if loc_match and role in {"caller", "third_party"}:
                loc_val = loc_match.group(0)
                items.append(
                    {
                        "claim": make_claim(
                            key=next_key("loc"),
                            subject_key="subj_building",
                            relation="initial.location",
                            scope="initial",
                            value=loc_val,
                            explanation="来电人原话陈述事发地点",
                            turn=turn,
                        ),
                        "operation": add_op("抽取事发地点"),
                    }
                )

            # 3. Incident / observed phenomenon (strictly preserving smoke vs fire!)
            inc_match = re.search(
                r"(?:楼道|窗户|阳台|厨房|地下车库|配电房|仓库|房间|屋里)?(?:正在|一直在|突然)?(?:冒浓烟|冒黑烟|冒烟|起火|着火|明火|积水|内涝|停电|停水|电梯困人|燃气泄漏)[^，。！？]*",
                text,
            )
            if inc_match and role in {"caller", "third_party"}:
                inc_val = inc_match.group(0)
                items.append(
                    {
                        "claim": make_claim(
                            key=next_key("inc"),
                            subject_key="subj_event",
                            relation="initial.incident",
                            scope="initial",
                            value=inc_val,
                            explanation="来电人原话描述现场现象",
                            turn=turn,
                        ),
                        "operation": add_op("抽取警情现象描述"),
                    }
                )

            # 4. Floor with self-correction support (ADD then CORRECT)
            floor_matches = list(_FLOOR_RE.finditer(text))
            if floor_matches and role in {"caller", "third_party"}:
                if _CORRECTION_RE.search(text) and floor_claim_key is not None:
                    affirmed = re.search(
                        r"(?<!不)是\s*(?:地下)?(\d{1,2}|[一二三四五六七八九十]{1,2})(?:楼|层)",
                        text,
                    )
                    target_match = affirmed if affirmed is not None else floor_matches[-1]
                    floor_num = _parse_small_num(target_match.group(1))
                    if floor_num is not None:
                        if "地下" in target_match.group(0):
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
                        floor_claim_key = next_key("floor")
                        items.append(
                            {
                                "claim": make_claim(
                                    key=floor_claim_key,
                                    subject_key="subj_building",
                                    relation="incident_floor",
                                    scope="scene",
                                    value=floor_num,
                                    explanation="来电人陈述事发楼层",
                                    turn=turn,
                                    unit="floor",
                                ),
                                "operation": add_op("抽取事发楼层"),
                            }
                        )

            # 5. Trapped count & occupancy (NEVER fabricate 0!)
            trap_m = _TRAPPED_NUM_RE.search(text)
            if trap_m and role in {"caller", "third_party"}:
                cnt = _parse_small_num(trap_m.group(1))
                if cnt is not None:
                    items.append(
                        {
                            "claim": make_claim(
                                key=next_key("trapped"),
                                subject_key="subj_person",
                                relation="initial.trapped_count",
                                scope="initial",
                                value=cnt,
                                explanation="原话明确提及被困人数",
                                turn=turn,
                                epistemic=epistemic,
                                unit="person",
                            ),
                            "operation": add_op("抽取被困人数陈述"),
                        }
                    )

            inj_m = _INJURED_NUM_RE.search(text)
            if inj_m and role in {"caller", "third_party"}:
                cnt = _parse_small_num(inj_m.group(1))
                if cnt is not None:
                    items.append(
                        {
                            "claim": make_claim(
                                key=next_key("injured"),
                                subject_key="subj_person",
                                relation="initial.injured_count",
                                scope="initial",
                                value=cnt,
                                explanation="原话明确提及受伤人数",
                                turn=turn,
                                epistemic=epistemic,
                                unit="person",
                            ),
                            "operation": add_op("抽取受伤人数陈述"),
                        }
                    )

            occ_m = re.search(
                r"(?:好像|大概|估计|不清楚)?(?:有人被困|有[^，。！？]{1,8}人被困|没人|没有人|家里没人|不清楚有没有人|里面有人)[^，。！？]*",
                text,
            )
            if occ_m and role in {"caller", "third_party"}:
                occ_val = occ_m.group(0)
                occ_ep = (
                    "explicit_unknown"
                    if ("不清楚" in occ_val or "不知道" in occ_val)
                    else epistemic
                )
                items.append(
                    {
                        "claim": make_claim(
                            key=next_key("occ"),
                            subject_key="subj_person",
                            relation="initial.occupancy",
                            scope="initial",
                            value=None if occ_ep == "explicit_unknown" else occ_val,
                            explanation=None
                            if occ_ep == "explicit_unknown"
                            else "原话人员在场陈述",
                            turn=turn,
                            epistemic=occ_ep,
                        ),
                        "operation": add_op("抽取人员在场情况"),
                    }
                )

            # 6. Dispatch force, contact & arrival (distinguish ETA vs actual arrival!)
            if role == "dispatcher":
                disp_m = re.search(r"已(?:调派|派出)[^，。！？]+", text)
                if disp_m:
                    items.append(
                        {
                            "claim": make_claim(
                                key=next_key("disp"),
                                subject_key="subj_event",
                                relation="initial.dispatch_force",
                                scope="initial",
                                value=disp_m.group(0),
                                explanation="接警员明确告知出动力量",
                                turn=turn,
                            ),
                            "operation": add_op("抽取出动力量"),
                        }
                    )
                contact_m = re.search(r"(?:保持电话畅通|稍后[^，。！？]*联系)[^，。！？]*", text)
                if contact_m:
                    items.append(
                        {
                            "claim": make_claim(
                                key=next_key("contact"),
                                subject_key="subj_event",
                                relation="initial.contact",
                                scope="initial",
                                value=contact_m.group(0),
                                explanation="接警员明确告知后续联络安排",
                                turn=turn,
                            ),
                            "operation": add_op("抽取处置沟通安排"),
                        }
                    )
                eta_m = re.search(
                    r"(?:预计)?(?:几分钟|约\d+分钟|马上)[^，。！？]*(?:到|赶到)[^，。！？]*", text
                )
                if eta_m:
                    items.append(
                        {
                            "claim": make_claim(
                                key=next_key("eta"),
                                subject_key="subj_event",
                                relation="initial.arrival",
                                scope="initial",
                                value=eta_m.group(0),
                                explanation="接警员告知预计到达时间，非实际到场",
                                turn=turn,
                                epistemic="estimated",
                            ),
                            "operation": add_op("抽取预计到场信息"),
                        }
                    )

        if not items:
            issues.append(
                {
                    "code": "NO_EXTRACTABLE_CONTENT",
                    "description": "当前转写无明确可抽取陈述",
                    "refs": [],
                }
            )

        return {
            "transport_version": "extract_rows.1",
            "subjects": subjects,
            "items": items,
            "issues": issues,
        }

    def _replay_initial_report_route(self, user_text: str) -> dict[str, Any]:
        material = json.loads(user_text)
        facts = material.get("facts") or {}
        incident_text = str((facts.get("incident") or {}).get("value") or "")
        location_text = str((facts.get("location") or {}).get("value") or "")

        district: str | None = None
        m = _DISTRICT_RE.search(location_text)
        if m and m.group(1) in location_text:
            district = m.group(1)

        category_code: str | None = None
        template_id = "T001"
        evidence_fields: list[str] = []

        if incident_text:
            evidence_fields = ["incident"]
            if any(w in incident_text for w in ("积水", "内涝", "停水", "停电")):
                category_code = "50000"
                template_id = "T005"
            elif any(w in incident_text for w in ("电梯", "坍塌", "车祸", "救援", "被困", "泄漏")):
                category_code = "20000"
                template_id = "T001"
            elif any(w in incident_text for w in ("火", "烟", "燃", "焦糊")):
                category_code = "10000"
                template_id = "T001"
            else:
                category_code = "60000"
                template_id = "T001"

        alarm_fact = facts.get("alarm_time") or {}
        alarm_slot = (
            alarm_fact.get("value")
            if alarm_fact.get("status") == "reported" and isinstance(alarm_fact.get("value"), str)
            else None
        )
        disp_fact = facts.get("dispatch_force") or {}
        command_slot = (
            disp_fact.get("value")
            if disp_fact.get("status") == "reported"
            and isinstance(disp_fact.get("value"), str)
            and "全勤指挥部" in disp_fact["value"]
            else None
        )
        # Never treat estimated ETA ("几分钟就到") as actual arrival time!
        arr_fact = facts.get("arrival") or {}
        arrival_slot = (
            arr_fact.get("value")
            if arr_fact.get("status") == "reported"
            and isinstance(arr_fact.get("value"), str)
            and "已到场" in arr_fact["value"]
            else None
        )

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
                    "alarm_time": alarm_slot,
                    "command_note": command_slot,
                    "actual_arrival_time": arrival_slot,
                },
            },
        }

    def _replay_context_compaction(self, user_text: str) -> str:
        """Deterministic offline summary synthesis for `stage='context_compaction'`."""
        lines = [ln.strip() for ln in user_text.splitlines() if ln.strip()]
        kept_bullets: list[str] = []
        for ln in lines:
            if ln.startswith(
                ("- ", "* ", "• ", "[ENT_", "[CMP_", "警情ID", "历史摘要", "工具调用")
            ):
                kept_bullets.append(ln[:220])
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
                kept_bullets.append(f"- {ln[:220]}")
            if len(kept_bullets) >= 12:
                break
        if not kept_bullets:
            snippet = " ".join(lines)[:400]
            kept_bullets = [f"- {snippet or '已归档中间历史对话。'}"]
        return (
            "【历史上下文压缩摘要（离线确定性汇总）】\n"
            + "\n".join(kept_bullets)
            + "\n【防幻觉红线】未核实或为 null 的被困/伤亡人数严禁补写为 0；"
            "须继续区分群众来电(caller_unverified)、群聊动态(group_live)与现场正式反馈(field_confirmed)。"
        )
