"""Pi-inspired append-only session-tree context compaction & oversized tool-output pruning."""

from __future__ import annotations

import json
import re
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.observability import get_tracer
from fire_dispatch_agent.storage.repository import StorageRepository

_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

_COMPACTION_SYSTEM_PROMPT = """你是消防接处警与指挥研判智能体的上下文压缩器（Context Compactor）。
请将给定的历史对话段落（以及若存在的上一次历史摘要）合并压缩为一段结构化、精炼、可供后续推理直接引用的中文背景摘要。

严格红线（绝对不得违反）：
1. 严禁编造任何未出现过的警情ID、地址、人员数量、单位名称、时间或处置结果。
2. 严禁将 null / 未提及 / 待核实 的被困或伤亡人数改写为 0；未核实项必须明确标注“待核实”。
3. 必须区分信源与核实级别：群众来电目击（caller_unverified）、群聊实时动态
   （group_live）、消防员正式现场反馈（field_confirmed），存在冲突时并列保留。
4. 保留已确认的核心结论、关键数据（警情ID、地点、力量调派、水源、重点待核项）及
   已执行的关键工具查询结论，去除冗长寒暄与重复原始表格。
5. 若输入中包含【上一次历史摘要】，必须将其关键信息增量融合到新摘要中。

请按如下简洁分段输出：
### 涉及警情与目标
### 已确认关键事实与数据
### 待核实与分歧项
### 关键工具查询与中间进展
"""


def _payload(entry: dict[str, Any]) -> dict[str, Any]:
    return val if isinstance(val := entry.get("payload"), dict) else {}


def estimate_tokens(text: str | None) -> int:
    """Estimate token count conservatively with CJK awareness."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    return max(1, int(cjk * 1.15 + (len(text) - cjk) / 3.4))


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    total = 6 + (4 if msg.get("tool_call_id") else 0)
    content = msg.get("content")
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif content is not None:
        total += estimate_tokens(json.dumps(content, ensure_ascii=False))
    if isinstance(tcs := msg.get("tool_calls"), list) and tcs:
        total += estimate_tokens(json.dumps(tcs, ensure_ascii=False))
    return total


def _head_tail(text: str, max_chars: int, marker: str = "\n...[已省略 {n} 字符]...\n") -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 32:
        return text[:max_chars]
    avail = max_chars - len(marker.format(n=len(text)))
    if avail < 16:
        return text[: max_chars - 3] + "..."
    head = max(8, int(avail * 0.62))
    tail = max(4, avail - head)
    return text[:head] + marker.format(n=max(1, len(text) - head - tail)) + text[-tail:]


def _shrink_json(val: Any, *, head: int, tail: int, str_max: int, depth: int = 0) -> Any:
    if depth >= 4:
        return _head_tail(
            json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val),
            min(str_max, 160),
        )
    if isinstance(val, str):
        return _head_tail(val, str_max)
    if isinstance(val, list):
        if len(val) > head + tail:
            return [
                *(
                    _shrink_json(
                        x,
                        head=max(1, head - 1),
                        tail=max(1, tail - 1),
                        str_max=max(80, str_max // 2),
                        depth=depth + 1,
                    )
                    for x in val[:head]
                ),
                {"_omitted_items": len(val) - head - tail, "_total_items": len(val)},
                *(
                    _shrink_json(
                        x,
                        head=max(1, head - 1),
                        tail=max(1, tail - 1),
                        str_max=max(80, str_max // 2),
                        depth=depth + 1,
                    )
                    for x in val[-tail:]
                ),
            ]
        return [
            _shrink_json(
                x,
                head=head,
                tail=tail,
                str_max=max(80, str_max // 2) if depth else str_max,
                depth=depth + 1,
            )
            for x in val
        ]
    if isinstance(val, dict):
        return {
            k: _shrink_json(v, head=head, tail=tail, str_max=str_max, depth=depth + 1)
            for k, v in val.items()
        }
    return val


def compact_tool_output(
    raw_output: str,
    *,
    max_chars: int = 6000,
    tool_name: str | None = None,
    entry_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Structurally compact an oversized tool output for LLM context while keeping metadata."""
    raw_len = len(raw_output)
    if max_chars <= 0 or raw_len <= max_chars:
        return raw_output, {"compacted": False, "raw_chars": raw_len, "kept_chars": raw_len}

    hint = f"，完整原文条目ID={entry_id}" if entry_id else ""
    try:
        parsed = json.loads(raw_output)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        base = {
            k: v
            for k, v in parsed.items()
            if not (
                isinstance(parsed.get("rows"), list)
                and k in {"markdown_table", "data"}
                and isinstance(v, str)
            )
        }
        tags = {
            "_tool_output_compacted": True,
            "_raw_chars": raw_len,
            **({"_tool_name": tool_name} if tool_name else {}),
            **({"_source_entry_id": entry_id} if entry_id else {}),
        }
        for l_head, l_tail, s_max in (
            (4, 2, max(200, max_chars // 4)),
            (2, 1, max(100, max_chars // 8)),
        ):
            shrunk = _shrink_json(base, head=l_head, tail=l_tail, str_max=s_max)
            shrunk.update(
                tags,
                _note=f"工具返回过长已自动压缩（原长{raw_len}字符{hint}），仅保留头尾与元数据。",
            )
            serialized = json.dumps(shrunk, ensure_ascii=False)
            if len(serialized) <= max_chars:
                return serialized, {
                    "compacted": True,
                    "strategy": "json_structural",
                    "raw_chars": raw_len,
                    "kept_chars": len(serialized),
                    "source_entry_id": entry_id,
                }

    marker = (
        f"\n...[工具输出过长，已省略 {{n}} 字符；原长{raw_len}字符{hint}；"
        "完整原文保存在会话树]...\n"
    )
    compacted = _head_tail(raw_output, max_chars, marker=marker)
    return compacted, {
        "compacted": True,
        "strategy": "text_head_tail",
        "raw_chars": raw_len,
        "kept_chars": len(compacted),
        "source_entry_id": entry_id,
    }


def _group_atomic_steps(entries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    units: list[list[dict[str, Any]]] = []
    idx, total = 0, len(entries)
    while idx < total:
        cur = entries[idx]
        if cur.get("role") == "assistant" and _payload(cur).get("tool_calls"):
            group = [cur]
            idx += 1
            while idx < total and entries[idx].get("role") == "tool":
                group.append(entries[idx])
                idx += 1
            units.append(group)
        else:
            units.append([cur])
            idx += 1
    return units


def _group_turns(entries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    turns: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for e in entries:
        if e.get("role") == "user" and cur:
            turns.append(cur)
            cur = [e]
        else:
            cur.append(e)
    if cur:
        turns.append(cur)
    return turns


def sanitize_message_sequence(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce OpenAI chat ordering: no orphan `tool` and no unmatched `tool_calls`."""
    cleaned: list[dict[str, Any]] = []
    idx, total = 0, len(messages)
    while idx < total:
        msg = messages[idx]
        if msg.get("role") == "tool":
            idx += 1
            continue
        if (
            msg.get("role") == "assistant"
            and isinstance(msg.get("tool_calls"), list)
            and msg["tool_calls"]
        ):
            expected = {
                str(tc["id"]) for tc in msg["tool_calls"] if isinstance(tc, dict) and tc.get("id")
            }
            tool_msgs, seen = [], set()
            j = idx + 1
            while j < total and messages[j].get("role") == "tool":
                tid = str(messages[j].get("tool_call_id") or "")
                if tid in expected and tid not in seen:
                    tool_msgs.append(deepcopy(messages[j]))
                    seen.add(tid)
                j += 1
            if expected and expected.issubset(seen):
                cleaned.append(deepcopy(msg))
                cleaned.extend(tool_msgs)
            elif str(msg.get("content") or "").strip():
                stripped = deepcopy(msg)
                stripped.pop("tool_calls", None)
                cleaned.append(stripped)
            idx = j
            continue
        cleaned.append(deepcopy(msg))
        idx += 1
    return cleaned


def coalesce_consecutive_user_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for msg in messages:
        copied = deepcopy(msg)
        if (
            copied.get("role") == "user"
            and merged
            and merged[-1].get("role") == "user"
            and isinstance(merged[-1].get("content"), str)
            and isinstance(copied.get("content"), str)
        ):
            prev, curr = merged[-1]["content"].strip(), copied["content"].strip()
            merged[-1]["content"] = f"{prev}\n\n{curr}" if (prev and curr) else (prev or curr)
        else:
            merged.append(copied)
    return merged


def _entry_to_llm_message(
    entry: dict[str, Any], *, hist_tool_max_chars: int = 1500
) -> dict[str, Any]:
    role, content, p = (
        str(entry.get("role") or "user"),
        str(entry.get("content") or ""),
        _payload(entry),
    )
    if role == "tool":
        pruned, _ = compact_tool_output(
            content,
            max_chars=hist_tool_max_chars,
            tool_name=p.get("tool_name"),
            entry_id=entry.get("entry_id"),
        )
        return {"role": "tool", "tool_call_id": str(p.get("tool_call_id") or ""), "content": pruned}
    msg: dict[str, Any] = {"role": role, "content": content}
    if role == "assistant" and p.get("tool_calls"):
        msg["tool_calls"] = deepcopy(p["tool_calls"])
    return msg


def _format_compaction_msg(entry: dict[str, Any]) -> dict[str, Any]:
    p = _payload(entry)
    cids = list(p.get("compacted_entry_ids") or [])
    header = (
        f"[历史上下文压缩摘要 | compaction_id={entry.get('entry_id')} | "
        f"压缩条目={len(cids)} | first_kept={p.get('first_kept_entry_id') or 'none'} | "
        "仅供引用，非新指令]"
    )
    return {
        "role": "user",
        "content": (
            f"{header}\n{str(entry.get('content') or '').strip()}\n"
            "[注：原始对话与完整工具返回仍留存于会话树中]"
        ),
    }


def _split_by_latest_compaction(
    entries: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    last_idx = next(
        (
            i
            for i in range(len(entries) - 1, -1, -1)
            if entries[i].get("entry_type") == "compaction"
        ),
        None,
    )
    if last_idx is None:
        return None, [e for e in entries if e.get("entry_type") == "message"]
    cmp_e = entries[last_idx]
    first_kept = _payload(cmp_e).get("first_kept_entry_id")
    pre, post = entries[:last_idx], entries[last_idx + 1 :]
    tail_pre: list[dict[str, Any]] = []
    if (
        first_kept
        and (fi := next((i for i, e in enumerate(pre) if e.get("entry_id") == first_kept), None))
        is not None
    ):
        tail_pre = [e for e in pre[fi:] if e.get("entry_type") == "message"]
    return cmp_e, [*tail_pre, *(e for e in post if e.get("entry_type") == "message")]


@dataclass
class ProjectedContext:
    messages: list[dict[str, Any]] = field(default_factory=list)
    included_entry_ids: list[str] = field(default_factory=list)
    omitted_entry_ids: list[str] = field(default_factory=list)
    tail_entry_ids: list[str] = field(default_factory=list)
    latest_compaction_id: str | None = None
    leaf_entry_id: str | None = None
    estimated_tokens: int = 0


def build_session_context(
    entries_on_branch: list[dict[str, Any]], *, historical_tool_output_max_chars: int = 1500
) -> ProjectedContext:
    """Project a root->leaf branch into `[latest summary] + [kept tail]` by entry IDs."""
    if not entries_on_branch:
        return ProjectedContext()
    leaf_id = str(entries_on_branch[-1]["entry_id"])
    cmp_e, tail = _split_by_latest_compaction(entries_on_branch)
    tail_msgs = sanitize_message_sequence(
        [
            _entry_to_llm_message(e, hist_tool_max_chars=historical_tool_output_max_chars)
            for e in tail
        ]
    )
    tail_ids = [str(e["entry_id"]) for e in tail]

    if cmp_e is None:
        return ProjectedContext(
            messages=tail_msgs,
            included_entry_ids=tail_ids,
            tail_entry_ids=tail_ids,
            leaf_entry_id=leaf_id,
            estimated_tokens=sum(estimate_message_tokens(m) for m in tail_msgs),
        )
    cmp_id = str(cmp_e["entry_id"])
    msgs = [_format_compaction_msg(cmp_e), *tail_msgs]
    inc_set = set(tail_ids) | {cmp_id}
    omitted = [
        str(e["entry_id"])
        for e in entries_on_branch
        if e.get("entry_type") == "message" and str(e["entry_id"]) not in inc_set
    ]
    return ProjectedContext(
        messages=msgs,
        included_entry_ids=[cmp_id, *tail_ids],
        omitted_entry_ids=omitted,
        tail_entry_ids=tail_ids,
        latest_compaction_id=cmp_id,
        leaf_entry_id=leaf_id,
        estimated_tokens=sum(estimate_message_tokens(m) for m in msgs),
    )


@dataclass
class CompactionPlan:
    parent_leaf_id: str
    compacted_entries: list[dict[str, Any]]
    tail_entries: list[dict[str, Any]]
    first_kept_entry_id: str | None
    previous_compaction_id: str | None
    previous_summary: str | None
    is_split_turn: bool = False
    tokens_before: int = 0


def plan_compaction(
    entries_on_branch: list[dict[str, Any]],
    *,
    keep_recent_turns: int = 2,
    keep_recent_tokens: int = 6000,
    historical_tool_output_max_chars: int = 1500,
    force: bool = False,
    tokens_before: int | None = None,
) -> CompactionPlan | None:
    if not entries_on_branch:
        return None
    last_cmp, cands = _split_by_latest_compaction(entries_on_branch)
    if not cands:
        return None
    tok_before = (
        tokens_before
        if tokens_before is not None
        else build_session_context(
            entries_on_branch, historical_tool_output_max_chars=historical_tool_output_max_chars
        ).estimated_tokens
    )

    def _grp_toks(grp: list[dict[str, Any]]) -> int:
        return sum(
            estimate_message_tokens(
                _entry_to_llm_message(e, hist_tool_max_chars=historical_tool_output_max_chars)
            )
            for e in grp
        )

    turns = _group_turns(cands)
    if len(turns) >= 2:
        eff_keep = max(1, min(keep_recent_turns, len(turns) - 1))
        tail_grps, t_toks = [], 0
        for turn in reversed(turns[1:]):
            tt = _grp_toks(turn)
            if not tail_grps or (len(tail_grps) < eff_keep and t_toks + tt <= keep_recent_tokens):
                tail_grps.append(turn)
                t_toks += tt
            else:
                break
        tail_grps.reverse()
        older, is_split = turns[: len(turns) - len(tail_grps)], False
    else:
        steps = _group_atomic_steps(turns[0])
        if len(steps) < 3 and not (force and len(steps) >= 2):
            return None
        tail_grps, t_toks = [], 0
        for grp in reversed(steps[1:]):
            gt = _grp_toks(grp)
            if not tail_grps or t_toks + gt <= keep_recent_tokens:
                tail_grps.append(grp)
                t_toks += gt
            else:
                break
        tail_grps.reverse()
        older, is_split = steps[: len(steps) - len(tail_grps)], True

    compacted = [e for g in older for e in g]
    tail = [e for g in tail_grps for e in g]
    if not compacted:
        return None
    return CompactionPlan(
        parent_leaf_id=str(entries_on_branch[-1]["entry_id"]),
        compacted_entries=compacted,
        tail_entries=tail,
        first_kept_entry_id=str(tail[0]["entry_id"]) if tail else None,
        previous_compaction_id=str(last_cmp["entry_id"]) if last_cmp else None,
        previous_summary=str(last_cmp.get("content") or "") if last_cmp else None,
        is_split_turn=is_split,
        tokens_before=tok_before,
    )


def _render_compaction_transcript(plan: CompactionPlan, *, max_chars: int = 12000) -> str:
    lines: list[str] = []
    if plan.previous_summary:
        lines.extend(["【上一次历史摘要】", _head_tail(plan.previous_summary, 3000), ""])
    lines.append("【本次待压缩的中间对话与工具记录】")
    for e in plan.compacted_entries:
        eid, role = str(e.get("entry_id") or ""), str(e.get("role") or "unknown")
        inc_tag = f" incident={e['incident_id']}" if e.get("incident_id") else ""
        if role == "tool":
            tname = str(_payload(e).get("tool_name") or "tool")
            lines.append(
                f"[{eid}|tool:{tname}{inc_tag}] {_head_tail(str(e.get('content') or ''), 320)}"
            )
        elif role == "assistant" and (tcs := _payload(e).get("tool_calls")):
            names = ", ".join(
                str((tc.get("function") or {}).get("name") or "tool")
                for tc in tcs
                if isinstance(tc, dict)
            )
            lines.append(f"[{eid}|assistant_tool_call{inc_tag}] 调用工具: {names}")
        else:
            lines.append(
                f"[{eid}|{role}{inc_tag}] {_head_tail(str(e.get('content') or '').strip(), 320)}"
            )
    return _head_tail("\n".join(lines), max_chars)


class ContextCompactor:
    """Append-only session-tree compactor & in-turn ReAct context-budget guard."""

    def __init__(
        self, *, repo: StorageRepository, llm_client: Any = None, settings: Settings | None = None
    ) -> None:
        self.repo = repo
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def build_context(
        self, conversation_id: str, *, leaf_id: str | None = None
    ) -> ProjectedContext:
        return build_session_context(
            self.repo.get_session_branch(conversation_id, leaf_id=leaf_id),
            historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
        )

    def should_compact(
        self, conversation_id: str, *, leaf_id: str | None = None, extra_tokens: int = 0
    ) -> bool:
        if not self.settings.context_compaction_enabled:
            return False
        proj = self.build_context(conversation_id, leaf_id=leaf_id)
        return (
            proj.estimated_tokens + max(0, extra_tokens)
        ) >= self.settings.context_compact_trigger_tokens

    def _summarize(
        self, plan: CompactionPlan, *, custom_instructions: str | None = None
    ) -> tuple[str, str]:
        transcript = _render_compaction_transcript(plan)
        if custom_instructions and custom_instructions.strip():
            transcript += f"\n\n【本次压缩额外关注要求】\n{custom_instructions.strip()}"
        complete_fn = getattr(self.llm_client, "complete", None)
        if callable(complete_fn):
            try:
                resp = complete_fn(
                    [
                        {"role": "system", "content": _COMPACTION_SYSTEM_PROMPT},
                        {"role": "user", "content": transcript},
                    ],
                    stage="context_compaction",
                    max_tokens=min(1200, self.settings.llm_max_tokens),
                )
                if text := str(getattr(resp, "content", "") or "").strip():
                    return text, "llm"
            except Exception:
                pass
        return _head_tail(transcript, 1600), "transcript_fallback"

    def compact(
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
        custom_instructions: str | None = None,
        trigger: str = "manual",
        force: bool = False,
    ) -> dict[str, Any]:
        """Compact active branch and append an immutable `compaction` node."""
        with get_tracer().start_span(
            "command.context_compact",
            kind="internal",
            attributes={"conversation_id": conversation_id, "trigger": trigger, "force": force},
        ) as span:
            conv = self.repo.get_conversation(conversation_id)
            branch = self.repo.get_session_branch(conversation_id, leaf_id=leaf_id)
            proj = build_session_context(
                branch,
                historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
            )
            active_leaf = conv.get("active_leaf_id") if conv else proj.leaf_entry_id

            def _skip(reason: str) -> dict[str, Any]:
                span.set_attribute("compact.skipped", True)
                return {
                    "compacted": False,
                    "reason": reason,
                    "conversation_id": conversation_id,
                    "tokens_before": proj.estimated_tokens,
                    "tokens_after": proj.estimated_tokens,
                    "active_leaf_id": active_leaf,
                }

            if (
                not force
                and trigger == "manual"
                and proj.estimated_tokens < self.settings.context_compact_trigger_tokens
            ):
                return _skip(
                    "当前上下文估算 token 低于自动压缩阈值；如需强制压缩请设置 force=true。"
                )

            plan = plan_compaction(
                branch,
                keep_recent_turns=self.settings.context_keep_recent_turns,
                keep_recent_tokens=self.settings.context_keep_recent_tokens,
                historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
                force=force,
                tokens_before=proj.estimated_tokens,
            )
            if plan is None:
                return _skip("会话轮次或可压缩历史内容不足，暂无需压缩。")

            summary_text, mode = self._summarize(plan, custom_instructions=custom_instructions)
            compacted_ids = [str(e["entry_id"]) for e in plan.compacted_entries]
            cmp_id = f"CMP_{uuid.uuid4().hex[:12]}"
            tail_msgs = sanitize_message_sequence(
                [
                    _entry_to_llm_message(
                        e, hist_tool_max_chars=self.settings.historical_tool_output_max_chars
                    )
                    for e in plan.tail_entries
                ]
            )
            tokens_after = estimate_message_tokens(
                _format_compaction_msg(
                    {
                        "entry_id": cmp_id,
                        "content": summary_text,
                        "payload": {
                            "first_kept_entry_id": plan.first_kept_entry_id,
                            "compacted_entry_ids": compacted_ids,
                        },
                    }
                )
            ) + sum(estimate_message_tokens(m) for m in tail_msgs)
            advance = (
                leaf_id is None or conv is None or conv.get("active_leaf_id") == plan.parent_leaf_id
            )

            entry = self.repo.append_session_entry(
                conversation_id=conversation_id,
                entry_type="compaction",
                role=None,
                parent_id=plan.parent_leaf_id,
                incident_id=conv.get("incident_id") if conv else None,
                content=summary_text,
                payload={
                    "first_kept_entry_id": plan.first_kept_entry_id,
                    "compacted_entry_ids": compacted_ids,
                    "previous_compaction_id": plan.previous_compaction_id,
                    "is_split_turn": plan.is_split_turn,
                    "tokens_before": plan.tokens_before,
                    "tokens_after": tokens_after,
                    "trigger": trigger,
                    "mode": mode,
                },
                token_estimate=estimate_tokens(summary_text),
                entry_id=cmp_id,
                advance_leaf=advance,
            )
            span.set_attributes(
                {
                    "compact.skipped": False,
                    "compact.compacted_count": len(compacted_ids),
                    "compact.tokens_before": plan.tokens_before,
                    "compact.tokens_after": tokens_after,
                    "compact.entry_id": entry["entry_id"],
                }
            )
            return {
                "compacted": True,
                "conversation_id": conversation_id,
                "compaction_entry_id": entry["entry_id"],
                "parent_id": entry["parent_id"],
                "first_kept_entry_id": plan.first_kept_entry_id,
                "compacted_entry_ids": compacted_ids,
                "compacted_count": len(compacted_ids),
                "previous_compaction_id": plan.previous_compaction_id,
                "is_split_turn": plan.is_split_turn,
                "tokens_before": plan.tokens_before,
                "tokens_after": tokens_after,
                "trigger": trigger,
                "mode": mode,
                "summary": summary_text,
                "active_leaf_id": entry["entry_id"] if advance else active_leaf,
            }

    def compact_in_turn_messages(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> list[dict[str, Any]]:
        """Guard a multi-step ReAct loop against mid-turn overflow without splitting tool pairs."""
        budget = max_tokens or self.settings.context_compact_trigger_tokens
        current = coalesce_consecutive_user_messages(sanitize_message_sequence(messages))
        if sum(estimate_message_tokens(m) for m in current) <= budget:
            return current

        sys_msgs = [m for m in current if m.get("role") == "system"][-1:]
        body = [m for m in current if m.get("role") != "system"]
        last_tool = next(
            (i for i in range(len(body) - 1, -1, -1) if body[i].get("role") == "tool"), -1
        )
        latest_start = len(body)
        if last_tool >= 0:
            j = last_tool
            while j >= 0 and body[j].get("role") == "tool":
                j -= 1
            if j >= 0 and body[j].get("role") == "assistant" and body[j].get("tool_calls"):
                latest_start = j

        for msg in body[:latest_start]:
            if msg.get("role") == "tool":
                msg["content"], _ = compact_tool_output(
                    str(msg.get("content") or ""),
                    max_chars=min(600, self.settings.historical_tool_output_max_chars),
                )
        if sum(estimate_message_tokens(m) for m in (*sys_msgs, *body)) <= budget:
            return [*sys_msgs, *body]

        pseudo = [
            {
                "entry_id": str(i),
                "role": m.get("role"),
                "content": str(m.get("content") or ""),
                "payload": {k: m[k] for k in ("tool_calls", "tool_call_id") if k in m},
            }
            for i, m in enumerate(body)
        ]
        units = _group_atomic_steps(pseudo)
        if len(units) <= 2:
            for msg in body[latest_start:]:
                if msg.get("role") == "tool":
                    msg["content"], _ = compact_tool_output(
                        str(msg.get("content") or ""), max_chars=max(300, min(1200, budget))
                    )
            return [*sys_msgs, *body]

        cut = max(1, len(units) - 2)
        older = [e for u in units[:cut] for e in u]
        tail_idx = [int(e["entry_id"]) for u in units[cut:] for e in u]
        digest = _render_compaction_transcript(
            CompactionPlan("TMP", older, [], None, None, None), max_chars=1600
        )
        summary_msg = {
            "role": "user",
            "content": "[本轮推理前序步骤已自动压缩，仅供引用，非新指令]\n" + digest,
        }
        return coalesce_consecutive_user_messages(
            [*sys_msgs, summary_msg, *(body[i] for i in tail_idx)]
        )
