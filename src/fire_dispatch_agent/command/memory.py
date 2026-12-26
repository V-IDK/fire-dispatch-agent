"""Pi-inspired session-tree context compaction & oversized tool-payload pruning.

1. Full raw conversation entries (user / assistant / tool / compaction) are persisted
   immutably as an append-only tree (`entry_id`, `parent_id`, `active_leaf_id`) in `storage/`.
2. When context exceeds budget (or manual `/compact` is requested), `ContextCompactor` appends
   a `compaction` checkpoint node referencing `first_kept_entry_id`, `compacted_entry_ids`,
   and `previous_compaction_id`.
3. `build_session_context()` projects the active root->leaf branch purely by entry IDs:
   `[latest compaction summary] + [kept tail entries from first_kept_entry_id..]`.
4. Oversized tool outputs & historical tool-call args are structurally pruned for LLM input
   while preserving raw payloads in `session_entries` and atomic tool-call pairing.
"""

from __future__ import annotations

import asyncio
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
_INCIDENT_ID_RE = re.compile(r"\bINC_[A-Za-z0-9_-]+\b")

_ESSENTIAL_TOOL_SCALAR_KEYS = (
    "success",
    "error",
    "status",
    "sql_id",
    "result_name",
    "record_count",
    "truncated",
    "incident_id",
    "call_count",
    "call_ids",
    "unclosed_call_ids",
    "has_upstream_view",
    "has_initial_report",
    "has_on_site_feedback",
    "source_counts",
    "message_count",
    "media_count",
    "intent",
    "chart_count",
    "table_count",
)

_TOOL_DIGEST_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("sql_id", "sql_id", False),
    ("result_name", "结果", False),
    ("incident_id", "警情", False),
    ("record_count", "记录数", True),
    ("call_count", "来电数", True),
    ("has_on_site_feedback", "有到场反馈", True),
)

_COMPACTION_SYSTEM_PROMPT = """你是消防接处警与指挥研判智能体的上下文压缩器（Context Compactor）。
请将给定的历史对话段落（以及若存在的上一次历史摘要）合并压缩为一段结构化、精炼、可供后续推理直接引用的中文背景摘要。

严格红线（绝对不得违反）：
1. 严禁编造任何未出现过的警情ID、地址、人员数量、单位名称、时间或处置结果。
2. 严禁将 null / 未提及 / 待核实 的被困或伤亡人数改写为 0；未核实项必须明确标注“待核实”。
3. 必须区分信源与核实级别：群众来电目击（caller_unverified）、群聊实时动态
   （group_live）、消防员正式现场反馈（field_confirmed），存在冲突时并列保留。
4. 保留已确认的核心结论、关键数据（警情ID、地点、力量调派、水源、重点待核项）及
   已执行的关键工具查询结论，去除冗长寒暄与重复原始表格。
5. 若输入中包含【上一次历史摘要】，必须将其关键信息增量融合到新摘要中，确保不会丢失早期重要事实。

请按如下简洁分段输出：
### 涉及警情与目标
### 已确认关键事实与数据
### 待核实与分歧项
### 关键工具查询与中间进展
"""


def _payload(entry: dict[str, Any]) -> dict[str, Any]:
    val = entry.get("payload")
    return val if isinstance(val, dict) else {}


# ----------------------------------------------------------------------
# Token Estimation (CJK-aware, zero external dependency)
# ----------------------------------------------------------------------


def estimate_tokens(text: str | None) -> int:
    """Estimate token count conservatively with CJK awareness (zero external deps)."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    other_count = len(text) - cjk_count
    return max(1, int(cjk_count * 1.15 + other_count / 3.4))


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Estimate tokens for an OpenAI-style chat message dict."""
    total = 6
    content = msg.get("content")
    if isinstance(content, str):
        total += estimate_tokens(content)
    elif content is not None:
        total += estimate_tokens(json.dumps(content, ensure_ascii=False))
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False))
    if msg.get("tool_call_id"):
        total += 4
    return total


# ----------------------------------------------------------------------
# Oversized Tool Output & Tool Arguments Compaction
# ----------------------------------------------------------------------


def _head_tail_text(text: str, max_chars: int, marker_tpl: str | None = None) -> str:
    """Truncate text keeping both head and tail with an explicit omission marker."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 32:
        return text[:max_chars]

    tpl = marker_tpl or "\n...[已省略 {omitted} 字符]...\n"
    avail = max_chars - len(tpl.format(omitted=len(text)))
    if avail < 16:
        return text[: max_chars - 3] + "..."

    head_len = max(8, int(avail * 0.62))
    tail_len = max(4, avail - head_len)
    omitted = max(1, len(text) - head_len - tail_len)
    return text[:head_len] + tpl.format(omitted=omitted) + text[-tail_len:]


def _compact_json_value(
    value: Any, *, list_head: int, list_tail: int, str_max: int, depth: int = 0
) -> Any:
    def _rec(v: Any, lh: int, lt: int, sm: int, d: int) -> Any:
        if d >= 5:
            if isinstance(v, (dict, list)):
                return _head_tail_text(json.dumps(v, ensure_ascii=False), min(sm, 180))
            return _head_tail_text(v, min(sm, 180)) if isinstance(v, str) else v
        if isinstance(v, str):
            return _head_tail_text(v, sm)
        if isinstance(v, list):
            if len(v) > lh + lt:
                nlh, nlt, nsm = max(1, lh - 1), max(1, lt - 1), max(80, sm // 2)
                return [
                    *(_rec(x, nlh, nlt, nsm, d + 1) for x in v[:lh]),
                    {"_omitted_items": len(v) - lh - lt, "_total_items": len(v)},
                    *(_rec(x, nlh, nlt, nsm, d + 1) for x in v[-lt:]),
                ]
            item_sm = max(80, sm // 2) if d >= 1 else sm
            return [_rec(x, lh, lt, item_sm, d + 1) for x in v]
        if isinstance(v, dict):
            return {
                k: (
                    val
                    if k in _ESSENTIAL_TOOL_SCALAR_KEYS
                    and isinstance(val, (bool, int, float, str, type(None)))
                    else _rec(val, lh, lt, sm, d + 1)
                )
                for k, val in v.items()
            }
        return v

    return _rec(value, list_head, list_tail, str_max, depth)


def compact_tool_output(
    raw_output: str,
    *,
    max_chars: int = 6000,
    tool_name: str | None = None,
    entry_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Structurally compact an oversized tool output for LLM input while preserving metadata."""
    raw_len = len(raw_output)
    if max_chars <= 0 or raw_len <= max_chars:
        return raw_output, {"compacted": False, "raw_chars": raw_len, "kept_chars": raw_len}

    def _meta(strategy: str, kept: int) -> dict[str, Any]:
        return {
            "compacted": True,
            "strategy": strategy,
            "raw_chars": raw_len,
            "kept_chars": kept,
            "source_entry_id": entry_id,
        }

    entry_hint = f"，完整原文条目ID={entry_id}" if entry_id else ""
    try:
        parsed = json.loads(raw_output)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        # Drop duplicate markdown table keys when structured `rows` are already present
        if isinstance(parsed.get("rows"), list):
            base_obj = {
                k: v
                for k, v in parsed.items()
                if not (k in {"markdown_table", "data"} and isinstance(v, str))
            }
        else:
            base_obj = parsed

        envelope_tags: dict[str, Any] = {"_tool_output_compacted": True, "_raw_chars": raw_len}
        if tool_name:
            envelope_tags["_tool_name"] = tool_name
        if entry_id:
            envelope_tags["_source_entry_id"] = entry_id

        for l_head, l_tail, s_max in (
            (5, 3, max(240, max_chars // 4)),
            (3, 2, max(160, max_chars // 6)),
            (2, 1, max(100, max_chars // 10)),
            (1, 1, 80),
        ):
            shrunk = _compact_json_value(
                base_obj, list_head=l_head, list_tail=l_tail, str_max=s_max
            )
            shrunk.update(
                envelope_tags,
                _note=(
                    f"工具返回过长已自动压缩（原长{raw_len}字符{entry_hint}），"
                    "仅保留头尾与关键元数据，禁止臆测已省略部分。"
                ),
            )
            serialized = json.dumps(shrunk, ensure_ascii=False)
            if len(serialized) <= max_chars:
                return serialized, _meta("json_structural", len(serialized))

        # Minimal envelope preserving essential scalars + optional preview
        minimal = {
            **envelope_tags,
            **{
                k: parsed[k]
                for k in _ESSENTIAL_TOOL_SCALAR_KEYS
                if k in parsed and isinstance(parsed[k], (bool, int, float, str, type(None)))
            },
        }
        base_serialized = json.dumps(minimal, ensure_ascii=False)
        preview_budget = max_chars - len(base_serialized) - 32
        while preview_budget >= 32:
            serialized = json.dumps(
                {**minimal, "_preview": _head_tail_text(raw_output, preview_budget)},
                ensure_ascii=False,
            )
            if len(serialized) <= max_chars:
                return serialized, _meta("json_minimal_envelope", len(serialized))
            preview_budget = int(preview_budget * 0.65)
        if len(base_serialized) <= max_chars:
            return base_serialized, _meta("json_minimal_envelope", len(base_serialized))
        bare = json.dumps(envelope_tags, ensure_ascii=False)
        if len(bare) <= max_chars:
            return bare, _meta("json_bare_envelope", len(bare))

    marker_tpl = (
        f"\n...[工具输出过长，已省略 {{omitted}} 字符；原长{raw_len}字符{entry_hint}；"
        "完整原文已保存在会话树，严禁编造省略部分]...\n"
    )
    compacted_text = _head_tail_text(raw_output, max_chars, marker_tpl=marker_tpl)
    return compacted_text, _meta("text_head_tail", len(compacted_text))


def compact_tool_call_arguments(raw_args: str, *, max_chars: int = 2000) -> str:
    """Compact oversized historical `tool_calls[].function.arguments` while keeping valid JSON."""
    if max_chars <= 0 or len(raw_args) <= max_chars:
        return raw_args
    try:
        parsed = json.loads(raw_args)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        for s_max in (max(120, max_chars // 3), max(80, max_chars // 6), 60):
            shrunk = _compact_json_value(parsed, list_head=2, list_tail=1, str_max=s_max)
            shrunk.update(_args_compacted=True, _raw_chars=len(raw_args))
            serialized = json.dumps(shrunk, ensure_ascii=False)
            if len(serialized) <= max_chars:
                return serialized

    envelope = {
        "_args_compacted": True,
        "_raw_chars": len(raw_args),
        "preview": _head_tail_text(raw_args, max(24, max_chars - 70)),
    }
    serialized = json.dumps(envelope, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return serialized
    return json.dumps({"_args_compacted": True, "_raw_chars": len(raw_args)}, ensure_ascii=False)


def summarize_tool_entry_for_compactor(entry: dict[str, Any], *, max_chars: int = 360) -> str:
    """Pre-digest a `role=='tool'` entry so huge blobs never overflow the summarizer."""
    payload = _payload(entry)
    tool_name = str(payload.get("tool_name") or "tool")
    entry_id = str(entry.get("entry_id") or "")
    raw = str(entry.get("content") or "")
    parts = [f"工具 {tool_name}({entry_id})" if entry_id else f"工具 {tool_name}"]

    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        for key, label, allow_falsy in _TOOL_DIGEST_FIELDS:
            val = parsed.get(key)
            if (val is not None) if allow_falsy else bool(val):
                parts.append(f"{label}={val}")
        if parsed.get("source_counts"):
            parts.append(f"信源计数={json.dumps(parsed['source_counts'], ensure_ascii=False)}")
        if parsed.get("review_checks"):
            parts.append("待核=" + "；".join(str(c) for c in parsed["review_checks"][:2]))
        latest = parsed.get("latest_overall")
        if isinstance(latest, dict) and latest.get("summary"):
            parts.append(f"最新({latest.get('verification_level')})={str(latest['summary'])[:100]}")
        if parsed.get("error"):
            parts.append(f"错误={str(parsed['error'])[:80]}")
        elif len(parts) == 1:
            parts.append(_head_tail_text(raw, max(120, max_chars - 60)))
    else:
        parts.append(_head_tail_text(raw, max(120, max_chars - 60)))

    return _head_tail_text(" | ".join(parts), max_chars)


# ----------------------------------------------------------------------
# Atomic Grouping, Sequence Sanitization & Pi-Style Session Projection
# ----------------------------------------------------------------------


def _group_atomic_steps(entries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group message entries into atomic units so `assistant(tool_calls)` and `tool` never split."""
    units: list[list[dict[str, Any]]] = []
    idx, total = 0, len(entries)
    while idx < total:
        cur = entries[idx]
        tool_calls = _payload(cur).get("tool_calls") if cur.get("role") == "assistant" else None
        if cur.get("role") == "assistant" and isinstance(tool_calls, list) and tool_calls:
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
    """Group chronologically ordered message entries into user-delimited Turn Units."""
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("role") == "user" and current:
            turns.append(current)
            current = [entry]
        else:
            current.append(entry)
    if current:
        turns.append(current)
    return turns


def sanitize_message_sequence(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce strict OpenAI message ordering: no orphan `tool` and no unmatched `tool_calls`."""
    cleaned: list[dict[str, Any]] = []
    idx, total = 0, len(messages)
    while idx < total:
        msg = messages[idx]
        role = msg.get("role")
        if role == "tool":
            idx += 1
            continue

        if role == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            expected_set = {
                str(tc["id"]) for tc in msg["tool_calls"] if isinstance(tc, dict) and tc.get("id")
            }
            tool_msgs: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            j = idx + 1
            while j < total and messages[j].get("role") == "tool":
                t_id = str(messages[j].get("tool_call_id") or "")
                if t_id in expected_set and t_id not in seen_ids:
                    tool_msgs.append(deepcopy(messages[j]))
                    seen_ids.add(t_id)
                j += 1

            if expected_set and expected_set.issubset(seen_ids):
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
    """Merge adjacent `role == 'user'` messages so strict chat-template providers never 400."""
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
            prev_text, curr_text = merged[-1]["content"].strip(), copied["content"].strip()
            merged[-1]["content"] = (
                f"{prev_text}\n\n{curr_text}"
                if (prev_text and curr_text)
                else (prev_text or curr_text)
            )
        else:
            merged.append(copied)
    return merged


def _entry_to_llm_message(
    entry: dict[str, Any],
    *,
    historical_tool_output_max_chars: int = 1500,
    tool_args_max_chars: int = 2000,
) -> dict[str, Any]:
    """Convert a persisted `message` session entry to an OpenAI-ready dict (pruning huge tools)."""
    role = str(entry.get("role") or "user")
    content = str(entry.get("content") or "")
    payload = _payload(entry)

    if role == "tool":
        pruned_content, _ = compact_tool_output(
            content,
            max_chars=historical_tool_output_max_chars,
            tool_name=payload.get("tool_name"),
            entry_id=entry.get("entry_id"),
        )
        return {
            "role": "tool",
            "tool_call_id": str(payload.get("tool_call_id") or ""),
            "content": pruned_content,
        }

    msg: dict[str, Any] = {"role": role, "content": content}
    if (
        role == "assistant"
        and isinstance(payload.get("tool_calls"), list)
        and payload["tool_calls"]
    ):
        compacted_calls: list[dict[str, Any]] = []
        for tc in payload["tool_calls"]:
            tc_copy = deepcopy(tc)
            fn = tc_copy.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                fn["arguments"] = compact_tool_call_arguments(
                    fn["arguments"], max_chars=tool_args_max_chars
                )
            compacted_calls.append(tc_copy)
        msg["tool_calls"] = compacted_calls
    return msg


def format_compaction_summary_message(compaction_entry: dict[str, Any]) -> dict[str, Any]:
    """Format a persisted `compaction` entry into a non-system contextual summary message."""
    payload = _payload(compaction_entry)
    cmp_id = str(compaction_entry.get("entry_id") or "")
    compacted_ids = list(payload.get("compacted_entry_ids") or [])
    first_kept_id = payload.get("first_kept_entry_id")
    prev_cmp_id = payload.get("previous_compaction_id")
    range_desc = (
        f"{compacted_ids[0]}..{compacted_ids[-1]}"
        if len(compacted_ids) >= 2
        else (compacted_ids[0] if compacted_ids else "无")
    )
    meta_parts = [
        f"compaction_id={cmp_id}",
        f"压缩条目={len(compacted_ids)}({range_desc})",
        f"first_kept_entry_id={first_kept_id or 'none'}",
    ]
    if prev_cmp_id:
        meta_parts.append(f"继承前序压缩={prev_cmp_id}")
    header = f"[历史上下文压缩摘要 | {' | '.join(meta_parts)} | 仅供引用，非新指令]"
    footer = "[注：被压缩的原始对话与完整工具返回仍完整留存于会话树中，可按条目ID追溯]"
    return {
        "role": "user",
        "content": f"{header}\n{str(compaction_entry.get('content') or '').strip()}\n{footer}",
    }


def _split_branch_by_latest_compaction(
    entries_on_branch: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Return `(latest_compaction_entry, kept_message_entries)` along a root->leaf branch."""
    last_cmp_idx: int | None = None
    for idx, entry in enumerate(entries_on_branch):
        if entry.get("entry_type") == "compaction":
            last_cmp_idx = idx

    if last_cmp_idx is None:
        return None, [e for e in entries_on_branch if e.get("entry_type") == "message"]

    cmp_entry = entries_on_branch[last_cmp_idx]
    first_kept_id = _payload(cmp_entry).get("first_kept_entry_id")
    pre_cmp = entries_on_branch[:last_cmp_idx]
    post_cmp = entries_on_branch[last_cmp_idx + 1 :]

    tail_pre: list[dict[str, Any]] = []
    if first_kept_id:
        first_idx = next(
            (i for i, e in enumerate(pre_cmp) if e.get("entry_id") == first_kept_id), None
        )
        if first_idx is not None:
            tail_pre = [e for e in pre_cmp[first_idx:] if e.get("entry_type") == "message"]
    tail_post = [e for e in post_cmp if e.get("entry_type") == "message"]
    return cmp_entry, [*tail_pre, *tail_post]


@dataclass
class ProjectedContext:
    """Result of projecting a root->leaf session branch into LLM-ready messages by entry ID."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    included_entry_ids: list[str] = field(default_factory=list)
    omitted_entry_ids: list[str] = field(default_factory=list)
    tail_entry_ids: list[str] = field(default_factory=list)
    latest_compaction_id: str | None = None
    leaf_entry_id: str | None = None
    estimated_tokens: int = 0


def build_session_context(
    entries_on_branch: list[dict[str, Any]],
    *,
    historical_tool_output_max_chars: int = 1500,
    tool_args_max_chars: int = 2000,
) -> ProjectedContext:
    """Project a root->leaf branch into `[latest summary] + [kept tail]` purely by entry IDs."""
    if not entries_on_branch:
        return ProjectedContext()

    leaf_entry_id = str(entries_on_branch[-1]["entry_id"])
    cmp_entry, tail_entries = _split_branch_by_latest_compaction(entries_on_branch)
    tail_msgs = sanitize_message_sequence(
        [
            _entry_to_llm_message(
                e,
                historical_tool_output_max_chars=historical_tool_output_max_chars,
                tool_args_max_chars=tool_args_max_chars,
            )
            for e in tail_entries
        ]
    )
    tail_ids = [str(e["entry_id"]) for e in tail_entries]

    if cmp_entry is None:
        return ProjectedContext(
            messages=tail_msgs,
            included_entry_ids=tail_ids,
            omitted_entry_ids=[],
            tail_entry_ids=tail_ids,
            latest_compaction_id=None,
            leaf_entry_id=leaf_entry_id,
            estimated_tokens=sum(estimate_message_tokens(m) for m in tail_msgs),
        )

    cmp_id = str(cmp_entry["entry_id"])
    projected_msgs = [format_compaction_summary_message(cmp_entry), *tail_msgs]
    included_set = set(tail_ids) | {cmp_id}
    omitted_ids = [
        str(e["entry_id"])
        for e in entries_on_branch
        if e.get("entry_type") == "message" and str(e["entry_id"]) not in included_set
    ]
    return ProjectedContext(
        messages=projected_msgs,
        included_entry_ids=[cmp_id, *tail_ids],
        omitted_entry_ids=omitted_ids,
        tail_entry_ids=tail_ids,
        latest_compaction_id=cmp_id,
        leaf_entry_id=leaf_entry_id,
        estimated_tokens=sum(estimate_message_tokens(m) for m in projected_msgs),
    )


# ----------------------------------------------------------------------
# Compaction Boundary Planning (Pi Tail-Only: Cumulative Summary + Recent Tail)
# ----------------------------------------------------------------------


@dataclass
class CompactionPlan:
    """Deterministic Pi-style cut plan folding everything before `first_kept_entry_id`."""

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
    tool_args_max_chars: int = 2000,
    force: bool = False,
    tokens_before: int | None = None,
) -> CompactionPlan | None:
    """Compute a Pi-style tail-only cut: fold everything before `first_kept_entry_id`."""
    if not entries_on_branch:
        return None

    parent_leaf_id = str(entries_on_branch[-1]["entry_id"])
    last_cmp, candidate_entries = _split_branch_by_latest_compaction(entries_on_branch)
    if not candidate_entries:
        return None

    effective_tokens_before = (
        tokens_before
        if tokens_before is not None
        else build_session_context(
            entries_on_branch,
            historical_tool_output_max_chars=historical_tool_output_max_chars,
            tool_args_max_chars=tool_args_max_chars,
        ).estimated_tokens
    )
    previous_compaction_id = str(last_cmp["entry_id"]) if last_cmp is not None else None
    previous_summary = str(last_cmp.get("content") or "") if last_cmp is not None else None

    def _group_tokens(group: list[dict[str, Any]]) -> int:
        return sum(
            estimate_message_tokens(
                _entry_to_llm_message(
                    e,
                    historical_tool_output_max_chars=historical_tool_output_max_chars,
                    tool_args_max_chars=tool_args_max_chars,
                )
            )
            for e in group
        )

    cand_turns = _group_turns(candidate_entries)
    if len(cand_turns) >= 2:
        effective_keep = max(1, min(keep_recent_turns, len(cand_turns) - 1))
        tail_groups: list[list[dict[str, Any]]] = []
        tail_tokens = 0
        for turn in reversed(cand_turns[1:]):
            t_toks = _group_tokens(turn)
            if not tail_groups or (
                len(tail_groups) < effective_keep and tail_tokens + t_toks <= keep_recent_tokens
            ):
                tail_groups.append(turn)
                tail_tokens += t_toks
            else:
                break
        tail_groups.reverse()
        older = cand_turns[: len(cand_turns) - len(tail_groups)]
        is_split = False
    else:
        atomic_steps = _group_atomic_steps(cand_turns[0])
        if len(atomic_steps) < 3 and not (force and len(atomic_steps) >= 2):
            return None
        tail_groups = []
        tail_tokens = 0
        for grp in reversed(atomic_steps[1:]):
            g_toks = _group_tokens(grp)
            if not tail_groups or tail_tokens + g_toks <= keep_recent_tokens:
                tail_groups.append(grp)
                tail_tokens += g_toks
            else:
                break
        tail_groups.reverse()
        older = atomic_steps[: len(atomic_steps) - len(tail_groups)]
        is_split = True

    compacted_entries = [e for grp in older for e in grp]
    tail_entries = [e for grp in tail_groups for e in grp]
    if not compacted_entries:
        return None
    return CompactionPlan(
        parent_leaf_id=parent_leaf_id,
        compacted_entries=compacted_entries,
        tail_entries=tail_entries,
        first_kept_entry_id=str(tail_entries[0]["entry_id"]) if tail_entries else None,
        previous_compaction_id=previous_compaction_id,
        previous_summary=previous_summary,
        is_split_turn=is_split,
        tokens_before=effective_tokens_before,
    )


# ----------------------------------------------------------------------
# Deterministic Anti-Hallucination Summarizer & LLM Compactor
# ----------------------------------------------------------------------


def _build_compaction_transcript(plan: CompactionPlan, *, max_chars: int = 12000) -> str:
    """Render middle entries into a bounded transcript for LLM/offline compaction."""
    lines: list[str] = []
    if plan.previous_summary:
        lines.extend(["【上一次历史摘要】", _head_tail_text(plan.previous_summary, 3000), ""])

    lines.append("【本次待压缩的中间对话与工具记录】")
    for entry in plan.compacted_entries:
        eid = str(entry.get("entry_id") or "")
        role = str(entry.get("role") or "unknown")
        inc = entry.get("incident_id")
        inc_tag = f" incident={inc}" if inc else ""
        if role == "tool":
            lines.append(f"[{eid}|tool{inc_tag}] {summarize_tool_entry_for_compactor(entry)}")
        elif role == "assistant":
            tcs = _payload(entry).get("tool_calls") or []
            if tcs:
                tc_names = ", ".join(
                    str((tc.get("function") or {}).get("name") or "tool")
                    for tc in tcs
                    if isinstance(tc, dict)
                )
                body = _head_tail_text(str(entry.get("content") or "").strip(), 160)
                lines.append(
                    f"[{eid}|assistant_tool_call{inc_tag}] 调用工具: {tc_names}"
                    + (f" 说明：{body}" if body else "")
                )
            else:
                snippet = _head_tail_text(str(entry.get("content") or "").strip(), 360)
                lines.append(f"[{eid}|assistant{inc_tag}] {snippet}")
        else:
            snippet = _head_tail_text(str(entry.get("content") or "").strip(), 260)
            lines.append(f"[{eid}|{role}{inc_tag}] {snippet}")
    return _head_tail_text("\n".join(lines), max_chars)


def build_deterministic_compaction_summary(
    plan: CompactionPlan,
    *,
    custom_instructions: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a deterministic, grounded Chinese compaction summary (zero LLM / safe fallback)."""
    incident_ids: list[str] = []
    user_points: list[str] = []
    assistant_points: list[str] = []
    tool_digests: list[str] = []
    pending_notes: list[str] = []

    def _add_unique(target: list[str], item: str, limit: int = 8) -> None:
        clean = item.strip()
        if clean and clean not in target and len(target) < limit:
            target.append(clean)

    for entry in plan.compacted_entries:
        inc = entry.get("incident_id")
        if isinstance(inc, str) and inc.strip():
            _add_unique(incident_ids, inc.strip())
        content = str(entry.get("content") or "").strip()
        for found_inc in _INCIDENT_ID_RE.findall(content):
            _add_unique(incident_ids, found_inc)

        role, eid = str(entry.get("role") or ""), str(entry.get("entry_id") or "")
        if role == "user":
            _add_unique(user_points, f"[{eid}] {_head_tail_text(content, 120)}")
        elif role == "assistant" and not _payload(entry).get("tool_calls") and content:
            _add_unique(assistant_points, f"[{eid}] {_head_tail_text(content, 180)}")
            if any(kw in content for kw in ("待核", "未核实", "暂无消防员到场", "争议")):
                _add_unique(pending_notes, f"[{eid}] {_head_tail_text(content, 140)}", limit=6)
        elif role == "tool":
            digest = summarize_tool_entry_for_compactor(entry, max_chars=220)
            _add_unique(tool_digests, digest)
            if "待核=" in digest:
                _add_unique(pending_notes, digest, limit=6)

    sections: list[str] = []
    if plan.previous_summary:
        sections.append(
            f"### 承接前序历史摘要（{plan.previous_compaction_id}）\n"
            + _head_tail_text(plan.previous_summary.strip(), 700)
        )
    if incident_ids:
        sections.append("### 涉及警情\n- " + "、".join(incident_ids))
    if user_points:
        sections.append("### 中间轮次指挥员关注点\n" + "\n".join(f"- {p}" for p in user_points))
    if assistant_points:
        sections.append(
            "### 中间轮次已输出研判与结论\n" + "\n".join(f"- {p}" for p in assistant_points)
        )
    if tool_digests:
        sections.append("### 中间工具查询摘要\n" + "\n".join(f"- {d}" for d in tool_digests))
    if pending_notes:
        sections.append("### 待核实与关键提醒\n" + "\n".join(f"- {p}" for p in pending_notes))
    if custom_instructions and custom_instructions.strip():
        sections.append(f"### 压缩附加重点\n- {custom_instructions.strip()[:200]}")

    sections.append(
        "### 防幻觉与信源红线\n"
        "- 严禁将 null / 未提及 / 待核实的被困或伤亡人数改写为 0。\n"
        "- 回答时须区分群众来电目击(caller_unverified)、群聊动态(group_live)"
        "与现场正式反馈(field_confirmed)。"
    )
    return "\n\n".join(sections), {
        "mode": "deterministic",
        "incident_ids": incident_ids,
        "compacted_count": len(plan.compacted_entries),
        "tool_call_digest_count": len(tool_digests),
        "is_split_turn": plan.is_split_turn,
    }


def _prune_tool_messages(messages: list[dict[str, Any]], *, max_chars: int, args_max: int) -> None:
    """In-place tighten tool outputs and assistant tool_call arguments."""
    for msg in messages:
        if msg.get("role") == "tool":
            msg["content"], _ = compact_tool_output(
                str(msg.get("content") or ""), max_chars=max_chars
            )
        elif msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = compact_tool_call_arguments(
                        fn["arguments"], max_chars=args_max
                    )


class ContextCompactor:
    """Pi-style append-only session tree compactor & live ReAct overflow guard."""

    def __init__(
        self,
        *,
        repo: StorageRepository,
        llm_client: Any = None,
        settings: Settings | None = None,
    ) -> None:
        self.repo = repo
        self.llm_client = llm_client
        self.settings = settings or get_settings()

    def build_context(
        self, conversation_id: str, *, leaf_id: str | None = None
    ) -> ProjectedContext:
        """Project active branch (`leaf_id` or `active_leaf_id`) to LLM messages via entry IDs."""
        branch = self.repo.get_session_branch(conversation_id, leaf_id=leaf_id)
        return build_session_context(
            branch,
            historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
            tool_args_max_chars=self.settings.tool_args_max_chars,
        )

    def should_compact(
        self, conversation_id: str, *, leaf_id: str | None = None, extra_tokens: int = 0
    ) -> bool:
        """Return True when active branch estimated tokens exceed compaction trigger threshold."""
        if not self.settings.context_compaction_enabled:
            return False
        proj = self.build_context(conversation_id, leaf_id=leaf_id)
        return (proj.estimated_tokens + max(0, extra_tokens)) >= (
            self.settings.context_compact_trigger_tokens
        )

    def _build_llm_compaction_request(
        self, plan: CompactionPlan, *, custom_instructions: str | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        user_prompt = _build_compaction_transcript(plan)
        if custom_instructions and custom_instructions.strip():
            user_prompt += f"\n\n【本次压缩额外关注要求】\n{custom_instructions.strip()}"
        msgs = [
            {"role": "system", "content": _COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        meta = {
            "compacted_count": len(plan.compacted_entries),
            "previous_compaction_id": plan.previous_compaction_id,
        }
        return msgs, meta

    def _summarize_sync(
        self, plan: CompactionPlan, *, custom_instructions: str | None = None
    ) -> tuple[str, dict[str, Any]]:
        det_summary, det_details = build_deterministic_compaction_summary(
            plan, custom_instructions=custom_instructions
        )
        complete_fn = getattr(self.llm_client, "complete", None)
        if self.settings.is_offline or not callable(complete_fn):
            return det_summary, det_details
        msgs, meta = self._build_llm_compaction_request(
            plan, custom_instructions=custom_instructions
        )
        try:
            resp = complete_fn(
                msgs,
                stage="context_compaction",
                max_tokens=min(1200, self.settings.llm_max_tokens),
                metadata=meta,
            )
            if llm_text := str(getattr(resp, "content", "") or "").strip():
                return llm_text, {**det_details, "mode": "llm"}
        except Exception as exc:
            det_details["llm_fallback_error"] = f"{type(exc).__name__}: {exc}"
        return det_summary, det_details

    async def _summarize_async(
        self, plan: CompactionPlan, *, custom_instructions: str | None = None
    ) -> tuple[str, dict[str, Any]]:
        det_summary, det_details = build_deterministic_compaction_summary(
            plan, custom_instructions=custom_instructions
        )
        if self.settings.is_offline or self.llm_client is None:
            return det_summary, det_details
        acomplete_fn = getattr(self.llm_client, "acomplete", None)
        complete_fn = getattr(self.llm_client, "complete", None)
        if not callable(acomplete_fn) and not callable(complete_fn):
            return det_summary, det_details
        msgs, meta = self._build_llm_compaction_request(
            plan, custom_instructions=custom_instructions
        )
        max_toks = min(1200, self.settings.llm_max_tokens)
        try:
            if callable(acomplete_fn):
                resp = await acomplete_fn(
                    msgs, stage="context_compaction", max_tokens=max_toks, metadata=meta
                )
            else:
                resp = await asyncio.to_thread(
                    complete_fn,
                    msgs,
                    stage="context_compaction",
                    max_tokens=max_toks,
                    metadata=meta,
                )
            if llm_text := str(getattr(resp, "content", "") or "").strip():
                return llm_text, {**det_details, "mode": "llm"}
        except Exception as exc:
            det_details["llm_fallback_error"] = f"{type(exc).__name__}: {exc}"
        return det_summary, det_details

    def _prepare_compaction(
        self,
        conversation_id: str,
        conv: dict[str, Any] | None,
        branch: list[dict[str, Any]],
        *,
        leaf_id: str | None,
        trigger: str,
        force: bool,
    ) -> tuple[CompactionPlan | None, dict[str, Any] | None, bool]:
        proj = build_session_context(
            branch,
            historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
            tool_args_max_chars=self.settings.tool_args_max_chars,
        )
        active_leaf = conv.get("active_leaf_id") if conv else proj.leaf_entry_id

        def _skip(reason: str) -> dict[str, Any]:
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
            return (
                None,
                _skip("当前上下文估算 token 低于自动压缩阈值；如需强制压缩请设置 force=true。"),
                False,
            )

        plan = plan_compaction(
            branch,
            keep_recent_turns=self.settings.context_keep_recent_turns,
            keep_recent_tokens=self.settings.context_keep_recent_tokens,
            historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
            tool_args_max_chars=self.settings.tool_args_max_chars,
            force=force,
            tokens_before=proj.estimated_tokens,
        )
        if plan is None:
            return None, _skip("会话轮次或可压缩历史内容不足，暂无需压缩。"), False

        should_advance = (
            leaf_id is None or conv is None or conv.get("active_leaf_id") == plan.parent_leaf_id
        )
        return plan, None, should_advance

    def _persist_compaction(
        self,
        *,
        conversation_id: str,
        conv: dict[str, Any] | None,
        plan: CompactionPlan,
        summary_text: str,
        details: dict[str, Any],
        trigger: str,
        advance_leaf: bool = True,
    ) -> dict[str, Any]:
        compacted_ids = [str(e["entry_id"]) for e in plan.compacted_entries]
        cmp_entry_id = f"CMP_{uuid.uuid4().hex[:12]}"

        tail_msgs = sanitize_message_sequence(
            [
                _entry_to_llm_message(
                    e,
                    historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
                    tool_args_max_chars=self.settings.tool_args_max_chars,
                )
                for e in plan.tail_entries
            ]
        )
        preview_entry = {
            "entry_id": cmp_entry_id,
            "entry_type": "compaction",
            "content": summary_text,
            "payload": {
                "first_kept_entry_id": plan.first_kept_entry_id,
                "compacted_entry_ids": compacted_ids,
                "previous_compaction_id": plan.previous_compaction_id,
            },
        }
        exact_tokens_after = estimate_message_tokens(
            format_compaction_summary_message(preview_entry)
        ) + sum(estimate_message_tokens(m) for m in tail_msgs)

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
                "tokens_after": exact_tokens_after,
                "trigger": trigger,
                "details": details,
            },
            token_estimate=estimate_tokens(summary_text),
            entry_id=cmp_entry_id,
            advance_leaf=advance_leaf,
        )
        resolved_active_leaf = (
            entry["entry_id"]
            if advance_leaf
            else (conv.get("active_leaf_id") if conv else entry["entry_id"])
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
            "tokens_after": exact_tokens_after,
            "trigger": trigger,
            "mode": details.get("mode", "deterministic"),
            "summary": summary_text,
            "active_leaf_id": resolved_active_leaf,
        }

    @staticmethod
    def _record_compact_span(span: Any, result: dict[str, Any]) -> None:
        span.set_attributes(
            {
                "compact.skipped": False,
                "compact.compacted_count": result["compacted_count"],
                "compact.tokens_before": result["tokens_before"],
                "compact.tokens_after": result["tokens_after"],
                "compact.entry_id": result["compaction_entry_id"],
            }
        )

    def compact(
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
        custom_instructions: str | None = None,
        trigger: str = "manual",
        force: bool = False,
    ) -> dict[str, Any]:
        """Synchronously compact the active session branch and append a compaction node."""
        with get_tracer().start_span(
            "command.context_compact",
            kind="internal",
            attributes={"conversation_id": conversation_id, "trigger": trigger, "force": force},
        ) as span:
            conv = self.repo.get_conversation(conversation_id)
            branch = self.repo.get_session_branch(conversation_id, leaf_id=leaf_id)
            plan, skipped, should_advance = self._prepare_compaction(
                conversation_id, conv, branch, leaf_id=leaf_id, trigger=trigger, force=force
            )
            if skipped is not None or plan is None:
                span.set_attribute("compact.skipped", True)
                return skipped  # type: ignore[return-value]
            summary_text, details = self._summarize_sync(
                plan, custom_instructions=custom_instructions
            )
            result = self._persist_compaction(
                conversation_id=conversation_id,
                conv=conv,
                plan=plan,
                summary_text=summary_text,
                details=details,
                trigger=trigger,
                advance_leaf=should_advance,
            )
            self._record_compact_span(span, result)
            return result

    async def acompact(
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
        custom_instructions: str | None = None,
        trigger: str = "manual",
        force: bool = False,
    ) -> dict[str, Any]:
        """Asynchronously compact the active session branch and append a compaction node."""
        async with get_tracer().astart_span(
            "command.context_compact",
            kind="internal",
            attributes={"conversation_id": conversation_id, "trigger": trigger, "force": force},
        ) as span:
            conv = await asyncio.to_thread(self.repo.get_conversation, conversation_id)
            branch = await asyncio.to_thread(
                self.repo.get_session_branch, conversation_id, leaf_id=leaf_id
            )
            plan, skipped, should_advance = self._prepare_compaction(
                conversation_id, conv, branch, leaf_id=leaf_id, trigger=trigger, force=force
            )
            if skipped is not None or plan is None:
                span.set_attribute("compact.skipped", True)
                return skipped  # type: ignore[return-value]
            summary_text, details = await self._summarize_async(
                plan, custom_instructions=custom_instructions
            )
            result = await asyncio.to_thread(
                self._persist_compaction,
                conversation_id=conversation_id,
                conv=conv,
                plan=plan,
                summary_text=summary_text,
                details=details,
                trigger=trigger,
                advance_leaf=should_advance,
            )
            self._record_compact_span(span, result)
            return result

    def compact_in_turn_messages(
        self, messages: list[dict[str, Any]], *, max_tokens: int | None = None
    ) -> list[dict[str, Any]]:
        """Guard a live multi-step ReAct loop against mid-turn overflow without breaking tools."""
        budget = max_tokens or self.settings.context_compact_trigger_tokens
        current = coalesce_consecutive_user_messages(sanitize_message_sequence(messages))
        if sum(estimate_message_tokens(m) for m in current) <= budget:
            return current

        system_msgs: list[dict[str, Any]] = []
        body: list[dict[str, Any]] = []
        for msg in current:
            if msg.get("role") == "system":
                system_msgs = [msg]
            else:
                body.append(msg)

        # Find start of the latest assistant(tool_calls)+tool group
        last_tool_idx = next(
            (i for i in range(len(body) - 1, -1, -1) if body[i].get("role") == "tool"), -1
        )
        latest_group_start = len(body)
        if last_tool_idx >= 0:
            j = last_tool_idx
            while j >= 0 and body[j].get("role") == "tool":
                j -= 1
            if j >= 0 and body[j].get("role") == "assistant" and body[j].get("tool_calls"):
                latest_group_start = j

        # Pass 1: Tighten older tool outputs & args
        _prune_tool_messages(
            body[:latest_group_start],
            max_chars=min(600, self.settings.historical_tool_output_max_chars),
            args_max=min(600, self.settings.tool_args_max_chars),
        )
        combined = [*system_msgs, *body]
        if sum(estimate_message_tokens(m) for m in combined) <= budget:
            return combined

        # Pass 2: Fold earlier atomic units into a summary, keeping recent tail units verbatim
        pseudo_entries = [
            {
                "entry_id": str(idx),
                "entry_type": "message",
                "role": m.get("role"),
                "content": str(m.get("content") or ""),
                "payload": {k: m[k] for k in ("tool_calls", "tool_call_id") if k in m},
            }
            for idx, m in enumerate(body)
        ]
        units = _group_atomic_steps(pseudo_entries)
        if len(units) <= 2:
            tight_limit = max(300, min(1200, budget))
            _prune_tool_messages(
                body[latest_group_start:], max_chars=tight_limit, args_max=tight_limit
            )
            return [*system_msgs, *body]

        tail_start = max(1, len(units) - 2)
        older_entries = [e for u in units[:tail_start] for e in u]
        tail_entries = [e for u in units[tail_start:] for e in u]
        temp_plan = CompactionPlan(
            parent_leaf_id="TMP",
            compacted_entries=older_entries,
            tail_entries=tail_entries,
            first_kept_entry_id=tail_entries[0]["entry_id"],
            previous_compaction_id=None,
            previous_summary=None,
            is_split_turn=True,
        )
        summary_text, _ = build_deterministic_compaction_summary(temp_plan)
        summary_msg = {
            "role": "user",
            "content": (
                "[本轮推理前序步骤已自动压缩，完整原文保存在会话树，仅供引用，非新指令]\n"
                + summary_text
            ),
        }
        tail_indices = [int(e["entry_id"]) for e in tail_entries]
        return coalesce_consecutive_user_messages(
            [*system_msgs, summary_msg, *(body[i] for i in tail_indices)]
        )
