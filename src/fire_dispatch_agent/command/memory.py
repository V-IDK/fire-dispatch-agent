"""Pi-inspired session-tree context compaction, oversized tool-payload pruning & trim hook.

Architecture:
1. Full raw conversation entries (user / assistant / tool / compaction) are persisted
   immutably as an append-only tree (`entry_id`, `parent_id`, `active_leaf_id`) in Layer 2
   `storage/` (`session_entries`).
2. When context grows past budget (or manual `/compact` is requested), `ContextCompactor`
   appends a `compaction` checkpoint node referencing:
   - `first_kept_entry_id`: Pi-style pointer to the oldest recent entry retained verbatim
   - `compacted_entry_ids`: exact earlier entries folded into the cumulative summary
   - `previous_compaction_id`: parent compaction link for cumulative iterative compaction
3. `build_session_context()` projects the active root->leaf branch into an LLM-ready
   message list purely by selecting entry IDs:
   `[latest compaction summary] + [kept tail entries from firstKeptEntryId..]`.
   All compacted original entries stay intact in SQLite for audit, branching, and rewinding.
4. Oversized tool outputs and historical tool-call arguments are structurally pruned for
   LLM consumption while preserving raw payloads in `session_entries` and atomic
   `assistant(tool_calls)` <-> `tool` pairing.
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


# ----------------------------------------------------------------------
# Token Estimation (CJK-aware, zero external dependency)
# ----------------------------------------------------------------------


def estimate_tokens(text: str | None) -> int:
    """Estimate token count conservatively with CJK awareness (zero external deps)."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    other_count = len(text) - cjk_count
    est = int(cjk_count * 1.15 + other_count / 3.4)
    return max(1, est)


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Estimate tokens for an OpenAI-style chat message dict."""
    total = 6  # role & message framing overhead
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


def estimate_entry_tokens(entry: dict[str, Any]) -> int:
    """Estimate tokens for a persisted `session_entries` record."""
    if int(entry.get("token_estimate") or 0) > 0:
        return int(entry["token_estimate"])
    payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
    msg: dict[str, Any] = {
        "role": entry.get("role") or "user",
        "content": entry.get("content") or "",
    }
    if payload.get("tool_calls"):
        msg["tool_calls"] = payload["tool_calls"]
    if payload.get("tool_call_id"):
        msg["tool_call_id"] = payload["tool_call_id"]
    return estimate_message_tokens(msg)


# ----------------------------------------------------------------------
# Oversized Tool Output & Tool Arguments Compaction
# ----------------------------------------------------------------------


def _head_tail_text(text: str, max_chars: int, marker_tpl: str | None = None) -> str:
    """Truncate text keeping both head and tail with an explicit omission marker."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 32:
        return text[:max_chars]

    sample_marker = (
        marker_tpl.format(omitted=len(text))
        if marker_tpl
        else f"\n...[已省略 {len(text)} 字符]...\n"
    )
    avail = max_chars - len(sample_marker)
    if avail < 16:
        return text[: max_chars - 3] + "..."

    head_len = max(8, int(avail * 0.62))
    tail_len = max(4, avail - head_len)
    omitted = max(1, len(text) - head_len - tail_len)
    marker = (
        marker_tpl.format(omitted=omitted) if marker_tpl else f"\n...[已省略 {omitted} 字符]...\n"
    )
    if len(marker) + head_len + tail_len > max_chars:
        head_len = max(4, max_chars - len(marker) - tail_len)
    if len(marker) + head_len + tail_len > max_chars:
        tail_len = max(0, max_chars - len(marker) - head_len)
    if tail_len == 0:
        return (text[: max(0, max_chars - len(marker))] + marker)[:max_chars]
    return text[:head_len] + marker + text[-tail_len:]


def _compact_json_value(
    value: Any,
    *,
    list_head: int,
    list_tail: int,
    str_max: int,
    depth: int = 0,
) -> Any:
    if depth >= 5:
        if isinstance(value, (dict, list)):
            raw = json.dumps(value, ensure_ascii=False)
            return _head_tail_text(raw, min(str_max, 180))
        if isinstance(value, str):
            return _head_tail_text(value, min(str_max, 180))
        return value

    if isinstance(value, str):
        return _head_tail_text(value, str_max)

    if isinstance(value, list):
        total = len(value)
        if total > list_head + list_tail:
            kept_head = [
                _compact_json_value(
                    item,
                    list_head=max(1, list_head - 1),
                    list_tail=max(1, list_tail - 1),
                    str_max=max(80, str_max // 2),
                    depth=depth + 1,
                )
                for item in value[:list_head]
            ]
            kept_tail = [
                _compact_json_value(
                    item,
                    list_head=max(1, list_head - 1),
                    list_tail=max(1, list_tail - 1),
                    str_max=max(80, str_max // 2),
                    depth=depth + 1,
                )
                for item in value[-list_tail:]
            ]
            return [
                *kept_head,
                {"_omitted_items": total - list_head - list_tail, "_total_items": total},
                *kept_tail,
            ]
        return [
            _compact_json_value(
                item,
                list_head=list_head,
                list_tail=list_tail,
                str_max=max(80, str_max // 2) if depth >= 1 else str_max,
                depth=depth + 1,
            )
            for item in value
        ]

    if isinstance(value, dict):
        compacted: dict[str, Any] = {}
        for k, v in value.items():
            if k in _ESSENTIAL_TOOL_SCALAR_KEYS and isinstance(
                v, (bool, int, float, str, type(None))
            ):
                compacted[k] = v
            else:
                compacted[k] = _compact_json_value(
                    v,
                    list_head=list_head,
                    list_tail=list_tail,
                    str_max=str_max,
                    depth=depth + 1,
                )
        return compacted

    return value


def compact_tool_output(
    raw_output: str,
    *,
    max_chars: int = 6000,
    tool_name: str | None = None,
    entry_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Structurally compact an oversized tool output for LLM consumption while preserving metadata.

    Raw tool output remains intact in `session_entries`; the returned string is guaranteed
    to be `<= max_chars` and explicitly indicates omitted segments & traceability `entry_id`.
    """
    raw_len = len(raw_output)
    if max_chars <= 0 or raw_len <= max_chars:
        return raw_output, {"compacted": False, "raw_chars": raw_len, "kept_chars": raw_len}

    entry_hint = f"，完整原文条目ID={entry_id}" if entry_id else ""
    parsed: Any = None
    try:
        parsed = json.loads(raw_output)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        has_dup_table = isinstance(parsed.get("rows"), list) and (
            isinstance(parsed.get("markdown_table"), str) or isinstance(parsed.get("data"), str)
        )
        base_obj = (
            {
                k: v
                for k, v in parsed.items()
                if not (
                    (k == "markdown_table" and isinstance(v, str))
                    or (k == "data" and isinstance(v, str))
                )
            }
            if has_dup_table
            else parsed
        )
        profiles = (
            (5, 3, max(240, max_chars // 4)),
            (3, 2, max(160, max_chars // 6)),
            (2, 1, max(100, max_chars // 10)),
            (1, 1, 80),
        )
        for l_head, l_tail, s_max in profiles:
            shrunk = _compact_json_value(
                base_obj, list_head=l_head, list_tail=l_tail, str_max=s_max
            )
            if isinstance(shrunk, dict):
                shrunk["_tool_output_compacted"] = True
                shrunk["_raw_chars"] = raw_len
                if tool_name:
                    shrunk["_tool_name"] = tool_name
                if entry_id:
                    shrunk["_source_entry_id"] = entry_id
                shrunk["_note"] = (
                    f"工具返回过长已自动压缩（原长{raw_len}字符{entry_hint}），"
                    "仅保留头尾与关键元数据，禁止臆测已省略部分。"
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

        # Minimal JSON fallback preserving key metadata + escaped-safe head/tail preview
        minimal: dict[str, Any] = {
            "_tool_output_compacted": True,
            "_raw_chars": raw_len,
        }
        if tool_name:
            minimal["_tool_name"] = tool_name
        if entry_id:
            minimal["_source_entry_id"] = entry_id
        for key in _ESSENTIAL_TOOL_SCALAR_KEYS:
            if key in parsed and isinstance(parsed[key], (bool, int, float, str, type(None))):
                minimal[key] = parsed[key]

        base_serialized = json.dumps(minimal, ensure_ascii=False)
        preview_budget = max_chars - len(base_serialized) - 32
        while preview_budget >= 32:
            trial = dict(minimal)
            trial["_preview"] = _head_tail_text(raw_output, preview_budget)
            serialized = json.dumps(trial, ensure_ascii=False)
            if len(serialized) <= max_chars:
                return serialized, {
                    "compacted": True,
                    "strategy": "json_minimal_envelope",
                    "raw_chars": raw_len,
                    "kept_chars": len(serialized),
                    "source_entry_id": entry_id,
                }
            preview_budget = int(preview_budget * 0.65)

        if len(base_serialized) <= max_chars:
            return base_serialized, {
                "compacted": True,
                "strategy": "json_minimal_envelope",
                "raw_chars": raw_len,
                "kept_chars": len(base_serialized),
                "source_entry_id": entry_id,
            }

        bare = json.dumps(
            {
                "_tool_output_compacted": True,
                "_raw_chars": raw_len,
                **({"_source_entry_id": entry_id} if entry_id else {}),
            },
            ensure_ascii=False,
        )
        if len(bare) <= max_chars:
            return bare, {
                "compacted": True,
                "strategy": "json_bare_envelope",
                "raw_chars": raw_len,
                "kept_chars": len(bare),
                "source_entry_id": entry_id,
            }

    marker_tpl = (
        f"\n...[工具输出过长，已省略 {{omitted}} 字符；原长{raw_len}字符{entry_hint}；"
        "完整原文已保存在会话树，严禁编造省略部分]...\n"
    )
    compacted_text = _head_tail_text(raw_output, max_chars, marker_tpl=marker_tpl)
    return compacted_text, {
        "compacted": True,
        "strategy": "text_head_tail",
        "raw_chars": raw_len,
        "kept_chars": len(compacted_text),
        "source_entry_id": entry_id,
    }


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
            if isinstance(shrunk, dict):
                shrunk["_args_compacted"] = True
                shrunk["_raw_chars"] = len(raw_args)
            serialized = json.dumps(shrunk, ensure_ascii=False)
            if len(serialized) <= max_chars:
                return serialized

    envelope_overhead = 70
    preview_budget = max(24, max_chars - envelope_overhead)
    envelope = {
        "_args_compacted": True,
        "_raw_chars": len(raw_args),
        "preview": _head_tail_text(raw_args, preview_budget),
    }
    serialized = json.dumps(envelope, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return serialized
    return json.dumps({"_args_compacted": True, "_raw_chars": len(raw_args)}, ensure_ascii=False)


def summarize_tool_entry_for_compactor(entry: dict[str, Any], *, max_chars: int = 360) -> str:
    """Pre-digest a `role=='tool'` entry so huge blobs never overflow the summarizer."""
    payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
    tool_name = str(payload.get("tool_name") or "tool")
    entry_id = str(entry.get("entry_id") or "")
    raw = str(entry.get("content") or "")
    parts: list[str] = [f"工具 {tool_name}"]
    if entry_id:
        parts[0] += f"({entry_id})"

    parsed: Any = None
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        if parsed.get("sql_id"):
            parts.append(f"sql_id={parsed['sql_id']}")
        if parsed.get("result_name"):
            parts.append(f"结果={parsed['result_name']}")
        if parsed.get("incident_id"):
            parts.append(f"警情={parsed['incident_id']}")
        if parsed.get("record_count") is not None:
            parts.append(f"记录数={parsed['record_count']}")
        if parsed.get("call_count") is not None:
            parts.append(f"来电数={parsed['call_count']}")
        if parsed.get("has_on_site_feedback") is not None:
            parts.append(f"有到场反馈={parsed['has_on_site_feedback']}")
        if parsed.get("source_counts"):
            parts.append(f"信源计数={json.dumps(parsed['source_counts'], ensure_ascii=False)}")
        if parsed.get("review_checks"):
            checks = [str(c) for c in (parsed.get("review_checks") or [])[:2]]
            parts.append("待核=" + "；".join(checks))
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
    idx = 0
    total = len(entries)
    while idx < total:
        cur = entries[idx]
        payload = cur.get("payload") if isinstance(cur.get("payload"), dict) else {}
        tool_calls = payload.get("tool_calls") if cur.get("role") == "assistant" else None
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
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        role = msg.get("role")
        if role == "tool":
            # Orphan tool message without preceding matching assistant(tool_calls)
            idx += 1
            continue

        if role == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            expected_ids = [
                str(tc.get("id"))
                for tc in msg["tool_calls"]
                if isinstance(tc, dict) and tc.get("id")
            ]
            expected_set = set(expected_ids)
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
                # Incomplete tool group: drop dangling tool_calls, preserve assistant text
                stripped = deepcopy(msg)
                stripped.pop("tool_calls", None)
                cleaned.append(stripped)
            idx = j
            continue

        cleaned.append(deepcopy(msg))
        idx += 1

    return cleaned


def coalesce_consecutive_user_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge adjacent `role == 'user'` messages so strict chat-template providers never 400.

    Preserves entry-level projection in `build_session_context()` while ensuring the final
    request payload sent to live OpenAI-compatible APIs alternates cleanly without back-to-back
    user turns (e.g. `[compaction_summary(user), kept_turn(user)]`).
    """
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
            prev_text = merged[-1]["content"].strip()
            curr_text = copied["content"].strip()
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
    payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}

    if role == "tool":
        pruned_content, _ = compact_tool_output(
            content,
            max_chars=historical_tool_output_max_chars,
            tool_name=payload.get("tool_name"),
            entry_id=entry.get("entry_id"),
        )
        msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": str(payload.get("tool_call_id") or ""),
            "content": pruned_content,
        }
        return msg

    msg = {"role": role, "content": content}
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
    payload = (
        compaction_entry.get("payload") if isinstance(compaction_entry.get("payload"), dict) else {}
    )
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
    body = str(compaction_entry.get("content") or "").strip()
    return {
        "role": "user",
        "content": f"{header}\n{body}\n{footer}",
    }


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
    last_cmp_idx: int | None = None
    for idx, entry in enumerate(entries_on_branch):
        if entry.get("entry_type") == "compaction":
            last_cmp_idx = idx

    if last_cmp_idx is None:
        msg_entries = [e for e in entries_on_branch if e.get("entry_type") == "message"]
        raw_msgs = [
            _entry_to_llm_message(
                e,
                historical_tool_output_max_chars=historical_tool_output_max_chars,
                tool_args_max_chars=tool_args_max_chars,
            )
            for e in msg_entries
        ]
        safe_msgs = sanitize_message_sequence(raw_msgs)
        included_ids = [str(e["entry_id"]) for e in msg_entries]
        return ProjectedContext(
            messages=safe_msgs,
            included_entry_ids=included_ids,
            omitted_entry_ids=[],
            tail_entry_ids=included_ids,
            latest_compaction_id=None,
            leaf_entry_id=leaf_entry_id,
            estimated_tokens=sum(estimate_message_tokens(m) for m in safe_msgs),
        )

    cmp_entry = entries_on_branch[last_cmp_idx]
    cmp_payload = cmp_entry.get("payload") if isinstance(cmp_entry.get("payload"), dict) else {}
    first_kept_id = cmp_payload.get("first_kept_entry_id")

    pre_cmp = entries_on_branch[:last_cmp_idx]
    post_cmp = entries_on_branch[last_cmp_idx + 1 :]

    # Locate first_kept_entry_id in pre_cmp
    first_kept_idx: int | None = None
    if first_kept_id:
        for idx, entry in enumerate(pre_cmp):
            if entry.get("entry_id") == first_kept_id:
                first_kept_idx = idx
                break

    tail_pre_entries: list[dict[str, Any]] = []
    if first_kept_idx is not None:
        for entry in pre_cmp[first_kept_idx:]:
            if entry.get("entry_type") == "message":
                tail_pre_entries.append(entry)

    tail_post_entries = [e for e in post_cmp if e.get("entry_type") == "message"]
    tail_entries = [*tail_pre_entries, *tail_post_entries]

    summary_msg = format_compaction_summary_message(cmp_entry)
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

    projected_msgs = [summary_msg, *tail_msgs]
    tail_ids = [str(e["entry_id"]) for e in tail_entries]
    included_set = set(tail_ids) | {str(cmp_entry["entry_id"])}
    omitted_ids = [
        str(e["entry_id"])
        for e in entries_on_branch
        if e.get("entry_type") == "message" and str(e["entry_id"]) not in included_set
    ]
    return ProjectedContext(
        messages=projected_msgs,
        included_entry_ids=[str(cmp_entry["entry_id"]), *tail_ids],
        omitted_entry_ids=omitted_ids,
        tail_entry_ids=tail_ids,
        latest_compaction_id=str(cmp_entry["entry_id"]),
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
) -> CompactionPlan | None:
    """Compute a Pi-style tail-only cut: fold everything before `first_kept_entry_id`."""
    if not entries_on_branch:
        return None

    parent_leaf_id = str(entries_on_branch[-1]["entry_id"])
    current_projection = build_session_context(
        entries_on_branch,
        historical_tool_output_max_chars=historical_tool_output_max_chars,
        tool_args_max_chars=tool_args_max_chars,
    )

    last_cmp_idx: int | None = None
    for idx, entry in enumerate(entries_on_branch):
        if entry.get("entry_type") == "compaction":
            last_cmp_idx = idx

    previous_compaction_id: str | None = None
    previous_summary: str | None = None
    candidate_entries: list[dict[str, Any]] = []

    if last_cmp_idx is not None:
        last_cmp = entries_on_branch[last_cmp_idx]
        payload = last_cmp.get("payload") if isinstance(last_cmp.get("payload"), dict) else {}
        previous_compaction_id = str(last_cmp["entry_id"])
        previous_summary = str(last_cmp.get("content") or "")
        prior_first_kept = payload.get("first_kept_entry_id")

        pre_cmp = entries_on_branch[:last_cmp_idx]
        post_cmp = entries_on_branch[last_cmp_idx + 1 :]
        prior_tail: list[dict[str, Any]] = []
        if prior_first_kept:
            found = False
            for e in pre_cmp:
                if e.get("entry_id") == prior_first_kept:
                    found = True
                if found and e.get("entry_type") == "message":
                    prior_tail.append(e)
        post_msgs = [e for e in post_cmp if e.get("entry_type") == "message"]
        candidate_entries = [*prior_tail, *post_msgs]
    else:
        candidate_entries = [e for e in entries_on_branch if e.get("entry_type") == "message"]

    if not candidate_entries:
        return None

    cand_turns = _group_turns(candidate_entries)

    # Case 1: Multiple candidate turns -> keep recent tail turns, fold all earlier turns
    if len(cand_turns) >= 2:
        effective_keep_turns = max(1, min(keep_recent_turns, len(cand_turns) - 1))
        tail_turns: list[list[dict[str, Any]]] = []
        tail_tokens = 0
        for turn in reversed(cand_turns[1:]):
            turn_tokens = sum(
                estimate_message_tokens(
                    _entry_to_llm_message(
                        e,
                        historical_tool_output_max_chars=historical_tool_output_max_chars,
                        tool_args_max_chars=tool_args_max_chars,
                    )
                )
                for e in turn
            )
            if not tail_turns:
                tail_turns.append(turn)
                tail_tokens += turn_tokens
            elif len(tail_turns) < effective_keep_turns and (
                tail_tokens + turn_tokens <= keep_recent_tokens
            ):
                tail_turns.append(turn)
                tail_tokens += turn_tokens
            else:
                break

        tail_turns.reverse()
        tail_count = len(tail_turns)
        older_turns = cand_turns[: len(cand_turns) - tail_count]
        compacted_entries = [e for turn in older_turns for e in turn]
        tail_entries = [e for turn in tail_turns for e in turn]
        if not compacted_entries:
            return None
        return CompactionPlan(
            parent_leaf_id=parent_leaf_id,
            compacted_entries=compacted_entries,
            tail_entries=tail_entries,
            first_kept_entry_id=str(tail_entries[0]["entry_id"]) if tail_entries else None,
            previous_compaction_id=previous_compaction_id,
            previous_summary=previous_summary,
            is_split_turn=False,
            tokens_before=current_projection.estimated_tokens,
        )

    # Case 2: Single giant turn (heavy multi-step ReAct loop) -> Pi-style split-turn cut
    only_turn = cand_turns[0]
    atomic_steps = _group_atomic_steps(only_turn)
    if len(atomic_steps) < 3 and not (force and len(atomic_steps) >= 2):
        return None

    tail_steps: list[list[dict[str, Any]]] = []
    tail_tokens = 0
    for step_group in reversed(atomic_steps[1:]):
        step_tokens = sum(
            estimate_message_tokens(
                _entry_to_llm_message(
                    e,
                    historical_tool_output_max_chars=historical_tool_output_max_chars,
                    tool_args_max_chars=tool_args_max_chars,
                )
            )
            for e in step_group
        )
        if not tail_steps or tail_tokens + step_tokens <= keep_recent_tokens:
            tail_steps.append(step_group)
            tail_tokens += step_tokens
        else:
            break
    tail_steps.reverse()
    prefix_steps = atomic_steps[: len(atomic_steps) - len(tail_steps)]
    compacted_entries = [e for grp in prefix_steps for e in grp]
    tail_entries = [e for grp in tail_steps for e in grp]
    if not compacted_entries:
        return None

    return CompactionPlan(
        parent_leaf_id=parent_leaf_id,
        compacted_entries=compacted_entries,
        tail_entries=tail_entries,
        first_kept_entry_id=str(tail_entries[0]["entry_id"]) if tail_entries else None,
        previous_compaction_id=previous_compaction_id,
        previous_summary=previous_summary,
        is_split_turn=True,
        tokens_before=current_projection.estimated_tokens,
    )


# ----------------------------------------------------------------------
# Deterministic Anti-Hallucination Summarizer & LLM Compactor
# ----------------------------------------------------------------------


def _build_compaction_transcript(plan: CompactionPlan, *, max_chars: int = 12000) -> str:
    """Render middle entries into a bounded transcript for LLM/offline compaction."""
    lines: list[str] = []
    if plan.previous_summary:
        lines.append("【上一次历史摘要】")
        lines.append(_head_tail_text(plan.previous_summary, 3000))
        lines.append("")

    lines.append("【本次待压缩的中间对话与工具记录】")
    for entry in plan.compacted_entries:
        eid = str(entry.get("entry_id") or "")
        role = str(entry.get("role") or "unknown")
        inc = entry.get("incident_id")
        inc_tag = f" incident={inc}" if inc else ""
        if role == "tool":
            digest = summarize_tool_entry_for_compactor(entry)
            lines.append(f"[{eid}|tool{inc_tag}] {digest}")
        elif role == "assistant":
            payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
            tcs = payload.get("tool_calls") or []
            if tcs:
                tc_names = ", ".join(
                    str((tc.get("function") or {}).get("name") or "tool")
                    for tc in tcs
                    if isinstance(tc, dict)
                )
                body = _head_tail_text(str(entry.get("content") or "").strip(), 160)
                suffix = f" 说明：{body}" if body else ""
                lines.append(f"[{eid}|assistant_tool_call{inc_tag}] 调用工具: {tc_names}{suffix}")
            else:
                body = _head_tail_text(str(entry.get("content") or "").strip(), 360)
                lines.append(f"[{eid}|assistant{inc_tag}] {body}")
        else:
            body = _head_tail_text(str(entry.get("content") or "").strip(), 260)
            lines.append(f"[{eid}|{role}{inc_tag}] {body}")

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

    def _add_unique(target: list[str], item: str, limit: int = 12) -> None:
        clean = item.strip()
        if clean and clean not in target and len(target) < limit:
            target.append(clean)

    for entry in plan.compacted_entries:
        inc = entry.get("incident_id")
        if isinstance(inc, str) and inc.strip():
            _add_unique(incident_ids, inc.strip(), limit=8)
        content = str(entry.get("content") or "").strip()
        for found_inc in _INCIDENT_ID_RE.findall(content):
            _add_unique(incident_ids, found_inc, limit=8)

        role = str(entry.get("role") or "")
        eid = str(entry.get("entry_id") or "")
        if role == "user":
            _add_unique(user_points, f"[{eid}] {_head_tail_text(content, 120)}", limit=8)
        elif role == "assistant":
            payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
            if not payload.get("tool_calls") and content:
                _add_unique(assistant_points, f"[{eid}] {_head_tail_text(content, 180)}", limit=8)
                if any(kw in content for kw in ("待核", "未核实", "暂无消防员到场", "争议")):
                    _add_unique(pending_notes, f"[{eid}] {_head_tail_text(content, 140)}", limit=6)
        elif role == "tool":
            digest = summarize_tool_entry_for_compactor(entry, max_chars=220)
            _add_unique(tool_digests, digest, limit=8)
            if "待核=" in digest:
                _add_unique(pending_notes, digest, limit=6)

    sections: list[str] = []
    if plan.previous_summary:
        prev_excerpt = _head_tail_text(plan.previous_summary.strip(), 700)
        sections.append(f"### 承接前序历史摘要（{plan.previous_compaction_id}）\n{prev_excerpt}")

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

    summary_text = "\n\n".join(sections)
    details = {
        "mode": "deterministic",
        "incident_ids": incident_ids,
        "compacted_count": len(plan.compacted_entries),
        "tool_call_digest_count": len(tool_digests),
        "is_split_turn": plan.is_split_turn,
    }
    return summary_text, details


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
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
    ) -> ProjectedContext:
        """Project active branch (`leaf_id` or `active_leaf_id`) to LLM messages via entry IDs."""
        branch = self.repo.get_session_branch(conversation_id, leaf_id=leaf_id)
        return build_session_context(
            branch,
            historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
            tool_args_max_chars=self.settings.tool_args_max_chars,
        )

    def should_compact(
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
        extra_tokens: int = 0,
    ) -> bool:
        """Return True when active branch estimated tokens exceed compaction trigger threshold."""
        if not self.settings.context_compaction_enabled:
            return False
        proj = self.build_context(conversation_id, leaf_id=leaf_id)
        return (proj.estimated_tokens + max(0, extra_tokens)) >= (
            self.settings.context_compact_trigger_tokens
        )

    def _build_llm_compaction_messages(
        self,
        plan: CompactionPlan,
        *,
        custom_instructions: str | None = None,
    ) -> list[dict[str, Any]]:
        transcript = _build_compaction_transcript(plan)
        user_prompt = transcript
        if custom_instructions and custom_instructions.strip():
            user_prompt += f"\n\n【本次压缩额外关注要求】\n{custom_instructions.strip()}"
        return [
            {"role": "system", "content": _COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def _summarize_sync(
        self,
        plan: CompactionPlan,
        *,
        custom_instructions: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        det_summary, det_details = build_deterministic_compaction_summary(
            plan, custom_instructions=custom_instructions
        )
        if self.settings.is_offline or self.llm_client is None:
            return det_summary, det_details

        complete_fn = getattr(self.llm_client, "complete", None)
        if not callable(complete_fn):
            return det_summary, det_details
        try:
            resp = complete_fn(
                self._build_llm_compaction_messages(plan, custom_instructions=custom_instructions),
                stage="context_compaction",
                max_tokens=min(1200, self.settings.llm_max_tokens),
                metadata={
                    "compacted_count": len(plan.compacted_entries),
                    "previous_compaction_id": plan.previous_compaction_id,
                },
            )
            llm_text = str(getattr(resp, "content", "") or "").strip()
            if llm_text:
                return llm_text, {**det_details, "mode": "llm"}
        except Exception as exc:
            det_details["llm_fallback_error"] = f"{type(exc).__name__}: {exc}"
        return det_summary, det_details

    async def _summarize_async(
        self,
        plan: CompactionPlan,
        *,
        custom_instructions: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        det_summary, det_details = build_deterministic_compaction_summary(
            plan, custom_instructions=custom_instructions
        )
        if self.settings.is_offline or self.llm_client is None:
            return det_summary, det_details

        acomplete_fn = getattr(self.llm_client, "acomplete", None)
        complete_fn = getattr(self.llm_client, "complete", None)
        msgs = self._build_llm_compaction_messages(plan, custom_instructions=custom_instructions)
        meta = {
            "compacted_count": len(plan.compacted_entries),
            "previous_compaction_id": plan.previous_compaction_id,
        }
        try:
            if callable(acomplete_fn):
                resp = await acomplete_fn(
                    msgs,
                    stage="context_compaction",
                    max_tokens=min(1200, self.settings.llm_max_tokens),
                    metadata=meta,
                )
            elif callable(complete_fn):
                resp = await asyncio.to_thread(
                    complete_fn,
                    msgs,
                    stage="context_compaction",
                    max_tokens=min(1200, self.settings.llm_max_tokens),
                    metadata=meta,
                )
            else:
                return det_summary, det_details

            llm_text = str(getattr(resp, "content", "") or "").strip()
            if llm_text:
                return llm_text, {**det_details, "mode": "llm"}
        except Exception as exc:
            det_details["llm_fallback_error"] = f"{type(exc).__name__}: {exc}"
        return det_summary, det_details

    def _persist_compaction(
        self,
        *,
        conversation_id: str,
        plan: CompactionPlan,
        summary_text: str,
        details: dict[str, Any],
        trigger: str,
        advance_leaf: bool = True,
    ) -> dict[str, Any]:
        compacted_ids = [str(e["entry_id"]) for e in plan.compacted_entries]
        summary_tokens = estimate_tokens(summary_text)
        cmp_entry_id = f"CMP_{uuid.uuid4().hex[:12]}"

        # Compute exact post-compaction projected token count (matching build_session_context)
        # before persistence so SQLite `payload.tokens_after` equals returned `tokens_after`.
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

        payload = {
            "first_kept_entry_id": plan.first_kept_entry_id,
            "compacted_entry_ids": compacted_ids,
            "previous_compaction_id": plan.previous_compaction_id,
            "is_split_turn": plan.is_split_turn,
            "tokens_before": plan.tokens_before,
            "tokens_after": exact_tokens_after,
            "trigger": trigger,
            "details": details,
        }
        conv = self.repo.get_conversation(conversation_id)
        entry = self.repo.append_session_entry(
            conversation_id=conversation_id,
            entry_type="compaction",
            role=None,
            parent_id=plan.parent_leaf_id,
            incident_id=conv.get("incident_id") if conv else None,
            content=summary_text,
            payload=payload,
            token_estimate=summary_tokens,
            entry_id=cmp_entry_id,
            advance_leaf=advance_leaf,
        )
        new_proj = self.build_context(conversation_id, leaf_id=entry["entry_id"])
        updated_conv = self.repo.get_conversation(conversation_id)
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
            "tokens_after": new_proj.estimated_tokens,
            "trigger": trigger,
            "mode": details.get("mode", "deterministic"),
            "summary": summary_text,
            "active_leaf_id": (
                updated_conv.get("active_leaf_id") if updated_conv else entry["entry_id"]
            ),
        }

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
        tracer = get_tracer()
        with tracer.start_span(
            "command.context_compact",
            kind="internal",
            attributes={"conversation_id": conversation_id, "trigger": trigger, "force": force},
        ) as span:
            conv = self.repo.get_conversation(conversation_id)
            branch = self.repo.get_session_branch(conversation_id, leaf_id=leaf_id)
            proj = build_session_context(
                branch,
                historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
                tool_args_max_chars=self.settings.tool_args_max_chars,
            )
            if (
                not force
                and trigger == "manual"
                and proj.estimated_tokens < self.settings.context_compact_trigger_tokens
            ):
                span.set_attribute("compact.skipped", True)
                return {
                    "compacted": False,
                    "reason": (
                        "当前上下文估算 token 低于自动压缩阈值；"
                        "如需强制压缩请设置 force=true。"
                    ),
                    "conversation_id": conversation_id,
                    "tokens_before": proj.estimated_tokens,
                    "tokens_after": proj.estimated_tokens,
                    "active_leaf_id": conv.get("active_leaf_id") if conv else proj.leaf_entry_id,
                }

            plan = plan_compaction(
                branch,
                keep_recent_turns=self.settings.context_keep_recent_turns,
                keep_recent_tokens=self.settings.context_keep_recent_tokens,
                historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
                tool_args_max_chars=self.settings.tool_args_max_chars,
                force=force,
            )
            if plan is None:
                span.set_attribute("compact.skipped", True)
                return {
                    "compacted": False,
                    "reason": "会话轮次或可压缩历史内容不足，暂无需压缩。",
                    "conversation_id": conversation_id,
                    "tokens_before": proj.estimated_tokens,
                    "tokens_after": proj.estimated_tokens,
                    "active_leaf_id": conv.get("active_leaf_id") if conv else proj.leaf_entry_id,
                }

            # Only advance active_leaf_id when compacting the active branch; never hijack
            # active_leaf_id when compacting an older/sibling branch via explicit `leaf_id`.
            should_advance_leaf = (
                leaf_id is None
                or conv is None
                or conv.get("active_leaf_id") == plan.parent_leaf_id
            )
            summary_text, details = self._summarize_sync(
                plan, custom_instructions=custom_instructions
            )
            result = self._persist_compaction(
                conversation_id=conversation_id,
                plan=plan,
                summary_text=summary_text,
                details=details,
                trigger=trigger,
                advance_leaf=should_advance_leaf,
            )
            span.set_attributes(
                {
                    "compact.skipped": False,
                    "compact.compacted_count": result["compacted_count"],
                    "compact.tokens_before": result["tokens_before"],
                    "compact.tokens_after": result["tokens_after"],
                    "compact.entry_id": result["compaction_entry_id"],
                }
            )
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
        tracer = get_tracer()
        async with tracer.astart_span(
            "command.context_compact",
            kind="internal",
            attributes={"conversation_id": conversation_id, "trigger": trigger, "force": force},
        ) as span:
            conv = await asyncio.to_thread(self.repo.get_conversation, conversation_id)
            branch = await asyncio.to_thread(
                self.repo.get_session_branch, conversation_id, leaf_id=leaf_id
            )
            proj = build_session_context(
                branch,
                historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
                tool_args_max_chars=self.settings.tool_args_max_chars,
            )
            if (
                not force
                and trigger == "manual"
                and proj.estimated_tokens < self.settings.context_compact_trigger_tokens
            ):
                span.set_attribute("compact.skipped", True)
                return {
                    "compacted": False,
                    "reason": (
                        "当前上下文估算 token 低于自动压缩阈值；"
                        "如需强制压缩请设置 force=true。"
                    ),
                    "conversation_id": conversation_id,
                    "tokens_before": proj.estimated_tokens,
                    "tokens_after": proj.estimated_tokens,
                    "active_leaf_id": conv.get("active_leaf_id") if conv else proj.leaf_entry_id,
                }

            plan = plan_compaction(
                branch,
                keep_recent_turns=self.settings.context_keep_recent_turns,
                keep_recent_tokens=self.settings.context_keep_recent_tokens,
                historical_tool_output_max_chars=self.settings.historical_tool_output_max_chars,
                tool_args_max_chars=self.settings.tool_args_max_chars,
                force=force,
            )
            if plan is None:
                span.set_attribute("compact.skipped", True)
                return {
                    "compacted": False,
                    "reason": "会话轮次或可压缩历史内容不足，暂无需压缩。",
                    "conversation_id": conversation_id,
                    "tokens_before": proj.estimated_tokens,
                    "tokens_after": proj.estimated_tokens,
                    "active_leaf_id": conv.get("active_leaf_id") if conv else proj.leaf_entry_id,
                }

            should_advance_leaf = (
                leaf_id is None
                or conv is None
                or conv.get("active_leaf_id") == plan.parent_leaf_id
            )
            summary_text, details = await self._summarize_async(
                plan, custom_instructions=custom_instructions
            )
            result = await asyncio.to_thread(
                self._persist_compaction,
                conversation_id=conversation_id,
                plan=plan,
                summary_text=summary_text,
                details=details,
                trigger=trigger,
                advance_leaf=should_advance_leaf,
            )
            span.set_attributes(
                {
                    "compact.skipped": False,
                    "compact.compacted_count": result["compacted_count"],
                    "compact.tokens_before": result["tokens_before"],
                    "compact.tokens_after": result["tokens_after"],
                    "compact.entry_id": result["compaction_entry_id"],
                }
            )
            return result

    def compact_in_turn_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Guard a live multi-step ReAct loop against mid-turn overflow without breaking tools.

        Preserves leading `system` instruction and most recent tool steps; progressively tightens
        older tool outputs, coalesces consecutive user messages, and folds earlier messages into
        a cumulative summary when over budget.
        """
        budget = max_tokens or self.settings.context_compact_trigger_tokens
        current = coalesce_consecutive_user_messages(sanitize_message_sequence(deepcopy(messages)))
        if sum(estimate_message_tokens(m) for m in current) <= budget:
            return current

        # Separate leading system instruction
        system_msgs: list[dict[str, Any]] = []
        body: list[dict[str, Any]] = []
        for msg in current:
            if msg.get("role") == "system":
                system_msgs = [msg]
            else:
                body.append(msg)

        # Pass 1: Tighten older tool outputs & args (keep the very latest tool group fuller)
        last_tool_idx = -1
        for idx in range(len(body) - 1, -1, -1):
            if body[idx].get("role") == "tool":
                last_tool_idx = idx
                break
        # Find start of the latest assistant(tool_calls)+tool group
        latest_group_start = len(body)
        if last_tool_idx >= 0:
            j = last_tool_idx
            while j >= 0 and body[j].get("role") == "tool":
                j -= 1
            if j >= 0 and body[j].get("role") == "assistant" and body[j].get("tool_calls"):
                latest_group_start = j

        for idx, msg in enumerate(body):
            if idx < latest_group_start:
                if msg.get("role") == "tool":
                    pruned, _ = compact_tool_output(
                        str(msg.get("content") or ""),
                        max_chars=min(600, self.settings.historical_tool_output_max_chars),
                    )
                    msg["content"] = pruned
                elif msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                            fn["arguments"] = compact_tool_call_arguments(
                                fn["arguments"],
                                max_chars=min(600, self.settings.tool_args_max_chars),
                            )

        combined = coalesce_consecutive_user_messages(
            [*system_msgs, *sanitize_message_sequence(body)]
        )
        if sum(estimate_message_tokens(m) for m in combined) <= budget:
            return combined

        # Pass 2: Fold all earlier atomic units into a summary, keeping recent tail units verbatim
        pseudo_entries = [
            {
                "entry_id": f"TMP_{idx}",
                "entry_type": "message",
                "role": m.get("role"),
                "content": str(m.get("content") or ""),
                "payload": {k: m[k] for k in ("tool_calls", "tool_call_id") if k in m},
            }
            for idx, m in enumerate(body)
        ]
        units = _group_atomic_steps(pseudo_entries)
        if len(units) <= 2:
            # Single-step overflow (e.g. one huge latest tool output): tighten latest tool group too
            tight_limit = max(300, min(1200, budget))
            for msg in body[latest_group_start:]:
                if msg.get("role") == "tool":
                    pruned, _ = compact_tool_output(
                        str(msg.get("content") or ""),
                        max_chars=tight_limit,
                    )
                    msg["content"] = pruned
                elif msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                            fn["arguments"] = compact_tool_call_arguments(
                                fn["arguments"],
                                max_chars=tight_limit,
                            )
            return coalesce_consecutive_user_messages(
                [*system_msgs, *sanitize_message_sequence(body)]
            )

        tail_start = max(1, len(units) - 2)
        older_entries = [e for u in units[:tail_start] for e in u]
        if not older_entries:
            return combined

        temp_plan = CompactionPlan(
            parent_leaf_id="TMP",
            compacted_entries=older_entries,
            tail_entries=[e for u in units[tail_start:] for e in u],
            first_kept_entry_id=units[tail_start][0]["entry_id"],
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
        tail_indices = {int(e["entry_id"].split("_")[1]) for e in temp_plan.tail_entries}
        rebuilt = [
            *system_msgs,
            summary_msg,
            *[body[i] for i in sorted(tail_indices)],
        ]
        return coalesce_consecutive_user_messages(sanitize_message_sequence(rebuilt))


# ----------------------------------------------------------------------
# Legacy Deterministic Trimmer (Retained for Backward Compatibility)
# ----------------------------------------------------------------------


class MessageTrimHook:
    """Deterministic pre-model message history trimmer (kept as fallback / compatibility API)."""

    def __init__(self, *, max_turns: int = 5, enabled: bool = True) -> None:
        self.max_turns = max_turns
        self.enabled = enabled

    def trim(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.enabled or not messages:
            return deepcopy(messages)

        user_indices = [idx for idx, msg in enumerate(messages) if msg.get("role") == "user"]

        latest_system_idx: int | None = None
        for idx, msg in enumerate(messages):
            if msg.get("role") == "system":
                latest_system_idx = idx

        keep_from = 0
        if self.max_turns > 0 and len(user_indices) > self.max_turns:
            keep_from = user_indices[-self.max_turns]

        kept: list[dict[str, Any]] = []
        if latest_system_idx is not None and latest_system_idx < keep_from:
            kept.append(deepcopy(messages[latest_system_idx]))

        for idx in range(keep_from, len(messages)):
            msg = messages[idx]
            if msg.get("role") == "system" and idx != latest_system_idx:
                continue
            kept.append(deepcopy(msg))

        start_after_sys = 1 if (kept and kept[0].get("role") == "system") else 0
        while len(kept) > start_after_sys and kept[start_after_sys].get("role") == "tool":
            kept.pop(start_after_sys)

        return coalesce_consecutive_user_messages(sanitize_message_sequence(kept))
