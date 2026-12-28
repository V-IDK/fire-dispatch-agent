"""Downstream command toolset bridging upstream incident state, guarded SQL, group chat & charts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fire_dispatch_agent.command.router import ScenarioRegistry
from fire_dispatch_agent.command.sql_catalog import bind_incident_parameters
from fire_dispatch_agent.command.sql_guard import (
    UnsafeSQLError,
    execute_readonly_sql,
    inspect_readonly_schema,
)
from fire_dispatch_agent.knowledge.retriever import LocalHybridRetriever
from fire_dispatch_agent.observability import get_tracer
from fire_dispatch_agent.storage.repository import StorageRepository

FIELD_SITUATION_TABLES = frozenset(
    {"field_updates", "incidents", "incident_views", "incident_reports"}
)
VALID_CHART_TYPES = frozenset({"bar", "line", "pie"})


@dataclass
class CommandSessionState:
    """Mutable per-turn state shared across tool calls and emitted in final SSE `complete`."""

    session_id: str
    incident_id: str | None = None
    scenario_id: str | None = None
    guide_sqls: dict[str, str] = field(default_factory=dict)
    result_sets: list[dict[str, Any]] = field(default_factory=list)
    charts: list[dict[str, Any]] = field(default_factory=list)
    group_messages_result: dict[str, Any] | None = None
    upstream_context: dict[str, Any] | None = None
    situation_timeline: dict[str, Any] | None = None
    kb_result: dict[str, Any] | None = None
    kb_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    thinking_logs: list[str] = field(default_factory=list)
    active_leaf_id: str | None = None
    compaction_result: dict[str, Any] | None = None

    def add_thinking(self, message: str) -> None:
        if message:
            self.thinking_logs.append(message)


def _as_clean_str(val: Any) -> str:
    return "" if (val is None or isinstance(val, (bool, dict, list))) else str(val).strip()


def _parse_num(val: Any) -> float | None:
    if type(val) is bool:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str) and (s := val.strip().replace(",", "").replace("%", "")):
        try:
            return float(s)
        except ValueError:
            return None
    return None


def validate_charts_payload(charts: Any) -> list[dict[str, Any]]:
    """Validate 1~3 LLM-emitted structured chart definitions (`bar` / `line` / `pie`)."""
    if isinstance(charts, str) and charts.strip():
        try:
            charts = json.loads(charts)
        except ValueError as exc:
            raise ValueError("charts JSON string could not be parsed") from exc
    if not isinstance(charts, list) or not charts:
        raise ValueError("charts must be a non-empty list")

    valid: list[dict[str, Any]] = []
    for raw in charts[:3]:
        if not isinstance(raw, dict):
            continue
        ctype, title = (
            str(raw.get("type") or "").strip().lower(),
            str(raw.get("title") or "").strip(),
        )
        cats, series = raw.get("categories"), raw.get("series")
        if (
            ctype not in VALID_CHART_TYPES
            or not title
            or not isinstance(cats, list)
            or not cats
            or not isinstance(series, list)
            or not series
            or (ctype == "pie" and len(cats) > 8)
        ):
            continue
        clean_series = []
        ok = True
        for s in series:
            if (
                not isinstance(s, dict)
                or not isinstance(data := s.get("data"), list)
                or len(data) != len(cats)
            ):
                ok = False
                break
            nums = [_parse_num(x) for x in data]
            if any(v is None for v in nums):
                ok = False
                break
            clean_series.append(
                {"name": str(s.get("name") or "数值"), "data": [v for v in nums if v is not None]}
            )
        if ok:
            valid.append(
                {
                    "type": ctype,
                    "title": title,
                    "categories": [str(c) for c in cats],
                    "series": clean_series,
                }
            )
    if not valid:
        raise ValueError(
            "No valid charts supplied (need type in bar|line|pie and matching series lengths)"
        )
    return valid


def _tool_spec(
    name: str, desc: str, props: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required or []},
        },
    }


class CommandToolset:
    """Unified tool registry for the downstream Command Q&A ReAct agent."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        scenario_registry: ScenarioRegistry,
        retriever: LocalHybridRetriever,
        session: CommandSessionState,
        repo: StorageRepository | None = None,
        max_sql_rows: int = 500,
        group_max_messages: int = 200,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.repo = repo or StorageRepository(self.db_path)
        self.scenario_registry = scenario_registry
        self.retriever = retriever
        self.session = session
        self.max_sql_rows = max_sql_rows
        self.group_max_messages = group_max_messages

    def _resolve_inc(self, incident_id: str | None) -> str:
        return _as_clean_str(incident_id) or _as_clean_str(self.session.incident_id)

    def get_upstream_incident_context(self, incident_id: str | None = None) -> dict[str, Any]:
        target = self._resolve_inc(incident_id)
        with get_tracer().start_span(
            "tool.get_upstream_incident_context",
            kind="tool",
            attributes={"incident_id": target or None},
        ) as span:
            if not target:
                span.set_status("error", "incident_id 不能为空")
                return {"success": False, "error": "incident_id 不能为空"}
            if (
                self.session.upstream_context
                and self.session.upstream_context.get("incident_id") == target
            ):
                span.set_attribute("upstream.cache_hit", True)
                return self.session.upstream_context
            self.session.add_thinking(
                f"正在读取警情 {target} 的全部上游接警准入视图、原话证据与初报底稿..."
            )
            res = self.repo.get_upstream_context(target)
            self.session.upstream_context = res
            span.set_attributes(
                {
                    "upstream.has_view": res["has_upstream_view"],
                    "upstream.call_count": res["call_count"],
                    "upstream.quote_count": len(res["verbatim_quotes"]),
                }
            )
            return res

    def get_incident_situation_timeline(self, incident_id: str | None = None) -> dict[str, Any]:
        target = self._resolve_inc(incident_id)
        with get_tracer().start_span(
            "tool.get_incident_situation_timeline",
            kind="tool",
            attributes={"incident_id": target or None},
        ) as span:
            if not target:
                span.set_status("error", "incident_id 不能为空")
                return {"success": False, "error": "incident_id 不能为空"}
            if (
                self.session.situation_timeline
                and self.session.situation_timeline.get("incident_id") == target
            ):
                span.set_attribute("timeline.cache_hit", True)
                return self.session.situation_timeline
            self.session.add_thinking(
                f"正在融合警情 {target} 全源现场态势时间线"
                "（来电通话 + 现场正式反馈 + 未撤回群消息）..."
            )
            res = self.repo.build_incident_timeline(
                target, max_group_messages=self.group_max_messages
            )
            self.session.situation_timeline = res
            if self.session.group_messages_result is None and res.get("group_messages"):
                self.session.group_messages_result = res["group_messages"]
            c = res["source_counts"]
            self.session.add_thinking(
                f"全源态势融合完成：来电 {c['caller_intake']} 通、"
                f"现场反馈 {c['field_update']} 条、群消息 {c['group_message']} 条。"
            )
            span.set_attributes(
                {
                    "timeline.caller_count": c["caller_intake"],
                    "timeline.field_update_count": c["field_update"],
                    "timeline.group_message_count": c["group_message"],
                    "timeline.total_events": len(res["timeline"]),
                }
            )
            return res

    def execute_sql(
        self,
        *,
        sql_id: str | None = None,
        sql: str | None = None,
        incident_id: str | None = None,
        result_name: str | None = None,
    ) -> dict[str, Any]:
        eff_inc = self._resolve_inc(incident_id) or None
        raw_sql, clean_id, source = _as_clean_str(sql), _as_clean_str(sql_id), "dynamic_sql"

        with get_tracer().start_span(
            "tool.execute_sql",
            kind="tool",
            attributes={"incident_id": eff_inc, "sql.sql_id": clean_id or None},
        ) as span:
            if clean_id:
                if (g_sql := self.session.guide_sqls.get(clean_id)) is not None:
                    raw_sql, source = g_sql, f"guide:{clean_id}"
                elif (
                    s_sql := self.scenario_registry.find_scenario_sql(
                        self.session.scenario_id, clean_id
                    )
                ) is not None:
                    raw_sql, source = s_sql, f"scenario:{self.session.scenario_id}/{clean_id}"
                elif not raw_sql:
                    avail = list(self.session.guide_sqls)
                    if self.session.scenario_id and (
                        sc := self.scenario_registry.find_by_id(self.session.scenario_id)
                    ):
                        avail.extend(e.id for e in sc.sqls if e.id not in avail)
                    err = f"未找到 sqlId={clean_id}（当前可用: {avail}）"
                    span.set_status("error", err)
                    return {"success": False, "error": err}

            span.set_attribute("sql.source", source)
            if not raw_sql:
                span.set_status("error", "sql_id 与 sql 至少提供一个")
                return {"success": False, "error": "sql_id 与 sql 至少提供一个"}
            try:
                bound_sql, params = bind_incident_parameters(raw_sql, eff_inc)
            except ValueError as exc:
                span.set_status("error", str(exc))
                return {"success": False, "error": str(exc)}

            name = _as_clean_str(result_name) or clean_id or "查询结果"
            self.session.add_thinking(f"正在执行只读查询「{name}」（来源：{source}）...")
            try:
                qr = execute_readonly_sql(
                    self.db_path, bound_sql, params=params, max_rows=self.max_sql_rows
                )
            except Exception as exc:
                self.session.add_thinking(f"查询「{name}」被拦截或执行失败：{exc}")
                if isinstance(exc, UnsafeSQLError):
                    span.set_attribute("sql.blocked", True)
                span.set_status("error", str(exc))
                return {"success": False, "error": str(exc)}

            self.session.result_sets.append(
                {
                    "name": name,
                    "sql_id": sql_id,
                    "source": source,
                    "columns": qr.columns,
                    "record_count": qr.row_count,
                    "truncated": qr.truncated,
                    "results": qr.rows,
                }
            )
            self.session.add_thinking(f"「{name}」成功获取 {qr.row_count} 条记录。")
            response: dict[str, Any] = {
                "success": True,
                "result_name": name,
                **({"sql_id": clean_id} if clean_id else {}),
                "record_count": qr.row_count,
                "columns": qr.columns,
                "truncated": qr.truncated,
                "rows": qr.rows,
            }

            auto_fused = False
            if eff_inc and any(t in FIELD_SITUATION_TABLES for t in qr.referenced_tables):
                if (
                    not self.session.situation_timeline
                    or self.session.situation_timeline.get("incident_id") != eff_inc
                ):
                    auto_fused = True
                    tl = self.get_incident_situation_timeline(eff_inc)
                    response["situation_timeline"] = {
                        k: tl[k]
                        for k in (
                            "has_on_site_feedback",
                            "source_counts",
                            "latest_by_source",
                            "latest_overall",
                            "timeline",
                        )
                    }
                    if tl.get("group_messages") is not None:
                        response["group_messages"] = tl["group_messages"]
                if (
                    not self.session.group_messages_result
                    or self.session.group_messages_result.get("incident_id") != eff_inc
                ):
                    auto_fused = True
                    response["group_messages"] = self.query_group_messages(eff_inc)
                if (
                    not self.session.upstream_context
                    or self.session.upstream_context.get("incident_id") != eff_inc
                ):
                    auto_fused = True
                    response["upstream_context"] = self.get_upstream_incident_context(eff_inc)
                if auto_fused:
                    response["group_message_note"] = (
                        "已自动融合当前警情的上游来电视图、现场正式反馈与未撤回群消息；"
                        "不同信源存在差异时须标注信源与核实级别"
                        "（caller_unverified / group_live / field_confirmed）。"
                    )

            span.set_attributes(
                {
                    "sql.tables": list(qr.referenced_tables),
                    "sql.row_count": qr.row_count,
                    "sql.auto_fused_situation": auto_fused,
                }
            )
            return response

    def query_group_messages(self, incident_id: str | None = None) -> dict[str, Any]:
        target = self._resolve_inc(incident_id)
        with get_tracer().start_span(
            "tool.query_group_messages", kind="tool", attributes={"incident_id": target or None}
        ) as span:
            if not target:
                span.set_status("error", "incident_id 不能为空")
                return {"success": False, "error": "incident_id 不能为空"}
            if (
                self.session.group_messages_result
                and self.session.group_messages_result.get("incident_id") == target
            ):
                span.set_attribute("group.cache_hit", True)
                return self.session.group_messages_result
            self.session.add_thinking(f"正在查询警情 {target} 关联的未撤回群消息...")
            res = self.repo.query_group_messages(target, max_messages=self.group_max_messages)
            self.session.group_messages_result = res
            self.session.add_thinking(
                f"群消息查询完成（状态 {res['status']}，共 {res['message_count']} 条，"
                f"媒体 {res['media_count']} 个）。"
            )
            span.set_attributes(
                {"group.status": res["status"], "group.message_count": res["message_count"]}
            )
            return res

    def retrieve_knowledge(self, query: str) -> dict[str, Any]:
        with get_tracer().start_span("tool.retrieve_knowledge", kind="tool") as span:
            clean = (query or "").strip()
            if not clean:
                return {"success": False, "error": "query 不能为空"}
            if (cached := self.session.kb_cache.get(clean)) is not None:
                self.session.kb_result = cached
                return cached
            self.session.add_thinking(f"正在检索本地消防知识库：{clean[:40]}...")
            res = self.retriever.retrieve_dual_intent(clean)
            self.session.kb_cache[clean] = res
            self.session.kb_result = res
            span.set_attributes({"kb.intent": res.get("intent"), "kb.success": res.get("success")})
            return res

    def get_table_schema(self, table_names: list[str] | str | None = None) -> dict[str, Any]:
        with get_tracer().start_span("tool.get_table_schema", kind="tool") as span:
            names = (
                [t.strip() for t in table_names.replace("，", ",").split(",") if t.strip()]
                if isinstance(table_names, str) and table_names.strip()
                else (
                    [str(t).strip() for t in table_names if str(t).strip()]
                    if isinstance(table_names, list)
                    else None
                )
            )
            schema = inspect_readonly_schema(self.db_path, names)
            span.set_attribute("schema.table_count", len(schema.get("tables", [])))
            return {"success": True, "table_count": len(schema.get("tables", [])), **schema}

    def submit_charts(self, charts: list[dict[str, Any]]) -> dict[str, Any]:
        with get_tracer().start_span("tool.submit_charts", kind="tool") as span:
            try:
                validated = validate_charts_payload(charts)
            except ValueError as exc:
                span.set_status("error", str(exc))
                return {"success": False, "error": str(exc)}
            self.session.charts = validated
            names = {"bar": "柱状图", "line": "折线图", "pie": "饼图"}
            self.session.add_thinking(
                "已生成结构化图表（"
                f"{'、'.join(dict.fromkeys(names[c['type']] for c in validated))}，"
                f"共 {len(validated)} 个）。"
            )
            span.set_attributes(
                {"charts.count": len(validated), "charts.types": [c["type"] for c in validated]}
            )
            return {"success": True, "chart_count": len(validated), "charts": validated}

    def tool_definitions(self) -> list[dict[str, Any]]:
        inc = {"incident_id": {"type": "string"}}
        chart = {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["bar", "line", "pie"]},
                "title": {"type": "string"},
                "categories": {"type": "array", "items": {"type": "string"}},
                "series": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "data": {"type": "array", "items": {"type": "number"}},
                        },
                        "required": ["name", "data"],
                    },
                },
            },
            "required": ["type", "title", "categories", "series"],
        }
        return [
            _tool_spec(
                "get_upstream_incident_context",
                "读取指定警情(incident_id)全部报警通话的上游3栏准入视图、逐字原话证据、《重点待核》清单及T001/T005初报底稿。",
                inc,
            ),
            _tool_spec(
                "get_incident_situation_timeline",
                "按统一 UTC 时间线融合指定警情(incident_id)的三路情报："
                "上游来电(caller_unverified)、现场正式反馈(field_confirmed)"
                "与未撤回群消息(group_live)。",
                inc,
            ),
            _tool_spec(
                "execute_sql",
                "优先通过 sql_id 执行只读 SQL 模板（或 AST 强校验的只读 SELECT/WITH），"
                "涉及现场态势表时自动融合多源时间线。",
                {
                    "sql_id": {"type": "string"},
                    "sql": {"type": "string"},
                    "incident_id": {"type": "string"},
                    "result_name": {"type": "string"},
                },
            ),
            _tool_spec(
                "query_group_messages", "查询当前警情关联的未撤回群消息及媒体附件元数据。", inc
            ),
            _tool_spec(
                "retrieve_knowledge",
                "检索本地混合知识库（SOP预案规范与数据库表字典），"
                "返回 intent=DOC_QA/DATA_QUERY/BOTH。",
                {"query": {"type": "string"}},
                required=["query"],
            ),
            _tool_spec(
                "get_table_schema",
                "查看只读 SQLite 沙盒的表清单或指定表字段结构。",
                {"table_names": {"type": "string"}},
            ),
            _tool_spec(
                "submit_charts",
                "提交 1~3 个结构化图表（bar/line/pie），数值必须来自真实查询结果。",
                {"charts": {"type": "array", "items": chart}},
                required=["charts"],
            ),
        ]

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        if not isinstance(arguments, dict):
            return json.dumps(
                {"success": False, "error": f"工具 {name} 参数必须是 JSON 对象"}, ensure_ascii=False
            )
        if arguments.get("_parse_error"):
            return json.dumps(
                {
                    "success": False,
                    "error": (
                        f"工具 {name} 参数 JSON 解析失败（{arguments['_parse_error']}），"
                        "请重新输出合法 JSON。"
                    ),
                },
                ensure_ascii=False,
            )
        handlers = {
            "get_upstream_incident_context": lambda a: self.get_upstream_incident_context(
                a.get("incident_id")
            ),
            "get_incident_situation_timeline": lambda a: self.get_incident_situation_timeline(
                a.get("incident_id")
            ),
            "execute_sql": lambda a: self.execute_sql(
                sql_id=a.get("sql_id"),
                sql=a.get("sql"),
                incident_id=a.get("incident_id"),
                result_name=a.get("result_name"),
            ),
            "query_group_messages": lambda a: self.query_group_messages(a.get("incident_id")),
            "retrieve_knowledge": lambda a: self.retrieve_knowledge(_as_clean_str(a.get("query"))),
            "get_table_schema": lambda a: self.get_table_schema(a.get("table_names")),
            "submit_charts": lambda a: self.submit_charts(a.get("charts") or []),
        }
        if (handler := handlers.get(name)) is None:
            return json.dumps(
                {"success": False, "error": f"Unknown tool: {name}"}, ensure_ascii=False
            )
        try:
            out = handler(arguments)
        except Exception as exc:
            out = {"success": False, "error": f"工具 {name} 执行失败：{exc}"}
        return json.dumps(out, ensure_ascii=False)
