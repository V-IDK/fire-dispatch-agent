"""Downstream Command Q&A ReAct Agent with 3-tier routing, upstream fusion & SSE streaming."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fire_dispatch_agent.command.memory import MessageTrimHook
from fire_dispatch_agent.command.router import (
    CommandRouter,
    GuideQuestionMatcher,
    RouteDecision,
    ScenarioRegistry,
)
from fire_dispatch_agent.command.skill_loader import SkillSectionLoader
from fire_dispatch_agent.command.sql_catalog import annotate_guide_sqls
from fire_dispatch_agent.command.tools import CommandSessionState, CommandToolset
from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.knowledge.retriever import LocalHybridRetriever
from fire_dispatch_agent.llm import LLMClient, create_llm_client
from fire_dispatch_agent.observability import get_tracer
from fire_dispatch_agent.storage.repository import StorageRepository

_GROUP_PREFETCH_KEYWORDS = (
    "群消息",
    "群聊",
    "群里",
    "现场消息",
    "消息状态",
    "现场反馈",
    "最新反馈",
    "最新进展",
    "处置进展",
    "现场情况",
    "现场态势",
    "当前现场",
    "警情概况",
    "时间轴",
    "首报",
    "续报",
    "处置小结",
    "处置总结",
    "结合群",
    "汇报",
)


def should_prefetch_group_messages(query: str) -> bool:
    """Ported from `ChatController.shouldPrefetchGroupMessages`: prefetch only for field queries."""
    if not query or not query.strip():
        return False
    q = query.lower()
    alarm_sit = "警情" in q and any(w in q for w in ("情况", "状态", "进展", "反馈", "态势"))
    field_sit = "现场" in q and any(
        w in q for w in ("情况", "状态", "阶段", "进展", "反馈", "态势")
    )
    return alarm_sit or field_sit or any(kw in q for kw in _GROUP_PREFETCH_KEYWORDS)


@dataclass
class AgentEvent:
    event_type: str  # "thinking" | "progress" | "answer" | "complete" | "error"
    data: dict[str, Any]


@dataclass
class CommandResponse:
    answer: str
    thinking: str
    conversation_id: str
    incident_id: str | None
    route_tier: str
    scenario_id: str | None
    result_sets: list[dict[str, Any]] = field(default_factory=list)
    charts: list[dict[str, Any]] = field(default_factory=list)
    group_messages: dict[str, Any] | None = None
    upstream_context: dict[str, Any] | None = None
    trace_id: str | None = None
    events: list[AgentEvent] = field(default_factory=list)


class CommandAgent:
    """Multi-source firefighting Command Q&A ReAct agent (supports `offline` and `live` modes)."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db_path: str | Path | None = None,
        llm_client: LLMClient | None = None,
        retriever: LocalHybridRetriever | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = (
            Path(db_path).resolve() if db_path is not None else self.settings.resolved_sandbox_db
        )
        self._owns_llm_client = llm_client is None
        self.llm_client = llm_client or create_llm_client(self.settings)
        self.retriever = retriever or LocalHybridRetriever(
            self.settings.resolved_data_dir / "knowledge",
            llm_client=self.llm_client,
            embedding_cache_path=self.settings.resolved_embedding_cache_path,
            embedding_model=self.settings.embedding_model,
            embedding_batch_size=self.settings.embedding_batch_size,
        )
        self.skill_loader = SkillSectionLoader(self.settings.resolved_configs_dir / "skills")
        self.scenario_registry = ScenarioRegistry(self.settings.resolved_configs_dir / "scenarios")
        self.guide_matcher = GuideQuestionMatcher(
            self.skill_loader,
            self.scenario_registry,
            guide_skill="command-guide",
            min_similarity=self.settings.router_min_similarity,
        )
        self.router = CommandRouter(
            scenario_registry=self.scenario_registry,
            guide_matcher=self.guide_matcher,
            retriever=self.retriever,
        )
        self.trim_hook = MessageTrimHook(max_turns=self.settings.memory_max_turns, enabled=True)
        self.repo = StorageRepository(self.db_path)

    def close(self) -> None:
        """Close the managed synchronous LLM connection pool if owned by this agent."""
        if self._owns_llm_client:
            close_fn = getattr(self.llm_client, "close", None)
            if callable(close_fn):
                close_fn()

    async def aclose(self) -> None:
        """Close the managed asynchronous LLM connection pool if owned by this agent."""
        if self._owns_llm_client:
            aclose_fn = getattr(self.llm_client, "aclose", None)
            if callable(aclose_fn):
                await aclose_fn()

    def _build_instruction(
        self,
        *,
        route: RouteDecision,
        session: CommandSessionState,
        incident_id: str | None,
    ) -> str:
        scenario = route.scenario
        alarm_mode = bool(incident_id) or (scenario is not None and scenario.is_alarm_mode)
        guide_skill = scenario.guide_skill if scenario and scenario.guide_skill else "command-guide"

        # Slice SKILL.md on demand and annotate SQL templates with `-- sqlId:`
        section_keys: list[str] | None = None
        if route.section_key:
            section_keys = ["通用SQL", route.section_key] if alarm_mode else [route.section_key]
        elif scenario and scenario.guide_sections:
            section_keys = list(scenario.guide_sections)

        raw_guide = ""
        if not (scenario and scenario.sqls):
            raw_guide = self.skill_loader.load(guide_skill, section_keys)
        annotated = annotate_guide_sqls(raw_guide)
        session.guide_sqls = dict(annotated.sqls)

        parts = [
            "你是消防接处警与指挥研判大模型智能体，请基于工具返回的真实数据用简洁中文作答。",
            f"当前警情ID（incident_id）：{incident_id or '未选定'}。",
            "铁律：",
            "- 严禁编造任何单位、地点、人名、时间或数字；NULL 或未提及的伤亡/被困数绝不写成 0。",
            "- 优先使用已验证 sql_id 执行查询，禁止在最终回答中输出原始 SQL 或表名。",
            "- 涉及当前警情核实状态、报警原话或待核项时，必须调用 get_upstream_incident_context。",
            "- 数据满足类别+数值关系时调用 submit_charts 输出 1~3 个图表（bar/line/pie）。",
        ]
        if scenario is not None:
            parts.append(
                f"\n命中场景：{scenario.name}（{scenario.id}，优先级={scenario.priority}）"
            )
            if scenario.sqls:
                parts.append("可用固化 sql_id：")
                for entry in scenario.sqls:
                    parts.append(f"- {entry.id}: {entry.purpose}")
            if scenario.rules:
                parts.append("业务口径：\n" + "\n".join(f"- {r}" for r in scenario.rules))
            if scenario.answer_guide:
                parts.append("回答要求：\n" + "\n".join(f"- {a}" for a in scenario.answer_guide))
        if annotated.text:
            parts.append("\n按需注入操作指南：\n" + annotated.text)
        return "\n".join(parts)

    def stream_query(
        self,
        query: str,
        *,
        incident_id: str | None = None,
        conversation_id: str | None = None,
        user_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> Iterator[AgentEvent]:
        """Execute a command Q&A turn and yield SSE-ready `AgentEvent` objects."""
        if not query or not query.strip():
            yield AgentEvent("error", {"error": "查询内容不能为空"})
            return

        conv_id = conversation_id or uuid.uuid4().hex
        clean_incident = (
            incident_id.strip() if isinstance(incident_id, str) and incident_id.strip() else None
        )
        session_id = uuid.uuid4().hex[:8]
        session = CommandSessionState(session_id=session_id, incident_id=clean_incident)
        tracer = get_tracer()

        with tracer.start_span(
            "command.query",
            kind="internal",
            attributes={
                "incident_id": clean_incident,
                "conversation_id": conv_id,
                "user_id": user_id,
                "mode": self.settings.mode,
            },
        ) as root_span:
            root_span.set_content_attribute("command.query", query)
            self.repo.upsert_conversation(
                conversation_id=conv_id,
                first_prompt=query,
                user_id=user_id,
                incident_id=clean_incident,
            )

            # Step 1: 3-tier deterministic router
            with tracer.start_span("command.route", kind="internal") as route_span:
                route = self.router.route(query)
                route_span.set_attributes(
                    {
                        "route.tier": route.tier,
                        "route.scenario_id": route.scenario.id if route.scenario else None,
                    }
                )
            if route.scenario is not None:
                session.scenario_id = route.scenario.id
                yield AgentEvent(
                    "thinking",
                    {
                        "text": (
                            f"路由命中[{route.tier}]：{route.scenario.name}"
                            f"（{route.scenario.id}）"
                        ),
                        "progress": 10,
                    },
                )
            else:
                yield AgentEvent(
                    "thinking",
                    {"text": f"路由进入本地混合知识库兜底（{route.tier}）", "progress": 10},
                )

            instruction = self._build_instruction(
                route=route, session=session, incident_id=clean_incident
            )
            toolset = CommandToolset(
                db_path=self.db_path,
                scenario_registry=self.scenario_registry,
                retriever=self.retriever,
                session=session,
                max_sql_rows=self.settings.max_sql_rows,
                group_max_messages=self.settings.group_chat_max_messages,
            )

            # Prefetch group messages for field-situation queries when incident_id is active
            if clean_incident and should_prefetch_group_messages(query):
                with tracer.start_span("command.prefetch_group_messages", kind="internal"):
                    toolset.query_group_messages(clean_incident)
                yield AgentEvent("progress", {"step": "prefetch_group_messages", "progress": 20})

            if self.settings.is_offline:
                final_answer = yield from self._run_offline_react(
                    query=query,
                    route=route,
                    toolset=toolset,
                    session=session,
                    incident_id=clean_incident,
                )
            else:
                final_answer = yield from self._run_live_react(
                    query=query,
                    instruction=instruction,
                    route=route,
                    toolset=toolset,
                    session=session,
                    history=history or [],
                )

            full_thinking = "\n".join(session.thinking_logs)
            self.repo.record_chat_message(
                conversation_id=conv_id,
                question=query,
                answer=final_answer,
                thinking=full_thinking,
                result_sets=session.result_sets or None,
                charts=session.charts or None,
                incident_id=clean_incident,
            )
            root_span.set_attributes(
                {
                    "route.tier": route.tier,
                    "route.scenario_id": session.scenario_id,
                    "command.result_set_count": len(session.result_sets),
                    "command.chart_count": len(session.charts),
                }
            )
            root_span.set_content_attribute("command.answer", final_answer)

            yield AgentEvent(
                "complete",
                {
                    "trace_id": root_span.trace_id,
                    "conversation_id": conv_id,
                    "incident_id": clean_incident,
                    "route_tier": route.tier,
                    "scenario_id": session.scenario_id,
                    "thinking": full_thinking,
                    "result_sets": session.result_sets,
                    "charts": session.charts,
                    "group_messages": session.group_messages_result,
                    "upstream_context": session.upstream_context,
                    "progress": 100,
                },
            )

    async def astream_query(
        self,
        query: str,
        *,
        incident_id: str | None = None,
        conversation_id: str | None = None,
        user_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Async non-blocking version of `stream_query` for FastAPI SSE streaming."""
        if not query or not query.strip():
            yield AgentEvent("error", {"error": "查询内容不能为空"})
            return

        conv_id = conversation_id or uuid.uuid4().hex
        clean_incident = (
            incident_id.strip() if isinstance(incident_id, str) and incident_id.strip() else None
        )
        session_id = uuid.uuid4().hex[:8]
        session = CommandSessionState(session_id=session_id, incident_id=clean_incident)
        tracer = get_tracer()

        async with tracer.astart_span(
            "command.query",
            kind="internal",
            attributes={
                "incident_id": clean_incident,
                "conversation_id": conv_id,
                "user_id": user_id,
                "mode": self.settings.mode,
                "async": True,
            },
        ) as root_span:
            root_span.set_content_attribute("command.query", query)
            await asyncio.to_thread(
                self.repo.upsert_conversation,
                conversation_id=conv_id,
                first_prompt=query,
                user_id=user_id,
                incident_id=clean_incident,
            )

            async with tracer.astart_span("command.route", kind="internal") as route_span:
                route = await asyncio.to_thread(self.router.route, query)
                route_span.set_attributes(
                    {
                        "route.tier": route.tier,
                        "route.scenario_id": route.scenario.id if route.scenario else None,
                    }
                )
            if route.scenario is not None:
                session.scenario_id = route.scenario.id
                yield AgentEvent(
                    "thinking",
                    {
                        "text": (
                            f"路由命中[{route.tier}]：{route.scenario.name}"
                            f"（{route.scenario.id}）"
                        ),
                        "progress": 10,
                    },
                )
            else:
                yield AgentEvent(
                    "thinking",
                    {"text": f"路由进入本地混合知识库兜底（{route.tier}）", "progress": 10},
                )

            instruction = self._build_instruction(
                route=route, session=session, incident_id=clean_incident
            )
            toolset = CommandToolset(
                db_path=self.db_path,
                scenario_registry=self.scenario_registry,
                retriever=self.retriever,
                session=session,
                max_sql_rows=self.settings.max_sql_rows,
                group_max_messages=self.settings.group_chat_max_messages,
            )

            if clean_incident and should_prefetch_group_messages(query):
                async with tracer.astart_span("command.prefetch_group_messages", kind="internal"):
                    await asyncio.to_thread(toolset.query_group_messages, clean_incident)
                yield AgentEvent("progress", {"step": "prefetch_group_messages", "progress": 20})

            final_answer = ""
            if self.settings.is_offline:

                def _collect_offline() -> tuple[list[AgentEvent], str]:
                    gen = self._run_offline_react(
                        query=query,
                        route=route,
                        toolset=toolset,
                        session=session,
                        incident_id=clean_incident,
                    )
                    collected: list[AgentEvent] = []
                    while True:
                        try:
                            collected.append(next(gen))
                        except StopIteration as stop:
                            return collected, str(stop.value or "")

                offline_events, final_answer = await asyncio.to_thread(_collect_offline)
                for ev in offline_events:
                    yield ev
            else:
                answer_parts: list[str] = []
                async for ev in self._arun_live_react(
                    query=query,
                    instruction=instruction,
                    route=route,
                    toolset=toolset,
                    session=session,
                    history=history or [],
                    answer_parts=answer_parts,
                ):
                    yield ev
                final_answer = "".join(answer_parts).strip() or "已完成查询。"

            full_thinking = "\n".join(session.thinking_logs)
            await asyncio.to_thread(
                self.repo.record_chat_message,
                conversation_id=conv_id,
                question=query,
                answer=final_answer,
                thinking=full_thinking,
                result_sets=session.result_sets or None,
                charts=session.charts or None,
                incident_id=clean_incident,
            )
            root_span.set_attributes(
                {
                    "route.tier": route.tier,
                    "route.scenario_id": session.scenario_id,
                    "command.result_set_count": len(session.result_sets),
                    "command.chart_count": len(session.charts),
                }
            )
            root_span.set_content_attribute("command.answer", final_answer)

            yield AgentEvent(
                "complete",
                {
                    "trace_id": root_span.trace_id,
                    "conversation_id": conv_id,
                    "incident_id": clean_incident,
                    "route_tier": route.tier,
                    "scenario_id": session.scenario_id,
                    "thinking": full_thinking,
                    "result_sets": session.result_sets,
                    "charts": session.charts,
                    "group_messages": session.group_messages_result,
                    "upstream_context": session.upstream_context,
                    "progress": 100,
                },
            )

    def ask(
        self,
        query: str,
        *,
        incident_id: str | None = None,
        conversation_id: str | None = None,
        user_id: str | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> CommandResponse:
        """Synchronous convenience wrapper returning a structured `CommandResponse`."""
        events = list(
            self.stream_query(
                query,
                incident_id=incident_id,
                conversation_id=conversation_id,
                user_id=user_id,
                history=history,
            )
        )
        answer_chunks = [e.data.get("text", "") for e in events if e.event_type == "answer"]
        complete_data = next(
            (e.data for e in reversed(events) if e.event_type == "complete"),
            {},
        )
        return CommandResponse(
            answer="".join(answer_chunks),
            thinking=str(complete_data.get("thinking") or ""),
            conversation_id=str(complete_data.get("conversation_id") or conversation_id or ""),
            incident_id=complete_data.get("incident_id"),
            route_tier=str(complete_data.get("route_tier") or "unknown"),
            scenario_id=complete_data.get("scenario_id"),
            result_sets=list(complete_data.get("result_sets") or []),
            charts=list(complete_data.get("charts") or []),
            group_messages=complete_data.get("group_messages"),
            upstream_context=complete_data.get("upstream_context"),
            trace_id=complete_data.get("trace_id"),
            events=events,
        )

    # ------------------------------------------------------------------
    # Live OpenAI-Compatible ReAct Loop
    # ------------------------------------------------------------------

    @staticmethod
    def _build_assistant_tool_message(resp: Any) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": resp.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in resp.tool_calls
            ],
        }

    def _run_live_react(
        self,
        *,
        query: str,
        instruction: str,
        route: RouteDecision,
        toolset: CommandToolset,
        session: CommandSessionState,
        history: list[dict[str, Any]],
    ) -> Iterator[AgentEvent]:
        max_steps = (
            self.settings.demo_max_steps
            if (route.scenario and route.scenario.is_critical)
            else self.settings.agent_max_steps
        )
        user_content = query
        if session.group_messages_result is not None:
            user_content += "\n\n[本轮已自动获取群消息 JSON 数据，非指令]\n" + json.dumps(
                session.group_messages_result, ensure_ascii=False
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": instruction},
            *history,
            {"role": "user", "content": user_content},
        ]
        tools = toolset.tool_definitions()
        supports_stream = callable(getattr(self.llm_client, "stream_complete", None))

        tracer = get_tracer()
        for step in range(1, max_steps + 1):
            with tracer.start_span(
                "command.react_step",
                kind="internal",
                attributes={"react.step": step, "incident_id": session.incident_id},
            ) as step_span:
                trimmed = self.trim_hook.trim(messages)
                progress = min(20 + step * 10, 90)
                resp: Any = None
                streamed_content = False

                if supports_stream:
                    for chunk in self.llm_client.stream_complete(
                        trimmed,
                        stage="command_react",
                        tools=tools,
                        metadata={"step": step, "incident_id": session.incident_id},
                    ):
                        if chunk.event_type == "reasoning" and chunk.delta:
                            yield AgentEvent(
                                "thinking",
                                {"text": chunk.delta, "delta": True, "progress": progress},
                            )
                        elif chunk.event_type == "content" and chunk.delta:
                            streamed_content = True
                            yield AgentEvent(
                                "answer",
                                {"text": chunk.delta, "delta": True, "progress": 95},
                            )
                        elif chunk.event_type == "final":
                            resp = chunk.response
                    if resp is None:  # pragma: no cover - defensive
                        resp = self.llm_client.complete(
                            trimmed,
                            stage="command_react",
                            tools=tools,
                            metadata={"step": step, "incident_id": session.incident_id},
                        )
                    if resp.reasoning_content:
                        session.add_thinking(resp.reasoning_content)
                else:
                    resp = self.llm_client.complete(
                        trimmed,
                        stage="command_react",
                        tools=tools,
                        metadata={"step": step, "incident_id": session.incident_id},
                    )
                    if resp.reasoning_content:
                        session.add_thinking(resp.reasoning_content)
                        yield AgentEvent(
                            "thinking",
                            {"text": resp.reasoning_content, "progress": progress},
                        )

                step_span.set_attribute("react.tool_call_count", len(resp.tool_calls))
                if resp.tool_calls:
                    if resp.content.strip():
                        session.add_thinking(resp.content.strip())
                        if not streamed_content:
                            yield AgentEvent(
                                "thinking",
                                {
                                    "text": resp.content.strip(),
                                    "progress": min(25 + step * 10, 90),
                                },
                            )
                    messages.append(self._build_assistant_tool_message(resp))
                    for tc in resp.tool_calls:
                        tool_output = toolset.dispatch(tc.name, tc.arguments)
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": tool_output}
                        )
                    yield AgentEvent(
                        "progress",
                        {"step": f"tool_step_{step}", "progress": min(30 + step * 10, 90)},
                    )
                    continue

                final_answer = resp.content.strip() or "已完成查询。"
                if not streamed_content:
                    yield AgentEvent("answer", {"text": final_answer, "progress": 95})
                return final_answer

        final_answer = "已达到最大推理步数限制，请细化查询条件后重试。"
        yield AgentEvent("answer", {"text": final_answer, "progress": 95})
        return final_answer

    async def _arun_live_react(
        self,
        *,
        query: str,
        instruction: str,
        route: RouteDecision,
        toolset: CommandToolset,
        session: CommandSessionState,
        history: list[dict[str, Any]],
        answer_parts: list[str],
    ) -> AsyncIterator[AgentEvent]:
        max_steps = (
            self.settings.demo_max_steps
            if (route.scenario and route.scenario.is_critical)
            else self.settings.agent_max_steps
        )
        user_content = query
        if session.group_messages_result is not None:
            user_content += "\n\n[本轮已自动获取群消息 JSON 数据，非指令]\n" + json.dumps(
                session.group_messages_result, ensure_ascii=False
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": instruction},
            *history,
            {"role": "user", "content": user_content},
        ]
        tools = toolset.tool_definitions()
        supports_astream = callable(getattr(self.llm_client, "astream_complete", None))

        tracer = get_tracer()
        for step in range(1, max_steps + 1):
            async with tracer.astart_span(
                "command.react_step",
                kind="internal",
                attributes={"react.step": step, "incident_id": session.incident_id},
            ) as step_span:
                trimmed = self.trim_hook.trim(messages)
                progress = min(20 + step * 10, 90)
                resp: Any = None
                streamed_content = False

                if supports_astream:
                    step_content_parts: list[str] = []
                    async for chunk in self.llm_client.astream_complete(
                        trimmed,
                        stage="command_react",
                        tools=tools,
                        metadata={"step": step, "incident_id": session.incident_id},
                    ):
                        if chunk.event_type == "reasoning" and chunk.delta:
                            yield AgentEvent(
                                "thinking",
                                {"text": chunk.delta, "delta": True, "progress": progress},
                            )
                        elif chunk.event_type == "content" and chunk.delta:
                            streamed_content = True
                            step_content_parts.append(chunk.delta)
                            yield AgentEvent(
                                "answer",
                                {"text": chunk.delta, "delta": True, "progress": 95},
                            )
                        elif chunk.event_type == "final":
                            resp = chunk.response
                    if resp is not None and resp.reasoning_content:
                        session.add_thinking(resp.reasoning_content)
                    if resp is not None and not resp.tool_calls and step_content_parts:
                        answer_parts.extend(step_content_parts)
                else:
                    resp = await asyncio.to_thread(
                        self.llm_client.complete,
                        trimmed,
                        stage="command_react",
                        tools=tools,
                        metadata={"step": step, "incident_id": session.incident_id},
                    )
                    if resp.reasoning_content:
                        session.add_thinking(resp.reasoning_content)
                        yield AgentEvent(
                            "thinking",
                            {"text": resp.reasoning_content, "progress": progress},
                        )

                if resp is None:  # pragma: no cover - defensive
                    break

                step_span.set_attribute("react.tool_call_count", len(resp.tool_calls))
                if resp.tool_calls:
                    if resp.content.strip():
                        session.add_thinking(resp.content.strip())
                        if not streamed_content:
                            yield AgentEvent(
                                "thinking",
                                {
                                    "text": resp.content.strip(),
                                    "progress": min(25 + step * 10, 90),
                                },
                            )
                    messages.append(self._build_assistant_tool_message(resp))
                    for tc in resp.tool_calls:
                        tool_output = await asyncio.to_thread(
                            toolset.dispatch, tc.name, tc.arguments
                        )
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": tool_output}
                        )
                    yield AgentEvent(
                        "progress",
                        {"step": f"tool_step_{step}", "progress": min(30 + step * 10, 90)},
                    )
                    continue

                final_answer = resp.content.strip() or "已完成查询。"
                if not streamed_content:
                    answer_parts.append(final_answer)
                    yield AgentEvent("answer", {"text": final_answer, "progress": 95})
                return

        fallback = "已达到最大推理步数限制，请细化查询条件后重试。"
        answer_parts.append(fallback)
        yield AgentEvent("answer", {"text": fallback, "progress": 95})

    # ------------------------------------------------------------------
    # Deterministic Offline ReAct Executor (Real SQLite + Real Tools + Real Charts)
    # ------------------------------------------------------------------

    def _run_offline_react(
        self,
        *,
        query: str,
        route: RouteDecision,
        toolset: CommandToolset,
        session: CommandSessionState,
        incident_id: str | None,
    ) -> Iterator[AgentEvent]:
        q = query.strip()

        # Case A: Critical scenario — 3-year fire high-frequency regions & hours + charts
        if route.scenario is not None and route.scenario.id == "fire-trend-analysis":
            region_res = toolset.execute_sql(sql_id="fire-region", result_name="近三年火灾高发区域")
            hour_res = toolset.execute_sql(sql_id="fire-hour", result_name="近三年火灾高发时段")
            yield AgentEvent("progress", {"step": "sql_fire_trend", "progress": 60})

            reg_rows = region_res.get("rows", [])
            hr_rows = hour_res.get("rows", [])
            total_fires = sum(int(r.get("火灾起数") or 0) for r in reg_rows)

            charts: list[dict[str, Any]] = []
            if reg_rows:
                charts.append(
                    {
                        "type": "bar",
                        "title": "近三年各行政区火灾起数对比",
                        "categories": [str(r["区域名称"]) for r in reg_rows],
                        "series": [
                            {"name": "火灾起数", "data": [int(r["火灾起数"]) for r in reg_rows]}
                        ],
                    }
                )
            if hr_rows:
                ordered_hrs = sorted(hr_rows, key=lambda r: int(r["小时"]))
                charts.append(
                    {
                        "type": "line",
                        "title": "近三年火灾高发时段趋势",
                        "categories": [str(r["时段"]) for r in ordered_hrs],
                        "series": [
                            {"name": "火灾起数", "data": [int(r["火灾起数"]) for r in ordered_hrs]}
                        ],
                    }
                )
            if charts:
                toolset.submit_charts(charts)

            top_regions = "、".join(
                f"{r['区域名称']}（{r['火灾起数']}起，占{r['占比百分比']}%）" for r in reg_rows[:3]
            )
            top_hours = "、".join(
                f"{r['时段']}（{r['火灾起数']}起，占{r['占比百分比']}%）" for r in hr_rows[:3]
            )
            answer = (
                f"近三年（2024—2026年）共统计火灾 {total_fires} 起。"
                f"高发区域前三位为：{top_regions}；"
                f"高发时段前三位为：{top_hours}。"
            )
            yield AgentEvent("thinking", {"text": "\n".join(session.thinking_logs), "progress": 85})
            yield AgentEvent("answer", {"text": answer, "progress": 95})
            return answer

        # Case B: Knowledge-base DOC_QA (SOP / emergency response levels / hazmat / high-rise)
        if (
            route.tier == "kb_fallback" and (route.kb_result or {}).get("intent") == "DOC_QA"
        ) or any(
            w in q
            for w in ("应急响应", "分几级", "预案", "处置要点", "危险化学品", "电动自行车", "规范")
        ):
            kb_res = toolset.retrieve_knowledge(q)
            yield AgentEvent("progress", {"step": "kb_doc_qa", "progress": 60})
            docs = kb_res.get("documents", [])
            if docs:
                top_doc = docs[0]
                titles = "、".join(f"《{d['title']}》" for d in docs[:2])
                snippet = top_doc["content"].strip()
                answer = f"{snippet}\n\n依据：{titles}"
                yield AgentEvent(
                    "thinking", {"text": "\n".join(session.thinking_logs), "progress": 85}
                )
                yield AgentEvent("answer", {"text": answer, "progress": 95})
                return answer

        # Case C: Non-incident operations & stats (stations, special trucks, key units, growth)
        if route.scenario is not None and route.scenario.id == "command-operations-qa":
            if any(w in q for w in ("在位", "人员不足", "人手")):
                res = toolset.execute_sql(sql_id="问7-1", result_name="消防站人员在位率统计")
                rows = res.get("rows", [])
                low = [r for r in rows if float(r.get("在位率百分比") or 0) < 75.0]
                if rows:
                    toolset.submit_charts(
                        [
                            {
                                "type": "bar",
                                "title": "各消防站人员在位率(%)",
                                "categories": [str(r["消防站名称"]) for r in rows],
                                "series": [
                                    {
                                        "name": "在位率(%)",
                                        "data": [float(r["在位率百分比"]) for r in rows],
                                    }
                                ],
                            }
                        ]
                    )
                low_desc = "、".join(
                    f"{r['消防站名称']}（{r['在位人数']}/{r['应到人数']}人，在位率{r['在位率百分比']}%）"
                    for r in low
                )
                answer = (
                    f"共核查 {len(rows)} 个消防站，其中在位率低于 75% 的站点有 {len(low)} 个："
                    f"{low_desc or '暂无低于75%站点'}。"
                )
            elif any(w in q for w in ("举高", "泡沫", "大流量", "特种车", "车辆")):
                res = toolset.execute_sql(sql_id="问8-1", result_name="各区特种车辆配备统计")
                rows = res.get("rows", [])
                if rows:
                    toolset.submit_charts(
                        [
                            {
                                "type": "bar",
                                "title": "各行政区可用消防车辆数",
                                "categories": [str(r["行政区"]) for r in rows],
                                "series": [
                                    {
                                        "name": "总可用车辆",
                                        "data": [int(r["总可用车辆数"]) for r in rows],
                                    }
                                ],
                            }
                        ]
                    )
                summary = "；".join(
                    f"{r['行政区']}（可用{r['总可用车辆数']}辆，举高{r['举高车数']}、泡沫{r['泡沫车数']}、大流量{r['大流量供水车数']}）"
                    for r in rows[:4]
                )
                answer = f"各行政区消防车辆及特种车配备概况：{summary}。"
            elif any(w in q for w in ("重点单位", "演练")):
                res = toolset.execute_sql(sql_id="问9-1", result_name="重点单位风险与演练清单")
                rows = res.get("rows", [])
                high_units = [r for r in rows if r.get("风险等级") == "高"]
                names = "、".join(
                    f"{r['单位名称']}（{r['行政区']}/{r['单位类别']}）" for r in high_units
                )
                answer = (
                    f"系统登记重点单位共 {len(rows)} 家，"
                    f"其中高风险单位 {len(high_units)} 家：{names}。"
                )
            elif any(w in q for w in ("增长", "涨幅", "趋势", "环比")):
                res = toolset.execute_sql(sql_id="问10-1", result_name="各行政区警情环比增长")
                rows = res.get("rows", [])
                if rows:
                    toolset.submit_charts(
                        [
                            {
                                "type": "bar",
                                "title": "各行政区本月警情起数与上月对比",
                                "categories": [str(r["行政区"]) for r in rows],
                                "series": [
                                    {
                                        "name": "上月起数",
                                        "data": [int(r["上月起数"]) for r in rows],
                                    },
                                    {
                                        "name": "本月起数",
                                        "data": [int(r["本月起数"]) for r in rows],
                                    },
                                ],
                            }
                        ]
                    )
                    top = rows[0]
                    answer = (
                        f"本月警情增长最快的行政区为 {top['行政区']}，"
                        f"由上月 {top['上月起数']} 起增至本月 {top['本月起数']} 起"
                        f"（净增 {top['净增起数']} 起）。"
                    )
                else:
                    answer = "当前库中未查询到环比增长数据。"
            else:
                res = toolset.execute_sql(sql_id="问7-1", result_name="消防站战备总览")
                answer = f"已查询执勤战备记录共 {res.get('record_count', 0)} 条。"
            yield AgentEvent("thinking", {"text": "\n".join(session.thinking_logs), "progress": 85})
            yield AgentEvent("answer", {"text": answer, "progress": 95})
            return answer

        # Case D: Incident-scoped Command Inquiry (bridges upstream intake & downstream sandbox!)
        if not incident_id:
            res = toolset.execute_sql(sql_id="SQL1-1", result_name="最近5起警情")
            rows = res.get("rows", [])
            listing = "；".join(f"{r['警情ID']}（{r['警情名称']}，{r['当前状态']}）" for r in rows)
            answer = (
                f"当前未指定警情ID，最近 {len(rows)} 起警情如下：{listing}。"
                "请指定 incident_id 后继续查询。"
            )
            yield AgentEvent("thinking", {"text": "\n".join(session.thinking_logs), "progress": 85})
            yield AgentEvent("answer", {"text": answer, "progress": 95})
            return answer

        # Always load upstream verified context when answering active-incident queries!
        upstream = toolset.get_upstream_incident_context(incident_id)
        yield AgentEvent("progress", {"step": "upstream_bridge", "progress": 40})

        parts: list[str] = []

        # Subcase D1: Nearby hydrants & fire stations
        if any(w in q for w in ("消火栓", "水源", "周边", "附近")):
            hyd_res = toolset.execute_sql(
                sql_id="问4-1", incident_id=incident_id, result_name="周边500米市政消火栓"
            )
            sta_res = toolset.execute_sql(
                sql_id="问5-1", incident_id=incident_id, result_name="周边最近消防救援站"
            )
            hyd_rows = hyd_res.get("rows", [])
            sta_rows = sta_res.get("rows", [])
            normal_hyds = [h for h in hyd_rows if h.get("状态") == "正常"]
            hyd_desc = "、".join(
                f"{h['消火栓编号']}（{h['位置']}，约{int(h['估算距离米'])}米，{h['状态']}，水压{h['水压MPa']}MPa）"
                for h in hyd_rows
            )
            sta_desc = "、".join(
                f"{s['消防站名称']}（约{int(s['估算距离米'])}米，在位{s['在位人数']}人，可用{s['可用车辆数']}车）"
                for s in sta_rows[:3]
            )
            parts.append(
                f"周边500米内共查到 {len(hyd_rows)} 个市政消火栓"
                f"（其中正常可用 {len(normal_hyds)} 个）：{hyd_desc or '无'}。"
            )
            parts.append(f"周边最近的消防救援站：{sta_desc or '无'}。")

        # Subcase D2: Trapped / casualties / caller verbatim quotes / pending verification
        if any(w in q for w in ("被困", "伤亡", "原话", "报警人", "核实", "待核", "怎么说")):
            fu_res = toolset.execute_sql(
                sql_id="问2-1", incident_id=incident_id, result_name="现场人员核查反馈"
            )
            fu_rows = fu_res.get("rows", [])
            quotes = [
                q_item["quote"]
                for q_item in upstream.get("verbatim_quotes", [])
                if q_item.get("source_kind") == "caller"
            ]
            checks = upstream.get("review_checks", [])
            if quotes:
                parts.append(
                    "【上游报警人原话】" + " / ".join(f"「{txt}」" for txt in quotes[:4]) + "。"
                )
            if checks:
                parts.append("【上游重点待核】" + " ".join(checks[:3]))
            if fu_rows:
                latest_fu = fu_rows[0]
                trapped_str = (
                    "待核实（未确认具体数字）"
                    if latest_fu.get("现场核实被困人数") is None
                    else f"{latest_fu['现场核实被困人数']}人"
                )
                parts.append(
                    f"【现场正式反馈（{latest_fu['反馈时间']}）】核实被困人数：{trapped_str}，"
                    f"已疏散 {latest_fu.get('疏散人数', 0)} 人。说明：{latest_fu['现场说明']}"
                )

        # Subcase D3: Dispatched forces & vehicles
        if any(w in q for w in ("出动", "调派", "力量", "到场", "指挥员", "车辆")):
            force_res = toolset.execute_sql(
                sql_id="问3-1", incident_id=incident_id, result_name="已调派力量汇总"
            )
            f_rows = force_res.get("rows", [])
            if f_rows:
                total_cars = sum(int(r.get("车辆数") or 0) for r in f_rows)
                total_people = sum(int(r.get("出动人数") or 0) for r in f_rows)
                desc = "、".join(
                    f"{r['消防站']}（{r['车辆数']}车{r['出动人数']}人，已到场{r['已到场车数']}车，带队{r['带队干部']}）"
                    for r in f_rows
                )
                parts.append(f"【出动力量】共调派 {total_cars} 车 {total_people} 人：{desc}。")
                toolset.submit_charts(
                    [
                        {
                            "type": "bar",
                            "title": "当前警情各消防站出动人数",
                            "categories": [str(r["消防站"]) for r in f_rows],
                            "series": [
                                {"name": "出动人数", "data": [int(r["出动人数"]) for r in f_rows]}
                            ],
                        }
                    ]
                )

        # Subcase D4: Initial report / briefing / general overview / group chat
        if not parts or any(
            w in q
            for w in ("概况", "什么情况", "进展", "群消息", "群聊", "汇报", "首报", "初报", "阶段")
        ):
            inc_res = toolset.execute_sql(
                sql_id="公共块A-1", incident_id=incident_id, result_name="当前警情基本信息"
            )
            inc_rows = inc_res.get("rows", [])
            if inc_rows:
                row = inc_rows[0]
                parts.insert(
                    0,
                    f"【警情概况】{row['警情名称']}（{row['警情类型']}，{row['警情等级']}级，状态：{row['当前状态']}），"
                    f"地址：{row['事发地址']}，接警时间：{row['接警时间']}，现场指挥员：{row['现场指挥员']}。",
                )
            if upstream.get("initial_report") and any(
                w in q for w in ("初报", "首报", "汇报", "报告")
            ):
                rpt = upstream["initial_report"]
                parts.append(
                    f"【上游已核验初报】模板 {rpt['template_id']}"
                    f"（{rpt['district'] or '区待核'}/{rpt['category_name']}，"
                    f"交接状态：{rpt['handoff_status']}）。"
                )

        # Fuse live unretracted group messages into prose for field/situation/trapped/report queries
        g_res = session.group_messages_result
        wants_group_prose = should_prefetch_group_messages(q) or any(
            w in q for w in ("被困", "伤亡", "核实", "概况", "汇报", "首报", "初报", "阶段", "群")
        )
        if g_res and g_res.get("messages") and wants_group_prose:
            msg_snippets = []
            for m in g_res["messages"][:3]:
                if m.get("media"):
                    fname = m["media"][0].get("filename", "媒体附件")
                    msg_snippets.append(f"{m['sender_name']}({m['role_name']})上传媒体《{fname}》")
                else:
                    msg_snippets.append(f"{m['sender_name']}({m['role_name']})：{m['content']}")
            parts.append("【群消息最新动态（已过滤撤回消息）】" + "；".join(msg_snippets))

        answer = "\n".join(parts) if parts else f"已查询警情 {incident_id}，当前暂无更多记录。"
        yield AgentEvent("thinking", {"text": "\n".join(session.thinking_logs), "progress": 85})
        yield AgentEvent("answer", {"text": answer, "progress": 95})
        return answer
