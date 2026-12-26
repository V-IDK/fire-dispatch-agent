"""FastAPI server exposing unified upstream intake and downstream SSE command Q&A endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from fire_dispatch_agent import __version__
from fire_dispatch_agent.admission.errors import AdmissionError
from fire_dispatch_agent.api.schemas import (
    BranchSwitchRequest,
    ChatRequest,
    ChatResponse,
    CompactRequest,
    ConversationDeleteResponse,
    HealthResponse,
    IntakeRequest,
    IntakeResponse,
)
from fire_dispatch_agent.command.agent import CommandAgent
from fire_dispatch_agent.command.sql_guard import execute_readonly_sql
from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.intake.pipeline import run_intake_pipeline
from fire_dispatch_agent.observability import build_tracer_from_settings, use_tracer
from fire_dispatch_agent.storage.repository import StorageRepository
from fire_dispatch_agent.storage.sandbox import seed_sandbox


def _extract_report_fields(
    report: dict[str, Any] | None,
) -> tuple[str | None, str | None, list[str], dict[str, Any] | None]:
    if not report:
        return None, None, [], None
    routing = report.get("routing")
    if routing is None and isinstance(report.get("fact_plan"), dict):
        routing = report["fact_plan"].get("routing")
    template_id = report.get("template_id")
    if template_id is None and isinstance(routing, dict):
        template_id = routing.get("template_id")
    markdown = report.get("markdown")
    review_checks = list(report.get("review_checks") or [])
    return template_id, markdown, review_checks, routing


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"


def create_app(
    *,
    settings: Settings | None = None,
    db_path: str | Path | None = None,
    auto_seed: bool = True,
) -> FastAPI:
    """Build the unified Fire Dispatch Agent FastAPI application."""
    cfg = settings or get_settings()
    resolved_db = (
        Path(db_path).resolve() if db_path is not None else cfg.resolve_path(cfg.sandbox_db)
    )
    if auto_seed:
        seed_sandbox(resolved_db)

    tracer = build_tracer_from_settings(cfg)
    repo = StorageRepository(resolved_db)
    agent = CommandAgent(settings=cfg, db_path=resolved_db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await agent.aclose()
            agent.close()

    app = FastAPI(
        title="Fire Dispatch Agent API",
        version=__version__,
        description=(
            "Unified pure-Python firefighting dispatch intake, verified initial reporting, "
            "and multi-source command Q&A agent bridged by `incident_id`."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def bind_app_tracer(request: Request, call_next: Any) -> Any:
        with use_tracer(tracer):
            return await call_next(request)

    app.state.settings = cfg
    app.state.db_path = resolved_db
    app.state.tracer = tracer
    app.state.repo = repo
    app.state.agent = agent

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            mode=cfg.mode,
            version=__version__,
            db_path=str(resolved_db),
        )

    @app.post("/api/intake", response_model=IntakeResponse)
    def intake(req: IntakeRequest) -> IntakeResponse:
        try:
            result = run_intake_pipeline(
                req.task_input,
                close=req.close,
                call_label=req.call_label,
                settings=cfg,
                llm_client=agent.llm_client,
                retriever=agent.retriever,
                db_path=resolved_db,
            )
        except (ValueError, AdmissionError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        view = result.get("view") or {}
        template_id, markdown, checks, routing = _extract_report_fields(result.get("report"))
        return IntakeResponse(
            incident_id=str(result["incident_id"]),
            call_id=str(result["call_id"]),
            run_id=result.get("run_id"),
            trace_id=result.get("trace_id"),
            status=str(result["status"]),
            reused_closed=bool(result.get("reused_closed", False)),
            handoff_status=result.get("handoff_status"),
            current_fact_count=len(view.get("current_facts", [])),
            unresolved_fact_count=len(view.get("unresolved_facts", [])),
            disputed_fact_count=len(view.get("disputed_facts", [])),
            pending_candidate_count=len(view.get("pending_candidates", [])),
            evidence_count=len(view.get("evidence", [])),
            report_template_id=template_id,
            report_markdown=markdown,
            review_checks=checks,
            routing=routing,
            role_audit=result.get("role_audit"),
        )

    @app.get("/api/incidents/{incident_id}")
    def get_incident_dossier(incident_id: str) -> dict[str, Any]:
        clean_id = incident_id.strip()
        if not clean_id:
            raise HTTPException(status_code=400, detail="incident_id must not be empty")

        views = repo.get_incident_views(clean_id)
        reports = repo.get_incident_reports(clean_id)

        inc_q = execute_readonly_sql(
            resolved_db,
            "SELECT * FROM incidents WHERE incident_id = ?",
            params=(clean_id,),
            max_rows=5,
        )
        units_q = execute_readonly_sql(
            resolved_db,
            "SELECT * FROM dispatched_units WHERE incident_id = ? ORDER BY dispatched_at ASC",
            params=(clean_id,),
            max_rows=100,
        )
        updates_q = execute_readonly_sql(
            resolved_db,
            "SELECT * FROM field_updates WHERE incident_id = ? ORDER BY reported_at DESC",
            params=(clean_id,),
            max_rows=100,
        )
        group_messages = repo.query_group_messages(clean_id)

        if not views and not reports and not inc_q.rows:
            raise HTTPException(
                status_code=404,
                detail=f"Incident {clean_id!r} not found in upstream ledger or sandbox.",
            )

        timeline = repo.build_incident_timeline(clean_id)
        latest_view = views[0]["view"] if views else None
        latest_report = reports[0] if reports else None
        return {
            "incident_id": clean_id,
            "sandbox_incident": inc_q.rows[0] if inc_q.rows else None,
            "dispatched_units": units_q.rows,
            "field_updates": updates_q.rows,
            "group_messages": group_messages,
            "upstream_view": latest_view,
            "upstream_views": views,
            "upstream_views_count": len(views),
            "initial_report": latest_report,
            "initial_reports": reports,
            "initial_reports_count": len(reports),
            "situation_timeline": {
                "has_on_site_feedback": timeline["has_on_site_feedback"],
                "source_counts": timeline["source_counts"],
                "latest_by_source": timeline["latest_by_source"],
                "latest_overall": timeline["latest_overall"],
                "timeline": timeline["timeline"],
            },
        }

    @app.post("/api/chat", response_model=ChatResponse)
    def chat_sync(req: ChatRequest) -> ChatResponse:
        try:
            res = agent.ask(
                req.query,
                incident_id=req.incident_id,
                conversation_id=req.conversation_id,
                user_id=req.user_id,
                leaf_id=req.leaf_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ChatResponse(
            conversation_id=res.conversation_id,
            incident_id=res.incident_id,
            leaf_entry_id=res.leaf_entry_id,
            compaction=res.compaction,
            route_tier=res.route_tier,
            scenario_id=res.scenario_id,
            answer=res.answer,
            thinking=res.thinking,
            result_sets=res.result_sets,
            charts=res.charts,
            group_messages=res.group_messages,
            upstream_context=res.upstream_context,
            situation_timeline=res.situation_timeline,
            trace_id=res.trace_id,
        )

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            with use_tracer(tracer):
                try:
                    async for ev in agent.astream_query(
                        req.query,
                        incident_id=req.incident_id,
                        conversation_id=req.conversation_id,
                        user_id=req.user_id,
                        leaf_id=req.leaf_id,
                    ):
                        yield _format_sse(ev.event_type, ev.data)
                except Exception as exc:  # pragma: no cover - defensive SSE error frame
                    yield _format_sse("error", {"error": True, "message": str(exc)})

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/conversations")
    def list_conversations(
        user_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        convs = repo.list_conversations(user_id=user_id)
        return {"conversations": convs, "count": len(convs)}

    @app.get("/api/conversations/{conversation_id}/messages")
    def get_conversation_messages(
        conversation_id: str,
        leaf_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            msgs = repo.list_chat_messages(conversation_id, leaf_id=leaf_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "conversation_id": conversation_id,
            "messages": msgs,
            "count": len(msgs),
        }

    @app.get("/api/conversations/{conversation_id}/tree")
    def get_conversation_tree(
        conversation_id: str,
        leaf_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        tree = repo.get_session_tree(conversation_id)
        if not tree["exists"]:
            raise HTTPException(
                status_code=404, detail=f"Conversation {conversation_id!r} not found."
            )
        try:
            proj = agent.compactor.build_context(conversation_id, leaf_id=leaf_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tree["projected_context"] = {
            "leaf_entry_id": proj.leaf_entry_id,
            "latest_compaction_id": proj.latest_compaction_id,
            "tail_entry_ids": proj.tail_entry_ids,
            "included_entry_ids": proj.included_entry_ids,
            "omitted_entry_ids": proj.omitted_entry_ids,
            "message_count": len(proj.messages),
            "estimated_tokens": proj.estimated_tokens,
        }
        return tree

    @app.post("/api/conversations/{conversation_id}/compact")
    async def compact_conversation(
        conversation_id: str,
        req: CompactRequest | None = None,
    ) -> dict[str, Any]:
        conv = repo.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(
                status_code=404, detail=f"Conversation {conversation_id!r} not found."
            )
        body = req or CompactRequest()
        try:
            return await agent.acompact_conversation(
                conversation_id,
                leaf_id=body.leaf_id,
                custom_instructions=body.custom_instructions,
                trigger="manual",
                force=body.force,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/conversations/{conversation_id}/branch")
    def switch_conversation_branch(
        conversation_id: str,
        req: BranchSwitchRequest,
    ) -> dict[str, Any]:
        conv = repo.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(
                status_code=404, detail=f"Conversation {conversation_id!r} not found."
            )
        try:
            return repo.switch_conversation_leaf(conversation_id, req.leaf_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/conversations/{conversation_id}", response_model=ConversationDeleteResponse)
    def delete_conversation_rest(conversation_id: str) -> ConversationDeleteResponse:
        deleted_rows = repo.delete_conversation(conversation_id)
        return ConversationDeleteResponse(
            conversation_id=conversation_id,
            deleted=deleted_rows > 0,
            deleted_rows=deleted_rows,
        )

    @app.post("/api/conversations/delete", response_model=ConversationDeleteResponse)
    def delete_conversation_compat(
        conversation_id: str = Query(..., min_length=1),
    ) -> ConversationDeleteResponse:
        deleted_rows = repo.delete_conversation(conversation_id)
        return ConversationDeleteResponse(
            conversation_id=conversation_id,
            deleted=deleted_rows > 0,
            deleted_rows=deleted_rows,
        )

    @app.get("/api/traces")
    def list_traces(
        limit: int = Query(default=50, ge=1, le=500),
        incident_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        traces = tracer.store.list_traces(limit=limit, incident_id=incident_id)
        return {"traces": traces, "count": len(traces)}

    @app.get("/api/traces/{trace_id}")
    def get_trace_detail(trace_id: str) -> dict[str, Any]:
        tree = tracer.store.get_trace_tree(trace_id.strip())
        if tree is None:
            raise HTTPException(status_code=404, detail=f"Trace {trace_id!r} not found.")
        return tree

    return app
