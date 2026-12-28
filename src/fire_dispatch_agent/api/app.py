"""FastAPI server exposing unified upstream intake, SSE command Q&A & optional SPA web UI."""

from __future__ import annotations

import asyncio
import html
import json
import re
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import openai
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from jsonschema import ValidationError

from fire_dispatch_agent import __version__
from fire_dispatch_agent.admission.errors import AdmissionError
from fire_dispatch_agent.api.schemas import (
    BranchSwitchRequest,
    ChatRequest,
    ChatResponse,
    CompactRequest,
    ConversationDeleteResponse,
    ConversationItem,
    ConversationListResponse,
    ConversationMessagesResponse,
    FixtureDetailResponse,
    FixtureListResponse,
    FixtureSummary,
    HealthResponse,
    IncidentListResponse,
    IncidentSummary,
    IntakeRequest,
    IntakeResponse,
    TraceListResponse,
    TraceSummaryItem,
)
from fire_dispatch_agent.command.agent import CommandAgent
from fire_dispatch_agent.command.sql_catalog import SAFE_ID_RE
from fire_dispatch_agent.config import Settings, get_settings
from fire_dispatch_agent.intake.pipeline import run_intake_pipeline
from fire_dispatch_agent.observability import build_tracer_from_settings, use_tracer
from fire_dispatch_agent.storage.sandbox import seed_sandbox

_SAFE_FIXTURE_RE = re.compile(r"^[A-Za-z0-9_.-]+\.json$")


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _render_synthetic_media_svg(meta: dict[str, Any]) -> str:
    title = html.escape(str(meta.get("filename") or meta.get("media_id") or "媒体附件"))
    sender = html.escape(f"{meta.get('sender_name', '')} ({meta.get('role_name', '')})".strip())
    inc_id = html.escape(str(meta.get("incident_id") or ""))
    media_id = html.escape(str(meta.get("media_id") or ""))
    uploaded = html.escape(str(meta.get("uploaded_at") or "合成沙盒媒体"))
    size_b = meta.get("size_bytes")
    size_txt = f"{size_b / 1024:.1f} KB" if isinstance(size_b, int) and size_b > 0 else "Synthetic"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">'
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1e293b"/>'
        "</linearGradient></defs>"
        '<rect width="640" height="360" rx="16" fill="url(#bg)"/>'
        '<rect x="24" y="24" width="592" height="312" rx="12" fill="none" '
        'stroke="#f59e0b" stroke-opacity="0.45" stroke-width="1.5" stroke-dasharray="6 4"/>'
        '<text x="48" y="72" fill="#f59e0b" font-family="system-ui, sans-serif" '
        'font-size="14" font-weight="700">FIRE DISPATCH AGENT · SYNTHETIC FIELD MEDIA</text>'
        f'<text x="48" y="132" fill="#f8fafc" font-family="system-ui, sans-serif" '
        f'font-size="24" font-weight="700">{title}</text>'
        f'<text x="48" y="178" fill="#cbd5e1" font-family="system-ui, sans-serif" '
        f'font-size="15">警情编号：{inc_id} ｜ 媒体ID：{media_id}</text>'
        f'<text x="48" y="214" fill="#94a3b8" font-family="system-ui, sans-serif" '
        f'font-size="14">上传人：{sender}</text>'
        f'<text x="48" y="248" fill="#94a3b8" font-family="system-ui, sans-serif" '
        f'font-size="14">时间：{uploaded} ｜ 大小：{html.escape(size_txt)}</text>'
        '<text x="48" y="304" fill="#64748b" font-family="system-ui, sans-serif" '
        'font-size="12">沙盒合成占位预览（无真实现场影像数据）</text>'
        "</svg>"
    )


def create_app(
    *,
    settings: Settings | None = None,
    db_path: str | Path | None = None,
    auto_seed: bool = True,
    web_dist_dir: str | Path | None = None,
) -> FastAPI:
    """Build the unified Fire Dispatch Agent FastAPI application."""
    cfg = settings or get_settings()
    resolved_db = Path(db_path).resolve() if db_path is not None else cfg.resolved_sandbox_db
    resolved_web_dist = (
        Path(web_dist_dir).resolve() if web_dist_dir is not None else cfg.resolved_web_dist_dir
    )
    has_web_ui = (resolved_web_dist / "index.html").is_file()

    if auto_seed:
        seed_sandbox(resolved_db)

    tracer = build_tracer_from_settings(cfg)
    agent = CommandAgent(settings=cfg, db_path=resolved_db)
    repo = agent.repo

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            agent.close()

    app = FastAPI(
        title="Fire Dispatch Agent API",
        version=__version__,
        description=(
            "Unified pure-Python firefighting dispatch intake, verified initial reporting, "
            "and multi-source command Q&A agent."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.parsed_cors_origins,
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

    def _require_conversation(conversation_id: str) -> dict[str, Any]:
        if (conv := repo.get_conversation(conversation_id)) is None:
            raise HTTPException(
                status_code=404, detail=f"Conversation {conversation_id!r} not found."
            )
        return conv

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            mode="live",
            version=__version__,
            db_path=str(resolved_db),
            llm_model=cfg.llm_model,
            embeddings_enabled=cfg.embeddings_enabled,
            asr_backend=cfg.asr_backend,
            trace_enabled=cfg.trace_enabled,
            web_ui_built=has_web_ui,
        )

    @app.get("/api/fixtures", response_model=FixtureListResponse)
    def list_fixtures() -> FixtureListResponse:
        fixtures_dir = cfg.resolved_data_dir / "fixtures"
        items: list[FixtureSummary] = []
        if fixtures_dir.is_dir():
            for path in sorted(fixtures_dir.glob("*.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    case, turns = raw.get("case") or {}, raw.get("turns") or []
                    first = next(
                        (
                            str(t.get("text") or "")
                            for t in turns
                            if t.get("role") == "caller" or t.get("turn_index") == 2
                        ),
                        str(turns[0].get("text") or "") if turns else "",
                    )
                    items.append(
                        FixtureSummary(
                            name=path.name,
                            incident_id=str(case.get("incident_id") or ""),
                            call_id=str(case.get("call_id") or ""),
                            cutoff_id=str(case.get("cutoff_id") or "end"),
                            turn_count=len(turns),
                            preview=first[:80],
                        )
                    )
                except (OSError, ValueError):
                    continue
        return FixtureListResponse(fixtures=items, count=len(items))

    @app.get("/api/fixtures/{fixture_name}", response_model=FixtureDetailResponse)
    def get_fixture(fixture_name: str) -> FixtureDetailResponse:
        clean = fixture_name.strip()
        if not _SAFE_FIXTURE_RE.fullmatch(clean) or ".." in clean:
            raise HTTPException(status_code=400, detail="Invalid fixture filename.")
        fixtures_dir = (cfg.resolved_data_dir / "fixtures").resolve()
        target = (fixtures_dir / clean).resolve()
        if not target.is_relative_to(fixtures_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail=f"Fixture {clean!r} not found.")
        return FixtureDetailResponse(
            name=clean, task_input=json.loads(target.read_text(encoding="utf-8"))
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
        except openai.APITimeoutError as exc:
            raise HTTPException(
                status_code=504, detail=f"Upstream LLM request timed out: {exc}"
            ) from exc
        except (openai.OpenAIError, ValidationError, RuntimeError) as exc:
            raise HTTPException(
                status_code=502, detail=f"Upstream LLM gateway error: {exc}"
            ) from exc

        view, report = result.get("view") or {}, result.get("report") or {}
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
            report_template_id=report.get("template_id"),
            report_markdown=report.get("markdown"),
            review_checks=list(report.get("review_checks") or []),
            routing=report.get("routing"),
            role_audit=result.get("role_audit"),
            view=view or None,
            task_input=result.get("task_input") or req.task_input,
        )

    @app.get("/api/incidents", response_model=IncidentListResponse)
    def list_incidents(limit: int = Query(default=100, ge=1, le=500)) -> IncidentListResponse:
        rows = [IncidentSummary.model_validate(r) for r in repo.list_incidents(limit=limit)]
        return IncidentListResponse(incidents=rows, count=len(rows))

    @app.get("/api/incidents/{incident_id}")
    def get_incident_dossier(incident_id: str) -> dict[str, Any]:
        clean = incident_id.strip()
        if not clean:
            raise HTTPException(status_code=400, detail="incident_id must not be empty")
        if (dossier := repo.get_incident_dossier(clean)) is None:
            raise HTTPException(status_code=404, detail=f"Incident {clean!r} not found.")
        return dossier

    @app.get("/media/{media_id}")
    def get_synthetic_media(media_id: str) -> Response:
        clean = media_id.strip()
        if not SAFE_ID_RE.fullmatch(clean) or ".." in clean:
            raise HTTPException(status_code=400, detail="Invalid media_id.")
        if (meta := repo.get_group_media_metadata(clean)) is None:
            raise HTTPException(status_code=404, detail=f"Media {clean!r} not found.")
        return Response(content=_render_synthetic_media_svg(meta), media_type="image/svg+xml")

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
        except openai.APITimeoutError as exc:
            raise HTTPException(
                status_code=504, detail=f"Upstream LLM request timed out: {exc}"
            ) from exc
        except (openai.OpenAIError, ValidationError, RuntimeError) as exc:
            raise HTTPException(
                status_code=502, detail=f"Upstream LLM gateway error: {exc}"
            ) from exc
        return ChatResponse.model_validate(res)

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            cancelled = threading.Event()

            def _enqueue(item: str | None) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    pass

            def _produce() -> None:
                with use_tracer(tracer):
                    try:
                        for ev in agent.stream_query(
                            req.query,
                            incident_id=req.incident_id,
                            conversation_id=req.conversation_id,
                            user_id=req.user_id,
                            leaf_id=req.leaf_id,
                        ):
                            if cancelled.is_set():
                                break
                            _enqueue(_format_sse(ev.event_type, ev.data))
                    except Exception as exc:
                        if not cancelled.is_set():
                            _enqueue(_format_sse("error", {"error": str(exc), "message": str(exc)}))
                    finally:
                        _enqueue(None)

            worker = threading.Thread(target=_produce, daemon=True)
            worker.start()
            try:
                while (chunk := await queue.get()) is not None:
                    yield chunk
            finally:
                cancelled.set()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/conversations", response_model=ConversationListResponse)
    def list_conversations(user_id: str | None = Query(default=None)) -> ConversationListResponse:
        convs = [
            ConversationItem.model_validate(c) for c in repo.list_conversations(user_id=user_id)
        ]
        return ConversationListResponse(conversations=convs, count=len(convs))

    @app.get(
        "/api/conversations/{conversation_id}/messages", response_model=ConversationMessagesResponse
    )
    def get_conversation_messages(
        conversation_id: str, leaf_id: str | None = Query(default=None)
    ) -> ConversationMessagesResponse:
        try:
            msgs = repo.list_chat_messages(conversation_id, leaf_id=leaf_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ConversationMessagesResponse(
            conversation_id=conversation_id, messages=msgs, count=len(msgs)
        )

    @app.get("/api/conversations/{conversation_id}/tree")
    def get_conversation_tree(
        conversation_id: str, leaf_id: str | None = Query(default=None)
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
    def compact_conversation(
        conversation_id: str, req: CompactRequest | None = None
    ) -> dict[str, Any]:
        _require_conversation(conversation_id)
        body = req or CompactRequest()
        try:
            return agent.compact_conversation(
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
        conversation_id: str, req: BranchSwitchRequest
    ) -> dict[str, Any]:
        _require_conversation(conversation_id)
        try:
            return repo.switch_conversation_leaf(conversation_id, req.leaf_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/conversations/{conversation_id}", response_model=ConversationDeleteResponse)
    def delete_conversation_rest(conversation_id: str) -> ConversationDeleteResponse:
        deleted_rows = repo.delete_conversation(conversation_id)
        return ConversationDeleteResponse(
            conversation_id=conversation_id, deleted=deleted_rows > 0, deleted_rows=deleted_rows
        )

    @app.get("/api/traces", response_model=TraceListResponse)
    def list_traces(
        limit: int = Query(default=50, ge=1, le=500), incident_id: str | None = Query(default=None)
    ) -> TraceListResponse:
        traces = [
            TraceSummaryItem.model_validate(t)
            for t in tracer.store.list_traces(limit=limit, incident_id=incident_id)
        ]
        return TraceListResponse(traces=traces, count=len(traces))

    @app.get("/api/traces/{trace_id}")
    def get_trace_detail(trace_id: str) -> dict[str, Any]:
        if (tree := tracer.store.get_trace_tree(trace_id.strip())) is None:
            raise HTTPException(status_code=404, detail=f"Trace {trace_id!r} not found.")
        return tree

    if has_web_ui:
        assets_dir = resolved_web_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web_assets")
        index_html = resolved_web_dist / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            clean = full_path.lstrip("/")
            if clean == "api" or clean.startswith(("api/", "media/")):
                raise HTTPException(status_code=404, detail="Not Found")
            if clean:
                candidate = (resolved_web_dist / clean).resolve()
                if candidate.is_relative_to(resolved_web_dist) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app
