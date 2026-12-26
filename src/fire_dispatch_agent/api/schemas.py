"""Pydantic request and response models for the Fire Dispatch Agent FastAPI server."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    mode: str
    version: str
    db_path: str


class IntakeRequest(BaseModel):
    task_input: dict[str, Any] = Field(
        ...,
        description="A_v2 task_input JSON payload containing case metadata and transcript turns.",
    )
    close: bool = Field(
        default=True,
        description="If true, close the call and generate a verified T001/T005 initial report.",
    )
    call_label: str | None = Field(
        default=None,
        description="Optional human-readable label for the rendered initial report.",
    )


class IntakeResponse(BaseModel):
    incident_id: str
    call_id: str
    run_id: str | None = None
    trace_id: str | None = None
    status: str
    reused_closed: bool = False
    handoff_status: str | None = None
    current_fact_count: int = 0
    unresolved_fact_count: int = 0
    disputed_fact_count: int = 0
    pending_candidate_count: int = 0
    evidence_count: int = 0
    report_template_id: str | None = None
    report_markdown: str | None = None
    review_checks: list[str] = Field(default_factory=list)
    routing: dict[str, Any] | None = None
    role_audit: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Commander natural-language question.")
    incident_id: str | None = Field(
        default=None,
        description="Optional active incident_id bridging upstream intake & downstream sandbox.",
    )
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation ID for multi-turn memory continuity.",
    )
    user_id: str = Field(default="commander", description="Operator/commander identifier.")
    leaf_id: str | None = Field(
        default=None,
        description="Optional session-tree entry_id to branch or continue from.",
    )


class ChatResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    conversation_id: str
    incident_id: str | None = None
    leaf_entry_id: str | None = None
    compaction: dict[str, Any] | None = None
    route_tier: str
    scenario_id: str | None = None
    answer: str
    thinking: str = ""
    result_sets: list[dict[str, Any]] = Field(default_factory=list)
    charts: list[dict[str, Any]] = Field(default_factory=list)
    group_messages: dict[str, Any] | None = None
    upstream_context: dict[str, Any] | None = None
    situation_timeline: dict[str, Any] | None = None
    trace_id: str | None = None


class CompactRequest(BaseModel):
    leaf_id: str | None = Field(
        default=None,
        description="Optional session-tree leaf entry_id to compact (defaults to active_leaf_id).",
    )
    custom_instructions: str | None = Field(
        default=None,
        description="Optional extra focus instructions for compaction summary.",
    )
    force: bool = Field(
        default=True,
        description="Allow compacting even when below automatic token trigger threshold.",
    )


class BranchSwitchRequest(BaseModel):
    leaf_id: str | None = Field(
        default=None,
        description="Target session_entries entry_id to activate as active_leaf_id.",
    )


class ConversationDeleteResponse(BaseModel):
    conversation_id: str
    deleted: bool
    deleted_rows: int
