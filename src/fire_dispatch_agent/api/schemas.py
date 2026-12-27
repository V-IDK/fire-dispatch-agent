"""Pydantic request and response models for the Fire Dispatch Agent FastAPI server."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    mode: str
    version: str
    db_path: str
    llm_model: str = ""
    embeddings_enabled: bool = False
    asr_backend: str = "none"
    trace_enabled: bool = True
    web_ui_built: bool = False


class IncidentSummary(BaseModel):
    incident_id: str
    alarm_number: str
    incident_name: str
    address: str
    district: str
    category_code: str
    category_name: str
    alarm_level: int = 1
    status: str
    summary: str = ""
    alarm_time: str
    commander: str | None = None
    lat: float | None = None
    lon: float | None = None
    upstream_view_count: int = 0
    initial_report_count: int = 0
    dispatched_unit_count: int = 0
    field_update_count: int = 0
    group_message_count: int = 0


class IncidentListResponse(BaseModel):
    incidents: list[IncidentSummary] = Field(default_factory=list)
    count: int = 0


class FixtureSummary(BaseModel):
    name: str
    incident_id: str
    call_id: str
    cutoff_id: str
    turn_count: int
    preview: str = ""


class FixtureListResponse(BaseModel):
    fixtures: list[FixtureSummary] = Field(default_factory=list)
    count: int = 0


class FixtureDetailResponse(BaseModel):
    name: str
    task_input: dict[str, Any]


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
    view: dict[str, Any] | None = None
    task_input: dict[str, Any] | None = None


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


class ConversationItem(BaseModel):
    conversation_id: str
    user_id: str | None = None
    title: str
    incident_id: str | None = None
    active_leaf_id: str | None = None
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    conversations: list[ConversationItem] = Field(default_factory=list)
    count: int = 0


class ConversationMessagesResponse(BaseModel):
    conversation_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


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


class TraceSummaryItem(BaseModel):
    trace_id: str
    root_name: str
    incident_id: str | None = None
    start_time: str
    end_time: str
    duration_ms: float
    status: str
    span_count: int
    llm_call_count: int
    tool_call_count: int
    retrieval_count: int
    error_count: int
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int


class TraceListResponse(BaseModel):
    traces: list[TraceSummaryItem] = Field(default_factory=list)
    count: int = 0
