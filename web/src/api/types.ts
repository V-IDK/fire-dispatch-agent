/** Strictly typed API & SSE contracts mirroring FastAPI Pydantic schemas. */

export interface HealthResponse {
  status: string;
  mode: "offline" | "live" | string;
  version: string;
  db_path: string;
  llm_model: string;
  embeddings_enabled: boolean;
  asr_backend: string;
  trace_enabled: boolean;
  web_ui_built: boolean;
}

export interface IncidentSummary {
  incident_id: string;
  alarm_number: string;
  incident_name: string;
  address: string;
  district: string;
  category_code: string;
  category_name: string;
  alarm_level: number;
  status: string;
  summary: string;
  alarm_time: string;
  commander: string | null;
  lat: number | null;
  lon: number | null;
  upstream_view_count: number;
  initial_report_count: number;
  dispatched_unit_count: number;
  field_update_count: number;
  group_message_count: number;
}

export interface IncidentListResponse {
  incidents: IncidentSummary[];
  count: number;
}

export interface FixtureSummary {
  name: string;
  incident_id: string;
  call_id: string;
  cutoff_id: string;
  turn_count: number;
  preview: string;
}

export interface FixtureListResponse {
  fixtures: FixtureSummary[];
  count: number;
}

export interface TaskTurn {
  turn_id: string;
  turn_index: number;
  source_segment_index: number;
  speaker_id?: string | null;
  role: "caller" | "dispatcher" | "third_party" | "unknown" | string;
  text: string;
  start_time: number | null;
  end_time: number | null;
}

export interface TaskInput {
  schema_version: string;
  object_type: string;
  initial_report_profile?: string | null;
  case: {
    incident_id: string;
    call_id: string;
    text_version: string;
    content_hash: string;
    cutoff_id: string;
    cutoff_turn: number;
    police_number?: string | null;
  };
  turns: TaskTurn[];
  [key: string]: unknown;
}

export interface FixtureDetailResponse {
  name: string;
  task_input: TaskInput;
}

export interface EvidenceItem {
  evidence_id: string;
  turn_id: string;
  turn_index: number;
  quote: string;
  start: number;
  end: number;
  source_kind: string;
  location_status: string;
}

export interface FactItem {
  fact_id?: string;
  temp_id?: string;
  subject_ref?: string;
  relation: string;
  scope?: string | null;
  raw_value?: string;
  proposed_value: unknown;
  unit?: string | null;
  polarity?: string;
  epistemic?: string;
  speech_act?: string;
  source_kind?: string;
  evidence_refs?: string[];
  unresolved_reasons?: string[];
  conflict_refs?: string[];
  observed_turn?: number;
}

export interface PendingCandidate {
  batch_id: string;
  candidate: FactItem;
  decision: string;
  reasons: string[];
  source_evidence: EvidenceItem[];
}

export interface ReportableView {
  schema_version: string;
  state_version: number;
  current_facts: FactItem[];
  unresolved_facts: FactItem[];
  disputed_facts: FactItem[];
  unresolved_conflicts: Array<Record<string, unknown>>;
  subjects: Array<{
    subject_id: string;
    subject_type: string;
    label: string;
    observed_turn?: number;
  }>;
  evidence: EvidenceItem[];
  pending_candidates: PendingCandidate[];
  pending_operations: Array<{
    decision: string;
    reasons: string[];
    operation: Record<string, unknown>;
  }>;
}

export interface IntakeResponse {
  incident_id: string;
  call_id: string;
  run_id: string | null;
  trace_id: string | null;
  status: string;
  reused_closed: boolean;
  handoff_status: string | null;
  current_fact_count: number;
  unresolved_fact_count: number;
  disputed_fact_count: number;
  pending_candidate_count: number;
  evidence_count: number;
  report_template_id: string | null;
  report_markdown: string | null;
  review_checks: string[];
  routing: {
    category_code?: string | null;
    category_name?: string;
    template_id?: string;
    district?: string | null;
    status?: string;
  } | null;
  role_audit: {
    status?: string;
    changed?: boolean;
    groups?: Record<
      string,
      {
        role: string;
        reason: string;
        caller_turn_ids: string[];
        dispatcher_turn_ids: string[];
      }
    >;
  } | null;
  view: ReportableView | null;
  task_input: TaskInput | null;
}

export interface ChartPayload {
  type: "bar" | "line" | "pie";
  title: string;
  categories: string[];
  series: Array<{
    name: string;
    data: number[];
  }>;
}

export interface ResultSetPayload {
  name: string;
  sql_id?: string | null;
  source?: string;
  columns: string[];
  record_count: number;
  truncated: boolean;
  results: Array<Record<string, unknown>>;
}

export interface GroupMediaEntry {
  type: string;
  media_id: string;
  url: string;
  filename?: string;
  sizeBytes?: number;
  durationSeconds?: number;
}

export interface GroupMessageItem {
  message_id: string;
  incident_id: string;
  group_id: string;
  sender_name: string;
  role_name: string;
  message_type: string;
  content: string;
  send_time_ms: number;
  media?: GroupMediaEntry[];
}

export interface TimelineEntry {
  event_id: string;
  timestamp_utc: string | null;
  timestamp_ms: number | null;
  raw_time: unknown;
  source_type: "caller_intake" | "field_update" | "group_message" | string;
  verification_level: "caller_unverified" | "group_live" | "field_confirmed" | string;
  authority_rank: number;
  actor: string;
  summary: string;
  details: Record<string, unknown>;
}

export interface IncidentDossier {
  incident_id: string;
  sandbox_incident: Record<string, unknown> | null;
  dispatched_units: Array<{
    dispatch_id: string;
    station_name: string;
    vehicle_plate: string;
    vehicle_type: string;
    personnel_count: number;
    commander: string | null;
    dispatched_at: string | null;
    arrived_at: string | null;
    unit_status: string;
  }>;
  field_updates: Array<{
    update_id: string;
    reported_at: string;
    reporter_name: string;
    reporter_unit: string;
    update_type: string;
    trapped_count: number | null;
    rescued_count: number | null;
    evacuated_count: number | null;
    civilian_injured_count: number | null;
    civilian_dead_count: number | null;
    team_injured_count: number | null;
    team_dead_count: number | null;
    fire_status: string | null;
    burning_material: string | null;
    burning_area_sqm: number | null;
    notes: string;
  }>;
  group_messages: {
    status: string;
    message_count: number;
    media_count: number;
    messages: GroupMessageItem[];
  };
  upstream_view: ReportableView | null;
  upstream_views_count: number;
  initial_report: {
    report_id: string;
    call_id: string;
    template_id: string;
    category_code: string | null;
    category_name: string;
    district: string | null;
    handoff_status: string;
    markdown: string;
    review_checks: string[];
    created_at: string;
  } | null;
  initial_reports_count: number;
  situation_timeline: {
    has_on_site_feedback: boolean;
    source_counts: {
      caller_intake: number;
      field_update: number;
      group_message: number;
      initial_reports: number;
    };
    latest_overall: TimelineEntry | null;
    timeline: TimelineEntry[];
  };
}

export interface ConversationItem {
  conversation_id: string;
  user_id: string | null;
  title: string;
  incident_id: string | null;
  active_leaf_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  conversations: ConversationItem[];
  count: number;
}

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
  thinking?: string | null;
  tableDataList?: ResultSetPayload[];
  chartList?: ChartPayload[];
  incident_id?: string | null;
  entry_id?: string;
  turn_id?: string;
  createdAt?: string;
  route_tier?: string;
  scenario_id?: string | null;
  trace_id?: string | null;
}

export interface ConversationMessagesResponse {
  conversation_id: string;
  messages: ChatHistoryMessage[];
  count: number;
}

export interface SessionEntryNode {
  entry_id: string;
  conversation_id: string;
  parent_id: string | null;
  entry_type: "message" | "compaction" | string;
  role: string | null;
  turn_id: string | null;
  incident_id: string | null;
  content: string;
  payload: Record<string, unknown>;
  token_estimate: number;
  created_at: string;
}

export interface SessionTreeResponse {
  conversation_id: string;
  exists: boolean;
  incident_id: string | null;
  active_leaf_id: string | null;
  entry_count: number;
  compaction_count: number;
  roots: string[];
  leaves: string[];
  active_path_entry_ids: string[];
  children_by_parent: Record<string, string[]>;
  compactions: Array<{
    entry_id: string;
    parent_id: string | null;
    first_kept_entry_id: string | null;
    compacted_entry_ids: string[];
    tokens_before: number | null;
    tokens_after: number | null;
    trigger: string | null;
    created_at: string;
  }>;
  entries: SessionEntryNode[];
  projected_context?: {
    leaf_entry_id: string | null;
    latest_compaction_id: string | null;
    tail_entry_ids: string[];
    included_entry_ids: string[];
    omitted_entry_ids: string[];
    message_count: number;
    estimated_tokens: number;
  };
}

export interface CompactResponse {
  compacted: boolean;
  reason?: string;
  compaction_entry_id?: string;
  compacted_count?: number;
  tokens_before?: number;
  tokens_after?: number;
  mode?: string;
  active_leaf_id?: string | null;
}

export interface ChatCompleteEventData {
  trace_id: string | null;
  conversation_id: string;
  incident_id: string | null;
  leaf_entry_id: string | null;
  compaction: CompactResponse | null;
  route_tier: string;
  scenario_id: string | null;
  answer: string;
  thinking: string;
  result_sets: ResultSetPayload[];
  charts: ChartPayload[];
  progress: number;
}

export interface TraceSummaryItem {
  trace_id: string;
  root_name: string;
  incident_id: string | null;
  start_time: string;
  end_time: string;
  duration_ms: number;
  status: string;
  span_count: number;
  llm_call_count: number;
  tool_call_count: number;
  retrieval_count: number;
  error_count: number;
  input_tokens: number;
  output_tokens: number;
  reasoning_tokens: number;
  total_tokens: number;
}

export interface TraceListResponse {
  traces: TraceSummaryItem[];
  count: number;
}

export interface SpanNode {
  trace_id: string;
  span_id: string;
  parent_span_id: string | null;
  name: string;
  kind: string;
  start_time: string;
  end_time: string;
  duration_ms: number;
  status: string;
  error_type: string | null;
  error_message: string | null;
  attributes: Record<string, unknown>;
  events: Array<{
    name: string;
    timestamp: string;
    attributes: Record<string, unknown>;
  }>;
  children: SpanNode[];
}

export interface TraceDetailResponse {
  trace_id: string;
  summary: TraceSummaryItem;
  roots: SpanNode[];
}
