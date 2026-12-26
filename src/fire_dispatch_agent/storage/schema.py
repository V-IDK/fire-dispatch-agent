"""Unified SQLite schema for Fire Dispatch Agent (`storage/` shared data hub).

Bridges upstream call intake/admission/reporting and downstream command Q&A
through the shared `incident_id` primary key.
"""

from __future__ import annotations

UNIFIED_SCHEMA_DDL = """
-- =========================================================================
-- 1. Upstream Intake, Append-Only Event Ledger, Reportable Views & Reports
-- =========================================================================

CREATE TABLE IF NOT EXISTS admission_events (
    incident_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    event_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (call_id, batch_id, sequence)
);

CREATE INDEX IF NOT EXISTS idx_admission_events_incident
    ON admission_events (incident_id, call_id, sequence);

CREATE TRIGGER IF NOT EXISTS trg_admission_events_no_update
BEFORE UPDATE ON admission_events
BEGIN
    SELECT RAISE(ABORT, 'admission_events is strictly append-only: UPDATE forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_admission_events_no_delete
BEFORE DELETE ON admission_events
BEGIN
    SELECT RAISE(ABORT, 'admission_events is strictly append-only: DELETE forbidden');
END;

CREATE TABLE IF NOT EXISTS admission_batches (
    incident_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    batch_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (call_id, batch_id)
);

CREATE INDEX IF NOT EXISTS idx_admission_batches_incident
    ON admission_batches (incident_id, call_id);

CREATE TABLE IF NOT EXISTS incident_views (
    incident_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    view_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    PRIMARY KEY (incident_id, call_id)
);

CREATE TABLE IF NOT EXISTS incident_reports (
    report_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    template_id TEXT NOT NULL,
    category_code TEXT,
    category_name TEXT NOT NULL,
    district TEXT,
    handoff_status TEXT NOT NULL DEFAULT 'ready_for_report',
    markdown TEXT NOT NULL,
    fact_plan_json TEXT NOT NULL,
    review_checks_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_incident_reports_incident
    ON incident_reports (incident_id, created_at);

CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
    call_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    checkpoint_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- =========================================================================
-- 2. Downstream Command Sandbox (100% Synthetic Firefighting Data)
-- =========================================================================

CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY,
    alarm_number TEXT NOT NULL,
    incident_name TEXT NOT NULL,
    address TEXT NOT NULL,
    district TEXT NOT NULL,
    category_code TEXT NOT NULL,
    category_name TEXT NOT NULL,
    alarm_level INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    alarm_time TEXT NOT NULL,
    dispatch_time TEXT,
    arrival_time TEXT,
    controlled_time TEXT,
    extinguished_time TEXT,
    commander TEXT,
    lat REAL,
    lon REAL,
    key_unit_id TEXT
);

CREATE TABLE IF NOT EXISTS dispatched_units (
    dispatch_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    station_id TEXT NOT NULL,
    station_name TEXT NOT NULL,
    vehicle_plate TEXT NOT NULL,
    vehicle_type TEXT NOT NULL,
    personnel_count INTEGER NOT NULL DEFAULT 0,
    commander TEXT,
    contact_phone TEXT,
    dispatched_at TEXT,
    arrived_at TEXT,
    returned_at TEXT,
    unit_status TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dispatched_units_incident
    ON dispatched_units (incident_id);

CREATE TABLE IF NOT EXISTS field_updates (
    update_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    reported_at TEXT NOT NULL,
    reporter_name TEXT NOT NULL,
    reporter_unit TEXT NOT NULL,
    update_type TEXT NOT NULL,
    trapped_count INTEGER,
    rescued_count INTEGER,
    evacuated_count INTEGER,
    civilian_injured_count INTEGER,
    civilian_dead_count INTEGER,
    team_injured_count INTEGER,
    team_dead_count INTEGER,
    fire_status TEXT,
    burning_material TEXT,
    burning_area_sqm REAL,
    notes TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_field_updates_incident
    ON field_updates (incident_id, reported_at);

CREATE TABLE IF NOT EXISTS fire_stations (
    station_id TEXT PRIMARY KEY,
    station_name TEXT NOT NULL,
    district TEXT NOT NULL,
    station_type TEXT NOT NULL,
    address TEXT NOT NULL,
    authorized_personnel INTEGER NOT NULL,
    on_duty_personnel INTEGER NOT NULL,
    available_vehicles INTEGER NOT NULL,
    maintenance_vehicles INTEGER NOT NULL DEFAULT 0,
    aerial_trucks INTEGER NOT NULL DEFAULT 0,
    foam_trucks INTEGER NOT NULL DEFAULT 0,
    high_flow_water_trucks INTEGER NOT NULL DEFAULT 0,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS hydrants (
    hydrant_id TEXT PRIMARY KEY,
    hydrant_code TEXT NOT NULL,
    district TEXT NOT NULL,
    address TEXT NOT NULL,
    hydrant_type TEXT NOT NULL,
    pressure_mpa REAL NOT NULL,
    status TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS key_units (
    unit_id TEXT PRIMARY KEY,
    unit_name TEXT NOT NULL,
    district TEXT NOT NULL,
    unit_category TEXT NOT NULL,
    address TEXT NOT NULL,
    hazard_level TEXT NOT NULL,
    building_floors INTEGER,
    fire_safety_contact TEXT,
    last_drill_date TEXT,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fire_stats (
    stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_date TEXT NOT NULL,
    year INTEGER NOT NULL,
    month INTEGER NOT NULL,
    hour_of_day INTEGER NOT NULL,
    district TEXT NOT NULL,
    category_code TEXT NOT NULL,
    category_name TEXT NOT NULL,
    venue_type TEXT NOT NULL,
    incident_count INTEGER NOT NULL DEFAULT 1,
    direct_loss_wanyuan REAL NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_fire_stats_date_cat
    ON fire_stats (incident_date, category_code, district);

-- =========================================================================
-- 3. Incident Group-Chat Messages (Unretracted + Media Metadata)
-- =========================================================================

CREATE TABLE IF NOT EXISTS group_messages (
    message_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    sender_name TEXT NOT NULL,
    role_name TEXT NOT NULL,
    message_type TEXT NOT NULL DEFAULT 'text',
    content TEXT NOT NULL,
    send_time_ms INTEGER NOT NULL,
    is_withdraw INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_group_messages_incident
    ON group_messages (incident_id, is_withdraw, send_time_ms);

-- =========================================================================
-- 4. Multi-Turn Command Q&A Conversations & Append-Only Session Tree
-- =========================================================================

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT,
    title TEXT NOT NULL,
    incident_id TEXT,
    active_leaf_id TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    turn_id TEXT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    thinking TEXT,
    result_sets_json TEXT,
    charts_json TEXT,
    incident_id TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_conv
    ON chat_messages (conversation_id, id);

CREATE TABLE IF NOT EXISTS session_entries (
    entry_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    parent_id TEXT,
    entry_type TEXT NOT NULL,
    role TEXT,
    turn_id TEXT,
    incident_id TEXT,
    content TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    token_estimate INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_session_entries_conv_parent
    ON session_entries (conversation_id, parent_id);

CREATE INDEX IF NOT EXISTS idx_session_entries_conv_type
    ON session_entries (conversation_id, entry_type);

CREATE TRIGGER IF NOT EXISTS trg_session_entries_no_update
BEFORE UPDATE ON session_entries
BEGIN
    SELECT RAISE(ABORT, 'session_entries is append-only: UPDATE forbidden');
END;
"""
