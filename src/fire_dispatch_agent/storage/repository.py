"""Typed repository layer bridging upstream intake/admission and downstream command Q&A."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from copy import deepcopy
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fire_dispatch_agent.json_utils import canonical_hash, json_dumps_canonical
from fire_dispatch_agent.storage.db import get_connection, init_database

DEFAULT_LOCAL_TZ = timezone(timedelta(hours=8))
UPSTREAM_INCIDENT_STATUS = "已接警待到场"
_PLACEHOLDER_VALUES = frozenset({"", "待核", "待核实", "未取得", "00000", "接警待核警情"})
_UNSET: Any = object()
VALID_SESSION_ENTRY_TYPES = frozenset({"message", "compaction", "branch_summary"})


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_timestamp(
    raw: Any,
    *,
    default_tz: timezone = DEFAULT_LOCAL_TZ,
) -> tuple[str | None, int | None]:
    """Normalize ISO-8601 strings, naive local timestamps, or epoch ms/s to (UTC ISO, epoch_ms)."""
    if raw is None or isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        try:
            ms = int(raw) if abs(raw) >= 1_000_000_000_000 else int(raw * 1000)
            dt = datetime.fromtimestamp(ms / 1000.0, tz=UTC)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), ms
        except (ValueError, OverflowError, OSError):
            return None, None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        if text.isdigit():
            return normalize_timestamp(int(text), default_tz=default_tz)
        iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            dt = datetime.fromisoformat(iso_candidate)
        except ValueError:
            return None, None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        dt_utc = dt.astimezone(UTC)
        ms = int(dt_utc.timestamp() * 1000)
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), ms
    return None, None


def _is_placeholder(value: Any) -> bool:
    return value is None or str(value).strip() in _PLACEHOLDER_VALUES


def _first_fact_value(
    view: dict[str, Any] | None,
    relations: tuple[str, ...],
) -> tuple[Any, bool]:
    """Return `(proposed_value, is_uncertain)` for the first matching relation in a view."""
    if not isinstance(view, dict):
        return None, False
    for bucket, uncertain in (("current_facts", False), ("unresolved_facts", True)):
        for rel in relations:
            for fact in view.get(bucket) or []:
                if fact.get("relation") == rel and fact.get("proposed_value") not in (None, ""):
                    is_unc = uncertain or fact.get("epistemic") in {"estimated", "uncertain"}
                    return fact.get("proposed_value"), is_unc
    return None, False


def _summarize_upstream_view(
    view: dict[str, Any],
    *,
    call_id: str,
    report_meta: dict[str, Any] | None = None,
) -> str:
    """Build a concise, anti-hallucination grounded summary for a single upstream call view."""
    parts: list[str] = []
    addr, addr_unc = _first_fact_value(view, ("incident_address", "initial.location"))
    floor, floor_unc = _first_fact_value(view, ("incident_floor",))
    incident_desc, inc_unc = _first_fact_value(
        view, ("initial.incident", "observed_phenomenon", "event_type")
    )
    trapped, trapped_unc = _first_fact_value(view, ("trapped_count", "initial.trapped_count"))

    if addr:
        loc_str = str(addr)
        if floor is not None and f"{floor}楼" not in loc_str and f"{floor}层" not in loc_str:
            loc_str += f"（{floor}楼{'待核' if floor_unc else ''}）"
        if addr_unc:
            loc_str += "（待核）"
        parts.append(f"地点：{loc_str}")
    if incident_desc:
        parts.append(f"反映情况：{incident_desc}{'（待核）' if inc_unc else ''}")
    if type(trapped) is int:
        parts.append(f"提及被困：{trapped}人{'（待核）' if trapped_unc else ''}")
    if report_meta and report_meta.get("category_name"):
        parts.append(f"初报分类：{report_meta['category_name']}({report_meta['template_id']})")

    if not parts:
        caller_quotes = [
            str(ev.get("quote") or "").strip()
            for ev in view.get("evidence") or []
            if ev.get("source_kind") == "caller"
            and ev.get("quote")
            and ev.get("location_status") == "located"
        ]
        if caller_quotes:
            parts.append("报警人原话：" + " / ".join(f"「{q}」" for q in caller_quotes[:2]))
        else:
            parts.append(f"已登记通话 {call_id} 准入视图（具体要素待核实）")
    return "；".join(parts)


def _summarize_field_update(row: dict[str, Any]) -> str:
    """Build a concise grounded summary for a formal `field_updates` row (null != 0)."""
    parts: list[str] = []
    if row.get("fire_status"):
        parts.append(f"态势：{row['fire_status']}")
    trapped = row.get("trapped_count")
    parts.append("核实被困：待核实" if trapped is None else f"核实被困：{trapped}人")
    if row.get("rescued_count") is not None:
        parts.append(f"救出：{row['rescued_count']}人")
    if row.get("evacuated_count") is not None:
        parts.append(f"疏散：{row['evacuated_count']}人")
    if row.get("notes"):
        parts.append(f"说明：{row['notes']}")
    return "；".join(parts)


def _registry_put(registry: dict[str, dict[str, Any]], record: dict[str, Any], key: str) -> None:
    identifier = record[key]
    if identifier in registry and registry[identifier] != record:
        from fire_dispatch_agent.admission.errors import AdmissionError

        raise AdmissionError(
            f"Replay detected conflicting definition for {key}={identifier}",
            code="replay_conflict",
        )
    registry[identifier] = deepcopy(record)


class StorageRepository:
    """Unified SQLite repository keyed by `incident_id` and `call_id`."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = init_database(db_path)

    # ------------------------------------------------------------------
    # Upstream Append-Only Admission Ledger & Replay
    # ------------------------------------------------------------------

    def commit_admission_batch(
        self,
        *,
        incident_id: str,
        call_id: str,
        batch_id: str,
        request_hash: str,
        state: dict[str, Any],
        execution: dict[str, Any],
    ) -> dict[str, Any]:
        """Append batch & events transactionally, then replay and verify exact hash equality."""
        batch_record = {
            "case_ref": state["case_ref"],
            "knowledge_history": state["knowledge_history"],
            "proposal_issues": state["proposal_issues"],
            "pending_candidates": state["pending_candidates"],
            "pending_operations": state["pending_operations"],
            "execution": execution,
        }
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT request_hash FROM admission_batches WHERE call_id = ? AND batch_id = ?",
                (call_id, batch_id),
            ).fetchone()
            if row is not None and row[0] != request_hash:
                from fire_dispatch_agent.admission.errors import StateConflictError

                raise StateConflictError(
                    f"Batch {batch_id} for call {call_id} already committed with different content",
                    code="batch_conflict",
                )
            if row is None:
                now = _utc_now()
                conn.execute(
                    """
                    INSERT INTO admission_batches
                        (incident_id, call_id, batch_id, request_hash, batch_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        incident_id,
                        call_id,
                        batch_id,
                        request_hash,
                        json_dumps_canonical(batch_record),
                        now,
                    ),
                )
                for event in state["events"]:
                    conn.execute(
                        """
                        INSERT INTO admission_events
                            (incident_id, call_id, batch_id, sequence, event_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            incident_id,
                            call_id,
                            batch_id,
                            event["sequence"],
                            json_dumps_canonical(event),
                            now,
                        ),
                    )
            conn.commit()
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

        replayed = self.replay_state(call_id, batch_id=batch_id)
        if canonical_hash(replayed) != canonical_hash(state):
            from fire_dispatch_agent.admission.errors import AdmissionError

            raise AdmissionError(
                "Post-commit event replay state hash differs from in-memory execution state",
                code="replay_mismatch",
            )
        return replayed

    def get_batch_state_version(self, call_id: str, batch_id: str) -> int:
        """Return the 1-based ordinal `state_version` for `(call_id, batch_id)`.

        Idempotent repeats of an existing `(call_id, batch_id)` receive its original ordinal
        position; new batches receive `existing_count + 1` so multi-segment calls progress
        cleanly (`1 -> 2 -> 3 ...`) while preserving replay hash equality.
        """
        with get_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT rowid FROM admission_batches WHERE call_id = ? AND batch_id = ?",
                (call_id, batch_id),
            ).fetchone()
            if existing is not None:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM admission_batches
                    WHERE call_id = ? AND rowid <= ?
                    """,
                    (call_id, existing["rowid"]),
                ).fetchone()
                return max(1, int(row["cnt"])) if row is not None else 1
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM admission_batches WHERE call_id = ?",
                (call_id,),
            ).fetchone()
            return (int(row["cnt"]) if row is not None else 0) + 1

    def replay_state(self, call_id: str, *, batch_id: str | None = None) -> dict[str, Any]:
        """Reconstruct admission state solely from the append-only SQLite event log.

        When `batch_id` is given (e.g. a whole-prefix rerun), replays that batch's
        append-only event stream while preserving all prior batches immutably.
        """
        from fire_dispatch_agent.admission.errors import AdmissionError

        with get_connection(self.db_path) as conn:
            if batch_id is not None:
                batch_rows = conn.execute(
                    """
                    SELECT rowid, batch_id, batch_json FROM admission_batches
                    WHERE call_id = ? AND batch_id = ?
                    ORDER BY rowid
                    """,
                    (call_id, batch_id),
                ).fetchall()
            else:
                batch_rows = conn.execute(
                    """
                    SELECT rowid, batch_id, batch_json FROM admission_batches
                    WHERE call_id = ?
                    ORDER BY rowid DESC
                    LIMIT 1
                    """,
                    (call_id,),
                ).fetchall()
            if not batch_rows:
                raise AdmissionError(
                    f"No admission batches found for call_id={call_id}",
                    code="call_not_found",
                )
            selected_batch_ids = [row["batch_id"] for row in batch_rows]
            last_rowid = batch_rows[-1]["rowid"]
            version_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM admission_batches WHERE call_id = ? AND rowid <= ?",
                (call_id, last_rowid),
            ).fetchone()
            state_version = (
                max(1, int(version_row["cnt"])) if version_row is not None else len(batch_rows)
            )
            placeholders = ",".join("?" for _ in selected_batch_ids)
            event_rows = conn.execute(
                f"""
                SELECT event_json FROM admission_events
                WHERE call_id = ? AND batch_id IN ({placeholders})
                ORDER BY rowid
                """,
                (call_id, *selected_batch_ids),
            ).fetchall()

        case_ref: dict[str, Any] | None = None
        knowledge_history: list[dict[str, Any]] = []
        proposal_issues: list[dict[str, Any]] = []
        pending_candidates: list[dict[str, Any]] = []
        pending_operations: list[dict[str, Any]] = []
        for row in batch_rows:
            batch = json.loads(row["batch_json"])
            case_ref = batch["case_ref"]
            knowledge_history = batch["knowledge_history"]
            proposal_issues.extend(batch["proposal_issues"])
            pending_candidates.extend(batch["pending_candidates"])
            pending_operations.extend(batch["pending_operations"])

        facts: dict[str, dict[str, Any]] = {}
        relations: list[dict[str, Any]] = []
        operations: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        subjects: dict[str, dict[str, Any]] = {}
        evidence: dict[str, dict[str, Any]] = {}

        for row in event_rows:
            event = json.loads(row["event_json"])
            for record in event.get("subjects", []):
                _registry_put(subjects, record, "subject_id")
            for record in event.get("evidence", []):
                _registry_put(evidence, record, "evidence_id")
            for fact in event.get("facts_added", []):
                if fact["fact_id"] in facts:
                    raise AdmissionError(
                        f"Replay encountered duplicate fact_id={fact['fact_id']}",
                        code="replay_duplicate_fact",
                    )
                facts[fact["fact_id"]] = deepcopy(fact)
            for change in event.get("fact_changes", []):
                if change["fact_id"] not in facts:
                    raise AdmissionError(
                        f"Replay fact change references unknown fact_id={change['fact_id']}",
                        code="replay_unknown_fact",
                    )
                facts[change["fact_id"]].update(deepcopy(change["changes"]))
            for relation in event.get("relations_added", []):
                relations.append(deepcopy(relation))
            operations.append(deepcopy(event["operation"]))
            events.append(event)

        relation_registry: list[dict[str, Any]] = []
        seen_relations: set[str] = set()
        for fact in facts.values():
            relation_id = fact.get("relation_id")
            if relation_id and relation_id not in seen_relations:
                seen_relations.add(relation_id)
                relation_registry.append(
                    {
                        "relation_id": relation_id,
                        "relation": fact.get("relation"),
                        "registration_status": "literal_unmapped",
                    }
                )

        return {
            "schema_version": "admission_state.1",
            "case_ref": case_ref,
            "state_version": state_version,
            "subjects": list(subjects.values()),
            "evidence": list(evidence.values()),
            "facts": list(facts.values()),
            "relations": relations,
            "operations": operations,
            "events": events,
            "relation_registry": relation_registry,
            "pending_candidates": pending_candidates,
            "pending_operations": pending_operations,
            "knowledge_history": knowledge_history,
            "proposal_issues": proposal_issues,
        }

    # ------------------------------------------------------------------
    # Reportable Views, Initial Reports & Pipeline Checkpoints
    # ------------------------------------------------------------------

    def save_incident_view(
        self,
        *,
        incident_id: str,
        call_id: str,
        state_version: int,
        view: dict[str, Any],
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO incident_views
                    (incident_id, call_id, state_version, view_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(incident_id, call_id) DO UPDATE SET
                    state_version = excluded.state_version,
                    view_json = excluded.view_json,
                    updated_at = excluded.updated_at
                """,
                (incident_id, call_id, state_version, json_dumps_canonical(view), _utc_now()),
            )
            conn.commit()

    def get_incident_views(
        self,
        incident_id: str,
        *,
        call_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            if call_id is not None:
                rows = conn.execute(
                    """
                    SELECT incident_id, call_id, state_version, view_json, updated_at
                    FROM incident_views
                    WHERE incident_id = ? AND call_id = ?
                    ORDER BY updated_at DESC, rowid DESC
                    """,
                    (incident_id, call_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT incident_id, call_id, state_version, view_json, updated_at
                    FROM incident_views
                    WHERE incident_id = ?
                    ORDER BY updated_at DESC, rowid DESC
                    """,
                    (incident_id,),
                ).fetchall()
        return [
            {
                "incident_id": row["incident_id"],
                "call_id": row["call_id"],
                "state_version": row["state_version"],
                "view": json.loads(row["view_json"]),
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def save_incident_report(
        self,
        *,
        report_id: str,
        incident_id: str,
        call_id: str,
        template_id: str,
        category_code: str | None,
        category_name: str,
        district: str | None,
        handoff_status: str,
        markdown: str,
        fact_plan: dict[str, Any],
        review_checks: list[str],
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO incident_reports (
                    report_id, incident_id, call_id, template_id, category_code,
                    category_name, district, handoff_status, markdown,
                    fact_plan_json, review_checks_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    incident_id,
                    call_id,
                    template_id,
                    category_code,
                    category_name,
                    district,
                    handoff_status,
                    markdown,
                    json_dumps_canonical(fact_plan),
                    json_dumps_canonical(review_checks),
                    _utc_now(),
                ),
            )
            conn.commit()

    def get_incident_reports(
        self,
        incident_id: str,
        *,
        call_id: str | None = None,
    ) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            if call_id is not None:
                rows = conn.execute(
                    """
                    SELECT report_id, incident_id, call_id, template_id, category_code,
                           category_name, district, handoff_status, markdown,
                           fact_plan_json, review_checks_json, created_at
                    FROM incident_reports
                    WHERE incident_id = ? AND call_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    """,
                    (incident_id, call_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT report_id, incident_id, call_id, template_id, category_code,
                           category_name, district, handoff_status, markdown,
                           fact_plan_json, review_checks_json, created_at
                    FROM incident_reports
                    WHERE incident_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    """,
                    (incident_id,),
                ).fetchall()
        return [
            {
                "report_id": row["report_id"],
                "incident_id": row["incident_id"],
                "call_id": row["call_id"],
                "template_id": row["template_id"],
                "category_code": row["category_code"],
                "category_name": row["category_name"],
                "district": row["district"],
                "handoff_status": row["handoff_status"],
                "markdown": row["markdown"],
                "fact_plan": json.loads(row["fact_plan_json"]),
                "review_checks": json.loads(row["review_checks_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Upstream -> Downstream `incidents` Projection & Unified Timeline
    # ------------------------------------------------------------------

    def get_incident_record(self, incident_id: str) -> dict[str, Any] | None:
        """Fetch the `incidents` master table row for `incident_id`, if present."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_field_updates(self, incident_id: str) -> list[dict[str, Any]]:
        """Fetch all formal responder `field_updates` rows for `incident_id`."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT update_id, incident_id, reported_at, reporter_name, reporter_unit,
                       update_type, trapped_count, rescued_count, evacuated_count,
                       civilian_injured_count, civilian_dead_count,
                       team_injured_count, team_dead_count,
                       fire_status, burning_material, burning_area_sqm, notes
                FROM field_updates
                WHERE incident_id = ?
                ORDER BY reported_at ASC, rowid ASC
                """,
                (incident_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert_incident_from_upstream(
        self,
        *,
        incident_id: str,
        call_id: str,
        view: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
        alarm_time: str | None = None,
    ) -> dict[str, Any]:
        """Project a new upstream call/report skeleton into `incidents` without clobbering dispatch.

        - Inserts a new row with status `'已接警待到场'` when `incident_id` is absent from
          `incidents` so brand-new calls are immediately queryable by downstream SQL.
        - Preserves pre-existing dispatched/sandbox rows (`status != '已接警待到场'`) and never
          overwrites dispatch fields (`commander`, `lat`, `lon`, `dispatch_time`, `arrival_time`).
        - Enriches placeholder fields on upstream-created skeleton rows as richer views or verified
          reports arrive (strictly respecting district containment & smoke != confirmed fire).
        """
        case_ref: dict[str, Any] = {}
        if isinstance(view, dict) and isinstance(view.get("case_ref"), dict):
            case_ref = view["case_ref"]
        elif isinstance(report, dict) and isinstance(report.get("fact_plan"), dict):
            case_ref = report["fact_plan"].get("case_ref") or {}

        routing: dict[str, Any] = {}
        if isinstance(report, dict):
            if isinstance(report.get("routing"), dict):
                routing = report["routing"]
            elif isinstance(report.get("fact_plan"), dict) and isinstance(
                report["fact_plan"].get("routing"), dict
            ):
                routing = report["fact_plan"]["routing"]

        alarm_number = str(case_ref.get("police_number") or "").strip() or incident_id

        raw_addr, _ = _first_fact_value(view, ("incident_address", "initial.location"))
        address = str(raw_addr).strip() if raw_addr else "待核实"

        # District MUST only come from verified report routing (district-in-address checked).
        verified_district = routing.get("district") or (
            report.get("district") if isinstance(report, dict) else None
        )
        district = str(verified_district).strip() if verified_district else "待核"

        # Category preserves anti-hallucination red lines (smoke -> 疑似火情, never confirmed fire).
        verified_cat_code = routing.get("category_code") or (
            report.get("category_code") if isinstance(report, dict) else None
        )
        verified_cat_name = routing.get("category_name") or (
            report.get("category_name") if isinstance(report, dict) else None
        )
        if verified_cat_code:
            category_code = str(verified_cat_code).strip()
            category_name = str(verified_cat_name or "待核").strip()
        else:
            ev_type, ev_unc = _first_fact_value(view, ("event_type",))
            category_code = "00000"
            category_name = str(ev_type).strip() if (ev_type and not ev_unc) else "待核"

        incident_desc, _ = _first_fact_value(
            view, ("initial.incident", "observed_phenomenon", "event_type")
        )
        if not _is_placeholder(address):
            title_core = address[:26]
            if incident_desc:
                incident_name = f"{title_core}{str(incident_desc).strip()[:20]}"
            elif not _is_placeholder(category_name):
                incident_name = f"{title_core}{category_name}"
            else:
                incident_name = f"{title_core}接报警情"
        elif not _is_placeholder(district) and not _is_placeholder(category_name):
            incident_name = f"{district}{category_name}"
        else:
            incident_name = "接警待核警情"

        summary_core = (
            _summarize_upstream_view(view, call_id=call_id, report_meta=routing or report)
            if isinstance(view, dict)
            else f"上游初报已生成（{category_name}）"
        )
        summary = f"[上游接警:{call_id}] {summary_core}"
        effective_alarm_time = (alarm_time or "").strip() or _utc_now()

        with get_connection(self.db_path) as conn:
            existing_row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
            if existing_row is None:
                conn.execute(
                    """
                    INSERT INTO incidents (
                        incident_id, alarm_number, incident_name, address, district,
                        category_code, category_name, alarm_level, status, summary,
                        alarm_time
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        incident_id,
                        alarm_number,
                        incident_name,
                        address,
                        district,
                        category_code,
                        category_name,
                        1,
                        UPSTREAM_INCIDENT_STATUS,
                        summary,
                        effective_alarm_time,
                    ),
                )
                conn.commit()
                return {"action": "inserted", "incident_id": incident_id}

            existing = dict(existing_row)
            if existing.get("status") != UPSTREAM_INCIDENT_STATUS:
                # Preserve pre-existing dispatched/sandbox rows; only fill placeholder columns.
                updates: dict[str, Any] = {}
                for col, candidate in (
                    ("address", address),
                    ("district", district),
                    ("category_code", category_code),
                    ("category_name", category_name),
                    ("incident_name", incident_name),
                    ("summary", summary),
                ):
                    if _is_placeholder(existing.get(col)) and not _is_placeholder(candidate):
                        updates[col] = candidate
                if updates:
                    set_clause = ", ".join(f"{col} = ?" for col in updates)
                    conn.execute(
                        f"UPDATE incidents SET {set_clause} WHERE incident_id = ?",
                        (*updates.values(), incident_id),
                    )
                    conn.commit()
                    return {"action": "enriched_existing", "incident_id": incident_id}
                return {"action": "preserved", "incident_id": incident_id}

            # Upstream-created skeleton row: safely enrich with newer verified fields.
            is_default_alarm = existing.get("alarm_number") in {"", incident_id}
            new_alarm_number = (
                alarm_number
                if (is_default_alarm and alarm_number != incident_id)
                else existing["alarm_number"]
            )
            new_address = address if not _is_placeholder(address) else existing["address"]
            new_district = district if not _is_placeholder(district) else existing["district"]
            new_cat_code = (
                category_code if not _is_placeholder(category_code) else existing["category_code"]
            )
            new_cat_name = (
                category_name if not _is_placeholder(category_name) else existing["category_name"]
            )
            new_name = (
                incident_name if not _is_placeholder(incident_name) else existing["incident_name"]
            )
            new_summary = summary if summary else existing["summary"]

            conn.execute(
                """
                UPDATE incidents
                SET alarm_number = ?,
                    incident_name = ?,
                    address = ?,
                    district = ?,
                    category_code = ?,
                    category_name = ?,
                    summary = ?
                WHERE incident_id = ?
                """,
                (
                    new_alarm_number,
                    new_name,
                    new_address,
                    new_district,
                    new_cat_code,
                    new_cat_name,
                    new_summary,
                    incident_id,
                ),
            )
            conn.commit()
            return {"action": "updated", "incident_id": incident_id}

    def build_incident_timeline(
        self,
        incident_id: str,
        *,
        max_group_messages: int = 200,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Fuse all calls (`incident_views`), formal `field_updates`, and unretracted group chat.

        Returns a chronologically ordered UTC timeline with explicit source types and verification
        levels (`caller_unverified` < `group_live` < `field_confirmed`).
        """
        incident_row = self.get_incident_record(incident_id)
        views = self.get_incident_views(incident_id)
        reports = self.get_incident_reports(incident_id)
        field_updates = self.list_field_updates(incident_id)
        group_res = self.query_group_messages(
            incident_id,
            max_messages=max_group_messages,
            now_ms=now_ms,
        )

        reports_by_call: dict[str, dict[str, Any]] = {}
        for rpt in reports:
            reports_by_call.setdefault(rpt["call_id"], rpt)

        sortable_entries: list[tuple[tuple[bool, int, int, int, str], dict[str, Any]]] = []

        # 1. Upstream caller intake views (ALL calls, including unclosed close=False calls)
        for seq_idx, view_row in enumerate(reversed(views)):
            call_id = view_row["call_id"]
            view = view_row["view"]
            ts_utc, ts_ms = normalize_timestamp(view_row.get("updated_at"))
            rpt_meta = reports_by_call.get(call_id)
            caller_quotes = [
                {
                    "turn_id": ev.get("turn_id"),
                    "source_kind": ev.get("source_kind"),
                    "quote": ev.get("quote"),
                    "start": ev.get("start"),
                    "end": ev.get("end"),
                }
                for ev in view.get("evidence") or []
                if ev.get("quote") and ev.get("location_status") == "located"
            ]
            entry: dict[str, Any] = {
                "event_id": f"call:{call_id}",
                "timestamp_utc": ts_utc,
                "timestamp_ms": ts_ms,
                "raw_time": view_row.get("updated_at"),
                "source_type": "caller_intake",
                "verification_level": "caller_unverified",
                "authority_rank": 1,
                "actor": f"报警通话({call_id})",
                "summary": _summarize_upstream_view(view, call_id=call_id, report_meta=rpt_meta),
                "details": {
                    "call_id": call_id,
                    "state_version": view_row["state_version"],
                    "closed": rpt_meta is not None,
                    "report_id": rpt_meta["report_id"] if rpt_meta else None,
                    "template_id": rpt_meta["template_id"] if rpt_meta else None,
                    "current_fact_count": len(view.get("current_facts") or []),
                    "unresolved_fact_count": len(view.get("unresolved_facts") or []),
                    "disputed_fact_count": len(view.get("disputed_facts") or []),
                    "pending_candidate_count": len(view.get("pending_candidates") or []),
                    "quotes": caller_quotes,
                },
            }
            sort_key = (ts_ms is None, ts_ms or 0, seq_idx, 1, entry["event_id"])
            sortable_entries.append((sort_key, entry))

        # 2. Formal on-site responder updates (`field_updates`)
        for seq_idx, row in enumerate(field_updates):
            ts_utc, ts_ms = normalize_timestamp(row.get("reported_at"))
            entry = {
                "event_id": f"field:{row['update_id']}",
                "timestamp_utc": ts_utc,
                "timestamp_ms": ts_ms,
                "raw_time": row.get("reported_at"),
                "source_type": "field_update",
                "verification_level": "field_confirmed",
                "authority_rank": 3,
                "actor": f"{row['reporter_name']}({row['reporter_unit']})",
                "summary": _summarize_field_update(row),
                "details": {
                    "update_id": row["update_id"],
                    "update_type": row["update_type"],
                    "reporter_name": row["reporter_name"],
                    "reporter_unit": row["reporter_unit"],
                    "trapped_count": row["trapped_count"],
                    "rescued_count": row["rescued_count"],
                    "evacuated_count": row["evacuated_count"],
                    "civilian_injured_count": row["civilian_injured_count"],
                    "civilian_dead_count": row["civilian_dead_count"],
                    "team_injured_count": row["team_injured_count"],
                    "team_dead_count": row["team_dead_count"],
                    "fire_status": row["fire_status"],
                    "burning_material": row["burning_material"],
                    "burning_area_sqm": row["burning_area_sqm"],
                    "notes": row["notes"],
                },
            }
            sort_key = (ts_ms is None, ts_ms or 0, seq_idx, 3, entry["event_id"])
            sortable_entries.append((sort_key, entry))

        # 3. Unretracted live group-chat messages (`group_messages`)
        for seq_idx, msg in enumerate(reversed(group_res["messages"])):
            ts_utc, ts_ms = normalize_timestamp(msg.get("send_time_ms"))
            if msg.get("media"):
                fname = msg["media"][0].get("filename") or msg["media"][0].get("media_id")
                summary_text = f"上传媒体《{fname}》"
            else:
                summary_text = str(msg.get("content") or "")
            entry = {
                "event_id": f"group:{msg['message_id']}",
                "timestamp_utc": ts_utc,
                "timestamp_ms": ts_ms,
                "raw_time": msg.get("send_time_ms"),
                "source_type": "group_message",
                "verification_level": "group_live",
                "authority_rank": 2,
                "actor": f"{msg['sender_name']}({msg['role_name']})",
                "summary": summary_text,
                "details": {
                    "message_id": msg["message_id"],
                    "group_id": msg["group_id"],
                    "sender_name": msg["sender_name"],
                    "role_name": msg["role_name"],
                    "message_type": msg["message_type"],
                    "content": msg["content"],
                    "media": msg.get("media", []),
                },
            }
            sort_key = (ts_ms is None, ts_ms or 0, seq_idx, 2, entry["event_id"])
            sortable_entries.append((sort_key, entry))

        sortable_entries.sort(key=lambda pair: pair[0])
        timeline = [entry for _, entry in sortable_entries]

        def _latest_of(source_type: str) -> dict[str, Any] | None:
            for item in reversed(timeline):
                if item["source_type"] == source_type:
                    return item
            return None

        return {
            "success": True,
            "incident_id": incident_id,
            "sandbox_incident": incident_row,
            "has_upstream_calls": bool(views),
            "has_field_updates": bool(field_updates),
            "has_group_messages": bool(group_res["messages"]),
            "has_on_site_feedback": bool(field_updates or group_res["messages"]),
            "source_counts": {
                "caller_intake": len(views),
                "field_update": len(field_updates),
                "group_message": len(group_res["messages"]),
                "initial_reports": len(reports),
            },
            "latest_by_source": {
                "caller_intake": _latest_of("caller_intake"),
                "field_update": _latest_of("field_update"),
                "group_message": _latest_of("group_message"),
            },
            "latest_overall": timeline[-1] if timeline else None,
            "timeline": timeline,
            "initial_reports": [
                {
                    "report_id": r["report_id"],
                    "call_id": r["call_id"],
                    "template_id": r["template_id"],
                    "category_code": r["category_code"],
                    "category_name": r["category_name"],
                    "district": r["district"],
                    "handoff_status": r["handoff_status"],
                    "review_checks": r["review_checks"],
                    "created_at": r["created_at"],
                }
                for r in reports
            ],
            "group_messages": group_res,
        }

    def get_pipeline_checkpoint(self, call_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT checkpoint_json FROM pipeline_checkpoints WHERE call_id = ?",
                (call_id,),
            ).fetchone()
        return json.loads(row["checkpoint_json"]) if row is not None else None

    def save_pipeline_checkpoint(
        self,
        *,
        call_id: str,
        incident_id: str,
        checkpoint: dict[str, Any],
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO pipeline_checkpoints (call_id, incident_id, checkpoint_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(call_id) DO UPDATE SET
                    incident_id = excluded.incident_id,
                    checkpoint_json = excluded.checkpoint_json,
                    updated_at = excluded.updated_at
                """,
                (call_id, incident_id, json_dumps_canonical(checkpoint), _utc_now()),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Group Chat Messages & Conversations
    # ------------------------------------------------------------------

    def query_group_messages(
        self,
        incident_id: str,
        *,
        max_messages: int = 200,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Query unretracted group-chat messages up to `now_ms`, parsing media metadata."""
        cutoff_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT message_id, incident_id, group_id, sender_id, sender_name,
                       role_name, message_type, content, send_time_ms
                FROM group_messages
                WHERE incident_id = ?
                  AND is_withdraw = 0
                  AND send_time_ms <= ?
                ORDER BY send_time_ms DESC, message_id DESC
                LIMIT ?
                """,
                (incident_id, cutoff_ms, max_messages),
            ).fetchall()

        media_types = {
            "image",
            "picture",
            "photo",
            "video",
            "audio",
            "voice",
            "file",
            "attachment",
            "图片",
            "视频",
            "音频",
            "语音",
            "文件",
        }
        messages: list[dict[str, Any]] = []
        group_ids: list[str] = []
        media_count = 0
        parse_failures = 0

        for row in rows:
            gid = row["group_id"]
            if gid not in group_ids:
                group_ids.append(gid)
            item: dict[str, Any] = dict(row)
            msg_type = str(row["message_type"] or "").lower()
            raw_content = str(row["content"] or "")
            expected_media = msg_type in media_types or '"media_id"' in raw_content
            if expected_media:
                try:
                    parsed = json.loads(raw_content)
                    media_id = parsed.get("media_id") if isinstance(parsed, dict) else None
                    if (
                        not isinstance(media_id, str)
                        or not media_id.strip()
                        or media_id in {".", ".."}
                    ):
                        parse_failures += 1
                    else:
                        media_entry: dict[str, Any] = {
                            "type": row["message_type"] or "file",
                            "media_id": media_id,
                            "url": f"/media/{media_id}",
                        }
                        if isinstance(parsed.get("filename"), str):
                            media_entry["filename"] = parsed["filename"]
                        duration = parsed.get("duration_seconds")
                        if isinstance(duration, int) and not isinstance(duration, bool):
                            media_entry["durationSeconds"] = duration
                        size_bytes = parsed.get("size_bytes")
                        if isinstance(size_bytes, int) and not isinstance(size_bytes, bool):
                            media_entry["sizeBytes"] = size_bytes
                        item["media"] = [media_entry]
                        media_count += 1
                except ValueError:
                    parse_failures += 1
            messages.append(item)

        if not messages:
            status = "NO_MESSAGES"
        elif parse_failures > 0:
            status = "MEDIA_PARSE_FAILED"
        else:
            status = "OK"

        return {
            "success": True,
            "status": status,
            "incident_id": incident_id,
            "group_ids": group_ids,
            "query_time_ms": cutoff_ms,
            "message_count": len(messages),
            "media_count": media_count,
            "media_parse_failure_count": parse_failures,
            "messages": messages,
        }

    def upsert_conversation(
        self,
        *,
        conversation_id: str,
        first_prompt: str,
        user_id: str | None = None,
        incident_id: str | None = None,
    ) -> None:
        title = " ".join(first_prompt.split())[:30] or "新会话"
        now = _utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversations
                    (conversation_id, user_id, title, incident_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    user_id = COALESCE(excluded.user_id, conversations.user_id),
                    incident_id = COALESCE(excluded.incident_id, conversations.incident_id),
                    updated_at = excluded.updated_at
                """,
                (conversation_id, user_id, title, incident_id, now, now),
            )
            conn.commit()

    def record_chat_message(
        self,
        *,
        conversation_id: str,
        question: str,
        answer: str,
        thinking: str | None = None,
        result_sets: list[dict[str, Any]] | None = None,
        charts: list[dict[str, Any]] | None = None,
        incident_id: str | None = None,
        turn_id: str | None = None,
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    conversation_id, turn_id, question, answer, thinking,
                    result_sets_json, charts_json, incident_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    turn_id,
                    question[:2000],
                    answer[:60000],
                    thinking[:200000] if thinking else None,
                    json.dumps(result_sets, ensure_ascii=False) if result_sets else None,
                    json.dumps(charts, ensure_ascii=False) if charts else None,
                    incident_id,
                    _utc_now(),
                ),
            )
            conn.commit()

    def list_conversations(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            if user_id:
                rows = conn.execute(
                    """
                    SELECT conversation_id, user_id, title, incident_id, active_leaf_id,
                           created_at, updated_at
                    FROM conversations
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                    LIMIT 200
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT conversation_id, user_id, title, incident_id, active_leaf_id,
                           created_at, updated_at
                    FROM conversations
                    ORDER BY updated_at DESC
                    LIMIT 200
                    """
                ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch conversation metadata including current `active_leaf_id`."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT conversation_id, user_id, title, incident_id, active_leaf_id,
                       created_at, updated_at
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _decode_session_entry(row: sqlite3.Row) -> dict[str, Any]:
        raw_payload = row["payload_json"]
        try:
            payload = json.loads(raw_payload) if raw_payload else {}
        except ValueError:
            payload = {}
        return {
            "entry_id": row["entry_id"],
            "conversation_id": row["conversation_id"],
            "parent_id": row["parent_id"],
            "entry_type": row["entry_type"],
            "role": row["role"],
            "turn_id": row["turn_id"],
            "incident_id": row["incident_id"],
            "content": row["content"],
            "payload": payload if isinstance(payload, dict) else {},
            "token_estimate": int(row["token_estimate"] or 0),
            "created_at": row["created_at"],
        }

    def append_session_entry(
        self,
        *,
        conversation_id: str,
        entry_type: str,
        content: str = "",
        role: str | None = None,
        parent_id: str | None = _UNSET,
        turn_id: str | None = None,
        incident_id: str | None = None,
        payload: dict[str, Any] | None = None,
        token_estimate: int = 0,
        entry_id: str | None = None,
        advance_leaf: bool = True,
    ) -> dict[str, Any]:
        """Append an immutable node to the session tree and optionally advance active leaf."""
        if entry_type not in VALID_SESSION_ENTRY_TYPES:
            raise ValueError(
                f"Invalid session entry_type={entry_type!r}; "
                f"expected one of {sorted(VALID_SESSION_ENTRY_TYPES)}"
            )
        prefix = {"message": "ENT", "compaction": "CMP", "branch_summary": "BRN"}[entry_type]
        resolved_entry_id = (entry_id or f"{prefix}_{uuid.uuid4().hex[:12]}").strip()
        payload_dict = dict(payload or {})
        now = _utc_now()

        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE")
            conv_row = conn.execute(
                "SELECT active_leaf_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conv_row is None:
                title = " ".join(content.split())[:30] or "新会话"
                conn.execute(
                    """
                    INSERT INTO conversations
                        (conversation_id, user_id, title, incident_id, active_leaf_id,
                         created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conversation_id, None, title, incident_id, None, now, now),
                )
                current_leaf = None
            else:
                current_leaf = conv_row["active_leaf_id"]

            if parent_id is _UNSET:
                resolved_parent_id = current_leaf
            else:
                resolved_parent_id = parent_id
                if resolved_parent_id is not None:
                    parent_row = conn.execute(
                        """
                        SELECT entry_id FROM session_entries
                        WHERE entry_id = ? AND conversation_id = ?
                        """,
                        (resolved_parent_id, conversation_id),
                    ).fetchone()
                    if parent_row is None:
                        raise ValueError(
                            f"Parent entry {resolved_parent_id!r} not found in "
                            f"conversation {conversation_id!r}"
                        )

            conn.execute(
                """
                INSERT INTO session_entries (
                    entry_id, conversation_id, parent_id, entry_type, role,
                    turn_id, incident_id, content, payload_json, token_estimate, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_entry_id,
                    conversation_id,
                    resolved_parent_id,
                    entry_type,
                    role,
                    turn_id,
                    incident_id,
                    content,
                    json_dumps_canonical(payload_dict),
                    max(0, int(token_estimate)),
                    now,
                ),
            )
            if advance_leaf:
                conn.execute(
                    """
                    UPDATE conversations
                    SET active_leaf_id = ?,
                        incident_id = COALESCE(?, incident_id),
                        updated_at = ?
                    WHERE conversation_id = ?
                    """,
                    (resolved_entry_id, incident_id, now, conversation_id),
                )
            conn.commit()
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

        return {
            "entry_id": resolved_entry_id,
            "conversation_id": conversation_id,
            "parent_id": resolved_parent_id,
            "entry_type": entry_type,
            "role": role,
            "turn_id": turn_id,
            "incident_id": incident_id,
            "content": content,
            "payload": payload_dict,
            "token_estimate": max(0, int(token_estimate)),
            "created_at": now,
        }

    def get_session_entry(self, entry_id: str) -> dict[str, Any] | None:
        """Fetch a single immutable session tree entry by `entry_id`."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT entry_id, conversation_id, parent_id, entry_type, role,
                       turn_id, incident_id, content, payload_json, token_estimate, created_at
                FROM session_entries
                WHERE entry_id = ?
                """,
                (entry_id,),
            ).fetchone()
        return self._decode_session_entry(row) if row is not None else None

    def list_session_entries(self, conversation_id: str) -> list[dict[str, Any]]:
        """List all immutable entries in a conversation's session tree in insertion order."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT entry_id, conversation_id, parent_id, entry_type, role,
                       turn_id, incident_id, content, payload_json, token_estimate, created_at
                FROM session_entries
                WHERE conversation_id = ?
                ORDER BY rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [self._decode_session_entry(row) for row in rows]

    def get_session_branch(
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Walk `parent_id` from `leaf_id` (or `active_leaf_id`) to root, returning root->leaf."""
        target_leaf = leaf_id
        if target_leaf is None:
            conv = self.get_conversation(conversation_id)
            if conv is None:
                return []
            target_leaf = conv.get("active_leaf_id")
            if not target_leaf:
                return []

        entries = self.list_session_entries(conversation_id)
        by_id = {e["entry_id"]: e for e in entries}
        if target_leaf not in by_id:
            raise ValueError(
                f"Leaf entry {target_leaf!r} not found in conversation {conversation_id!r}"
            )

        path_rev: list[dict[str, Any]] = []
        visited: set[str] = set()
        cursor: str | None = target_leaf
        while cursor is not None:
            if cursor in visited:
                raise ValueError(
                    f"Cycle detected in session tree for conversation "
                    f"{conversation_id!r} at {cursor!r}"
                )
            node = by_id.get(cursor)
            if node is None:
                break
            visited.add(cursor)
            path_rev.append(node)
            cursor = node["parent_id"]
        path_rev.reverse()
        return path_rev

    def switch_conversation_leaf(
        self,
        conversation_id: str,
        leaf_id: str | None,
    ) -> dict[str, Any]:
        """Point `conversations.active_leaf_id` to an existing node to branch/rewind safely."""
        conv = self.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Conversation {conversation_id!r} not found")
        if leaf_id is not None:
            entry = self.get_session_entry(leaf_id)
            if entry is None or entry["conversation_id"] != conversation_id:
                raise ValueError(
                    f"Entry {leaf_id!r} does not belong to conversation {conversation_id!r}"
                )

        now = _utc_now()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                UPDATE conversations
                SET active_leaf_id = ?, updated_at = ?
                WHERE conversation_id = ?
                """,
                (leaf_id, now, conversation_id),
            )
            conn.commit()

        active_path = self.get_session_branch(conversation_id, leaf_id=leaf_id) if leaf_id else []
        return {
            "conversation_id": conversation_id,
            "previous_leaf_id": conv.get("active_leaf_id"),
            "active_leaf_id": leaf_id,
            "active_path_entry_ids": [e["entry_id"] for e in active_path],
            "active_path_length": len(active_path),
        }

    def get_session_tree(self, conversation_id: str) -> dict[str, Any]:
        """Inspect the full append-only session tree (roots, leaves, compactions, active branch)."""
        conv = self.get_conversation(conversation_id)
        entries = self.list_session_entries(conversation_id)
        children_by_parent: dict[str, list[str]] = {}
        roots: list[str] = []
        parent_ids_used: set[str] = set()
        compactions: list[dict[str, Any]] = []

        for entry in entries:
            eid = entry["entry_id"]
            pid = entry["parent_id"]
            if pid is None:
                roots.append(eid)
            else:
                parent_ids_used.add(pid)
                children_by_parent.setdefault(pid, []).append(eid)
            if entry["entry_type"] == "compaction":
                payload = entry["payload"]
                compactions.append(
                    {
                        "entry_id": eid,
                        "parent_id": pid,
                        "first_kept_entry_id": payload.get("first_kept_entry_id"),
                        "compacted_entry_ids": list(payload.get("compacted_entry_ids") or []),
                        "previous_compaction_id": payload.get("previous_compaction_id"),
                        "tokens_before": payload.get("tokens_before"),
                        "tokens_after": payload.get("tokens_after"),
                        "trigger": payload.get("trigger"),
                        "created_at": entry["created_at"],
                    }
                )

        leaves = [e["entry_id"] for e in entries if e["entry_id"] not in parent_ids_used]
        active_leaf_id = conv.get("active_leaf_id") if conv else None
        active_path = (
            self.get_session_branch(conversation_id, leaf_id=active_leaf_id)
            if active_leaf_id
            else []
        )
        return {
            "conversation_id": conversation_id,
            "exists": conv is not None,
            "incident_id": conv.get("incident_id") if conv else None,
            "active_leaf_id": active_leaf_id,
            "entry_count": len(entries),
            "compaction_count": len(compactions),
            "roots": roots,
            "leaves": leaves,
            "active_path_entry_ids": [e["entry_id"] for e in active_path],
            "children_by_parent": children_by_parent,
            "compactions": compactions,
            "entries": entries,
        }

    def list_chat_messages(
        self,
        conversation_id: str,
        *,
        leaf_id: str | None = None,
        active_branch_only: bool = True,
    ) -> list[dict[str, Any]]:
        """List conversation Q&A messages, scoped to the active session-tree branch by default."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT turn_id, question, answer, thinking, result_sets_json,
                       charts_json, incident_id, created_at
                FROM chat_messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                LIMIT 500
                """,
                (conversation_id,),
            ).fetchall()

        if active_branch_only:
            all_entries = self.list_session_entries(conversation_id)
            if all_entries or leaf_id is not None:
                branch = self.get_session_branch(conversation_id, leaf_id=leaf_id)
                if not branch:
                    return []
                by_turn_id: dict[str, sqlite3.Row] = {}
                by_pair: dict[tuple[str, str], list[sqlite3.Row]] = {}
                for row in rows:
                    if row["turn_id"]:
                        by_turn_id[str(row["turn_id"])] = row
                    by_pair.setdefault((str(row["question"]), str(row["answer"])), []).append(row)

                # Group user/final-assistant message pairs along the active branch
                turns: list[tuple[dict[str, Any] | None, dict[str, Any] | None]] = []
                cur_user: dict[str, Any] | None = None
                cur_asst: dict[str, Any] | None = None
                for entry in branch:
                    if entry.get("entry_type") != "message":
                        continue
                    role = entry.get("role")
                    payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
                    if role == "user":
                        if cur_user is not None or cur_asst is not None:
                            turns.append((cur_user, cur_asst))
                        cur_user = entry
                        cur_asst = None
                    elif role == "assistant" and not payload.get("tool_calls"):
                        cur_asst = entry
                if cur_user is not None or cur_asst is not None:
                    turns.append((cur_user, cur_asst))

                messages: list[dict[str, Any]] = []
                for u_entry, a_entry in turns:
                    turn_id = (u_entry or a_entry or {}).get("turn_id")
                    u_text = str(u_entry["content"]) if u_entry is not None else ""
                    a_text = str(a_entry["content"]) if a_entry is not None else ""
                    matched_row = by_turn_id.get(str(turn_id)) if turn_id else None
                    if matched_row is None and u_entry is not None and a_entry is not None:
                        pair_rows = by_pair.get((u_text[:2000], a_text[:60000]))
                        if pair_rows:
                            matched_row = pair_rows.pop(0)
                    if u_entry is not None:
                        messages.append(
                            {
                                "role": "user",
                                "content": u_text,
                                "thinking": None,
                                "tableDataList": [],
                                "chartList": [],
                                "incident_id": u_entry.get("incident_id")
                                or (matched_row["incident_id"] if matched_row else None),
                                "entry_id": u_entry["entry_id"],
                                "turn_id": turn_id,
                                "createdAt": u_entry["created_at"],
                            }
                        )
                    if a_entry is not None:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": a_text,
                                "thinking": matched_row["thinking"] if matched_row else None,
                                "tableDataList": (
                                    json.loads(matched_row["result_sets_json"])
                                    if matched_row and matched_row["result_sets_json"]
                                    else []
                                ),
                                "chartList": (
                                    json.loads(matched_row["charts_json"])
                                    if matched_row and matched_row["charts_json"]
                                    else []
                                ),
                                "incident_id": a_entry.get("incident_id")
                                or (matched_row["incident_id"] if matched_row else None),
                                "entry_id": a_entry["entry_id"],
                                "turn_id": turn_id,
                                "createdAt": a_entry["created_at"],
                            }
                        )
                return messages

        messages = []
        for row in rows:
            ts = row["created_at"]
            messages.append(
                {
                    "role": "user",
                    "content": row["question"],
                    "thinking": None,
                    "tableDataList": [],
                    "chartList": [],
                    "incident_id": row["incident_id"],
                    "createdAt": ts,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": row["answer"],
                    "thinking": row["thinking"],
                    "tableDataList": json.loads(row["result_sets_json"])
                    if row["result_sets_json"]
                    else [],
                    "chartList": json.loads(row["charts_json"]) if row["charts_json"] else [],
                    "incident_id": row["incident_id"],
                    "createdAt": ts,
                }
            )
        return messages

    def delete_conversation(self, conversation_id: str) -> int:
        with get_connection(self.db_path) as conn:
            entry_cur = conn.execute(
                "DELETE FROM session_entries WHERE conversation_id = ?",
                (conversation_id,),
            )
            msg_cur = conn.execute(
                "DELETE FROM chat_messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            conv_cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )
            conn.commit()
        return entry_cur.rowcount + msg_cur.rowcount + conv_cur.rowcount
