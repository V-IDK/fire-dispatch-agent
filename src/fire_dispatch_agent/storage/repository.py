"""Typed SQLite repository hub bridging upstream intake/admission and downstream command Q&A."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fire_dispatch_agent.json_utils import json_dumps_canonical
from fire_dispatch_agent.storage.db import get_connection, immediate_transaction, init_database

DEFAULT_LOCAL_TZ = timezone(timedelta(hours=8))
UPSTREAM_INCIDENT_STATUS = "已接警待到场"
_PLACEHOLDERS = frozenset({"", "待核", "待核实", "未取得", "00000", "接警待核警情"})
_UNSET: Any = object()
VALID_SESSION_ENTRY_TYPES = frozenset({"message", "compaction"})
_MEDIA_TYPES = frozenset(
    {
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
)
_REPORT_SUMMARY_COLS = (
    "report_id",
    "call_id",
    "template_id",
    "category_code",
    "category_name",
    "district",
    "handoff_status",
    "review_checks",
    "created_at",
)
_QUOTE_KEYS = (
    "evidence_id",
    "turn_id",
    "turn_index",
    "source_kind",
    "start",
    "end",
    "quote",
    "location_status",
)
_SESSION_COLS = (
    "entry_id, conversation_id, parent_id, entry_type, role, turn_id, "
    "incident_id, content, payload_json, token_estimate, created_at"
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_timestamp(
    raw: Any, *, default_tz: timezone = DEFAULT_LOCAL_TZ
) -> tuple[str | None, int | None]:
    """Normalize ISO-8601 strings, naive timestamps, or epoch ms/s to `(UTC ISO, epoch_ms)`."""
    if raw is None or isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        try:
            ms = int(raw) if abs(raw) >= 1_000_000_000_000 else int(raw * 1000)
            return datetime.fromtimestamp(ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), ms
        except (ValueError, OverflowError, OSError):
            return None, None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        if text.isdigit():
            return normalize_timestamp(int(text), default_tz=default_tz)
        try:
            dt = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text)
        except ValueError:
            return None, None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        dt_utc = dt.astimezone(UTC)
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), int(dt_utc.timestamp() * 1000)
    return None, None


def _is_placeholder(val: Any) -> bool:
    return val is None or str(val).strip() in _PLACEHOLDERS


def _first_fact(view: dict[str, Any] | None, relations: tuple[str, ...]) -> tuple[Any, bool]:
    if not view:
        return None, False
    for bucket, unc in (("current_facts", False), ("unresolved_facts", True)):
        for rel in relations:
            for fact in view.get(bucket) or []:
                if fact.get("relation") == rel and fact.get("proposed_value") not in (None, ""):
                    return fact["proposed_value"], unc or fact.get("epistemic") in {
                        "estimated",
                        "uncertain",
                    }
    return None, False


def _summarize_view(
    view: dict[str, Any], *, call_id: str, report_meta: dict[str, Any] | None = None
) -> str:
    parts: list[str] = []
    addr, addr_u = _first_fact(view, ("incident_address", "initial.location"))
    floor, floor_u = _first_fact(view, ("incident_floor",))
    desc, desc_u = _first_fact(view, ("initial.incident", "observed_phenomenon", "event_type"))
    trapped, trap_u = _first_fact(view, ("trapped_count", "initial.trapped_count"))

    if addr:
        loc = str(addr)
        if floor is not None and f"{floor}楼" not in loc and f"{floor}层" not in loc:
            loc += f"（{floor}楼{'待核' if floor_u else ''}）"
        parts.append(f"地点：{loc}{'（待核）' if addr_u else ''}")
    if desc:
        parts.append(f"反映情况：{desc}{'（待核）' if desc_u else ''}")
    if type(trapped) is int:
        parts.append(f"提及被困：{trapped}人{'（待核）' if trap_u else ''}")
    if report_meta and report_meta.get("category_name"):
        parts.append(f"初报分类：{report_meta['category_name']}({report_meta['template_id']})")
    if not parts:
        quotes = [
            str(e.get("quote") or "").strip()
            for e in view.get("evidence") or []
            if e.get("source_kind") == "caller" and e.get("quote")
        ]
        parts.append(
            "报警人原话：" + " / ".join(f"「{q}」" for q in quotes[:2])
            if quotes
            else f"已登记通话 {call_id} 准入视图（具体要素待核实）"
        )
    return "；".join(parts)


def _summarize_field_update(row: dict[str, Any]) -> str:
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


def _walk_branch(
    entries: list[dict[str, Any]], leaf_id: str, conversation_id: str
) -> list[dict[str, Any]]:
    by_id = {e["entry_id"]: e for e in entries}
    if leaf_id not in by_id:
        raise ValueError(f"Leaf entry {leaf_id!r} not found in conversation {conversation_id!r}")
    path: list[dict[str, Any]] = []
    seen: set[str] = set()
    cur: str | None = leaf_id
    while cur is not None and (node := by_id.get(cur)) is not None:
        if cur in seen:
            raise ValueError(f"Cycle detected in session tree at {cur!r}")
        seen.add(cur)
        path.append(node)
        cur = node["parent_id"]
    path.reverse()
    return path


class StorageRepository:
    """Unified SQLite repository keyed by `incident_id` and `call_id`."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = init_database(db_path)

    # ------------------------------------------------------------------
    # Upstream Append-Only Admission Ledger, Views, Reports & Checkpoints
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
        batch_record = {
            "case_ref": state["case_ref"],
            "knowledge_history": state["knowledge_history"],
            "proposal_issues": state["proposal_issues"],
            "pending_candidates": state["pending_candidates"],
            "pending_operations": state["pending_operations"],
            "execution": execution,
        }
        with immediate_transaction(self.db_path) as conn:
            row = conn.execute(
                "SELECT request_hash FROM admission_batches WHERE call_id = ? AND batch_id = ?",
                (call_id, batch_id),
            ).fetchone()
            if row is not None and row["request_hash"] != request_hash:
                from fire_dispatch_agent.admission.errors import StateConflictError

                raise StateConflictError(
                    f"Batch {batch_id} for call {call_id} already committed with different content",
                    code="batch_conflict",
                )
            if row is None:
                now = _utc_now()
                conn.execute(
                    "INSERT INTO admission_batches "
                    "(incident_id, call_id, batch_id, request_hash, batch_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        incident_id,
                        call_id,
                        batch_id,
                        request_hash,
                        json_dumps_canonical(batch_record),
                        now,
                    ),
                )
                for ev in state["events"]:
                    conn.execute(
                        "INSERT INTO admission_events "
                        "(incident_id, call_id, batch_id, sequence, event_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            incident_id,
                            call_id,
                            batch_id,
                            ev["sequence"],
                            json_dumps_canonical(ev),
                            now,
                        ),
                    )
        return state

    def get_batch_state_version(self, call_id: str, batch_id: str) -> int:
        with get_connection(self.db_path) as conn:
            existing = conn.execute(
                "SELECT rowid FROM admission_batches WHERE call_id = ? AND batch_id = ?",
                (call_id, batch_id),
            ).fetchone()
            if existing is not None:
                cnt = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM admission_batches "
                    "WHERE call_id = ? AND rowid <= ?",
                    (call_id, existing["rowid"]),
                ).fetchone()["cnt"]
                return max(1, int(cnt))
            return (
                int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM admission_batches WHERE call_id = ?",
                        (call_id,),
                    ).fetchone()["cnt"]
                )
                + 1
            )

    def save_incident_view(
        self, *, incident_id: str, call_id: str, state_version: int, view: dict[str, Any]
    ) -> None:
        with immediate_transaction(self.db_path) as conn:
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

    def _fetch_views(
        self, conn: sqlite3.Connection, incident_id: str, call_id: str | None = None
    ) -> list[dict[str, Any]]:
        clause = (
            "WHERE incident_id = ? AND call_id = ?"
            if call_id is not None
            else "WHERE incident_id = ?"
        )
        params: tuple[Any, ...] = (incident_id, call_id) if call_id is not None else (incident_id,)
        rows = conn.execute(
            f"SELECT incident_id, call_id, state_version, view_json, updated_at "
            f"FROM incident_views {clause} ORDER BY updated_at DESC, rowid DESC",
            params,
        ).fetchall()
        return [
            {
                "incident_id": r["incident_id"],
                "call_id": r["call_id"],
                "state_version": r["state_version"],
                "view": json.loads(r["view_json"]),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def get_incident_views(
        self, incident_id: str, *, call_id: str | None = None
    ) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            return self._fetch_views(conn, incident_id, call_id)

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
        with immediate_transaction(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO incident_reports (
                    report_id, incident_id, call_id, template_id, category_code, category_name,
                    district, handoff_status, markdown,
                    fact_plan_json, review_checks_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def _fetch_reports(
        self, conn: sqlite3.Connection, incident_id: str, call_id: str | None = None
    ) -> list[dict[str, Any]]:
        clause = (
            "WHERE incident_id = ? AND call_id = ?"
            if call_id is not None
            else "WHERE incident_id = ?"
        )
        params: tuple[Any, ...] = (incident_id, call_id) if call_id is not None else (incident_id,)
        rows = conn.execute(
            f"SELECT report_id, incident_id, call_id, template_id, category_code, category_name, "
            f"district, handoff_status, markdown, fact_plan_json, review_checks_json, created_at "
            f"FROM incident_reports {clause} ORDER BY created_at DESC, rowid DESC",
            params,
        ).fetchall()
        out = []
        for r in rows:
            fp = json.loads(r["fact_plan_json"])
            out.append(
                {
                    "report_id": r["report_id"],
                    "incident_id": r["incident_id"],
                    "call_id": r["call_id"],
                    "template_id": r["template_id"],
                    "category_code": r["category_code"],
                    "category_name": r["category_name"],
                    "district": r["district"],
                    "handoff_status": r["handoff_status"],
                    "routing": fp.get("routing"),
                    "markdown": r["markdown"],
                    "fact_plan": fp,
                    "review_checks": json.loads(r["review_checks_json"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def get_incident_reports(
        self, incident_id: str, *, call_id: str | None = None
    ) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            return self._fetch_reports(conn, incident_id, call_id)

    def get_upstream_context(self, incident_id: str) -> dict[str, Any]:
        """Aggregate all calls' 3-column views, quotes, pending checks & initial reports."""
        with get_connection(self.db_path) as conn:
            views = self._fetch_views(conn, incident_id)
            reports = self._fetch_reports(conn, incident_id)

        reports_by_call = {}
        for rpt in reports:
            reports_by_call.setdefault(rpt["call_id"], rpt)

        buckets: dict[str, list[dict[str, Any]]] = {
            k: []
            for k in ("current_facts", "unresolved_facts", "disputed_facts", "pending_candidates")
        }
        quotes: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        call_ids: list[str] = []
        unclosed: list[str] = []

        for vr in reversed(views):
            cid, updated_at, view = vr["call_id"], vr["updated_at"], vr["view"]
            call_ids.append(cid)
            rpt = reports_by_call.get(cid)
            if rpt is None:
                unclosed.append(cid)
            for bkey, dest in buckets.items():
                dest.extend(
                    {**row, "call_id": cid, "recorded_at": updated_at} for row in view.get(bkey, [])
                )
            quotes.extend(
                {"call_id": cid, "recorded_at": updated_at, **{k: ev.get(k) for k in _QUOTE_KEYS}}
                for ev in view.get("evidence", [])
            )
            calls.append(
                {
                    "call_id": cid,
                    "state_version": vr["state_version"],
                    "updated_at": updated_at,
                    "closed": rpt is not None,
                    "report_id": rpt["report_id"] if rpt else None,
                    "template_id": rpt["template_id"] if rpt else None,
                    "current_fact_count": len(view.get("current_facts", [])),
                    "unresolved_fact_count": len(view.get("unresolved_facts", [])),
                    "disputed_fact_count": len(view.get("disputed_facts", [])),
                    "quote_count": len(view.get("evidence", [])),
                }
            )

        rpt_summaries = [{k: r[k] for k in (*_REPORT_SUMMARY_COLS, "markdown")} for r in reports]
        latest_rpt = (
            {k: v for k, v in rpt_summaries[0].items() if k != "created_at"}
            if rpt_summaries
            else None
        )
        return {
            "success": True,
            "incident_id": incident_id,
            "has_upstream_view": bool(views),
            "has_initial_report": latest_rpt is not None,
            "call_count": len(views),
            "call_ids": call_ids,
            "unclosed_call_ids": unclosed,
            "calls": calls,
            **buckets,
            "verbatim_quotes": quotes,
            "review_checks": list(
                dict.fromkeys(c for r in reports for c in (r.get("review_checks") or []))
            ),
            "initial_report": latest_rpt,
            "initial_reports_count": len(reports),
            "initial_reports": rpt_summaries,
        }

    def get_pipeline_checkpoint(self, call_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT checkpoint_json FROM pipeline_checkpoints WHERE call_id = ?", (call_id,)
            ).fetchone()
        return json.loads(row["checkpoint_json"]) if row is not None else None

    def save_pipeline_checkpoint(
        self, *, call_id: str, incident_id: str, checkpoint: dict[str, Any]
    ) -> None:
        with immediate_transaction(self.db_path) as conn:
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

    # ------------------------------------------------------------------
    # Incidents Projection, Group Media, Dossier & Unified Timeline
    # ------------------------------------------------------------------

    def list_incidents(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT i.incident_id, i.alarm_number, i.incident_name, i.address, i.district,
                       i.category_code, i.category_name, i.alarm_level, i.status, i.summary,
                       i.alarm_time, i.commander, i.lat, i.lon,
                       (SELECT COUNT(*) FROM incident_views v
                            WHERE v.incident_id = i.incident_id) AS upstream_view_count,
                       (SELECT COUNT(*) FROM incident_reports r
                            WHERE r.incident_id = i.incident_id) AS initial_report_count,
                       (SELECT COUNT(*) FROM dispatched_units d
                            WHERE d.incident_id = i.incident_id) AS dispatched_unit_count,
                       (SELECT COUNT(*) FROM field_updates f
                            WHERE f.incident_id = i.incident_id) AS field_update_count,
                       (SELECT COUNT(*) FROM group_messages g
                            WHERE g.incident_id = i.incident_id AND g.is_withdraw = 0)
                            AS group_message_count
                FROM incidents i
                ORDER BY i.alarm_time DESC, i.incident_id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 500)),),
            ).fetchall()
            results = [dict(r) for r in rows]
            known = {r["incident_id"] for r in results}
            for ex in conn.execute(
                "SELECT incident_id, COUNT(*) AS view_cnt, MAX(updated_at) AS last_updated "
                "FROM incident_views GROUP BY incident_id ORDER BY last_updated DESC"
            ).fetchall():
                inc_id = ex["incident_id"]
                if inc_id not in known:
                    rpt_cnt = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM incident_reports WHERE incident_id = ?",
                        (inc_id,),
                    ).fetchone()["cnt"]
                    results.append(
                        {
                            "incident_id": inc_id,
                            "alarm_number": inc_id,
                            "incident_name": f"上游接报警情 {inc_id}",
                            "address": "待核实",
                            "district": "待核",
                            "category_code": "00000",
                            "category_name": "待核",
                            "alarm_level": 1,
                            "status": UPSTREAM_INCIDENT_STATUS,
                            "summary": "",
                            "alarm_time": ex["last_updated"] or "",
                            "commander": None,
                            "lat": None,
                            "lon": None,
                            "upstream_view_count": int(ex["view_cnt"]),
                            "initial_report_count": int(rpt_cnt),
                            "dispatched_unit_count": 0,
                            "field_update_count": 0,
                            "group_message_count": 0,
                        }
                    )
        return results[:limit]

    def get_group_media_metadata(self, media_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT message_id, incident_id, sender_name, role_name, message_type, content "
                "FROM group_messages WHERE is_withdraw = 0 AND content LIKE ? "
                "ORDER BY send_time_ms DESC LIMIT 20",
                (f'%"{media_id}"%',),
            ).fetchall()
        for row in rows:
            try:
                parsed = json.loads(str(row["content"] or ""))
            except ValueError:
                continue
            if isinstance(parsed, dict) and parsed.get("media_id") == media_id:
                return {
                    "media_id": media_id,
                    "incident_id": row["incident_id"],
                    "message_id": row["message_id"],
                    "sender_name": row["sender_name"],
                    "role_name": row["role_name"],
                    "message_type": row["message_type"],
                    "filename": str(parsed.get("filename") or f"{media_id}.bin"),
                    "uploaded_at": str(parsed.get("uploaded_at") or ""),
                    "size_bytes": parsed.get("size_bytes"),
                }
        return None

    def upsert_incident_from_upstream(
        self,
        *,
        incident_id: str,
        call_id: str,
        view: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
        alarm_time: str | None = None,
    ) -> dict[str, Any]:
        """Project upstream call/report into `incidents` without overwriting dispatched rows."""
        case_ref = (view.get("case_ref") if view else None) or (
            report["fact_plan"].get("case_ref") if report and report.get("fact_plan") else {}
        )
        routing = (report.get("routing") or {}) if report else {}

        alarm_number = str((case_ref or {}).get("police_number") or "").strip() or incident_id
        raw_addr, _ = _first_fact(view, ("incident_address", "initial.location"))
        address = str(raw_addr).strip() if raw_addr else "待核实"
        verified_dist = routing.get("district") or (report.get("district") if report else None)
        district = str(verified_dist).strip() if verified_dist else "待核"

        cat_code = routing.get("category_code") or (report.get("category_code") if report else None)
        cat_name = routing.get("category_name") or (report.get("category_name") if report else None)
        if cat_code:
            category_code, category_name = str(cat_code).strip(), str(cat_name or "待核").strip()
        else:
            ev_type, ev_u = _first_fact(view, ("event_type",))
            category_code, category_name = (
                "00000",
                (str(ev_type).strip() if (ev_type and not ev_u) else "待核"),
            )

        desc, _ = _first_fact(view, ("initial.incident", "observed_phenomenon", "event_type"))
        if not _is_placeholder(address):
            suffix = (
                str(desc).strip()[:20]
                if desc
                else (category_name if not _is_placeholder(category_name) else "接报警情")
            )
            incident_name = f"{address[:26]}{suffix}"
        elif not _is_placeholder(district) and not _is_placeholder(category_name):
            incident_name = f"{district}{category_name}"
        else:
            incident_name = "接警待核警情"

        summary = f"[上游接警:{call_id}] " + (
            _summarize_view(view, call_id=call_id, report_meta=routing or report)
            if view
            else f"上游初报已生成（{category_name}）"
        )
        eff_time = (alarm_time or "").strip() or _utc_now()

        with immediate_transaction(self.db_path) as conn:
            existing_row = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
            if existing_row is None:
                conn.execute(
                    "INSERT INTO incidents (incident_id, alarm_number, incident_name, address, "
                    "district, category_code, category_name, alarm_level, status, summary, "
                    "alarm_time) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                        eff_time,
                    ),
                )
                return {"action": "inserted", "incident_id": incident_id}

            existing = dict(existing_row)
            cands = {
                "address": address,
                "district": district,
                "category_code": category_code,
                "category_name": category_name,
                "incident_name": incident_name,
                "summary": summary,
            }
            if existing.get("status") != UPSTREAM_INCIDENT_STATUS:
                updates = {
                    c: v
                    for c, v in cands.items()
                    if _is_placeholder(existing.get(c)) and not _is_placeholder(v)
                }
                if not updates:
                    return {"action": "preserved", "incident_id": incident_id}
                action = "enriched_existing"
            else:
                updates = {c: v for c, v in cands.items() if not _is_placeholder(v)}
                updates["summary"] = summary
                if (
                    existing.get("alarm_number") in {"", incident_id}
                    and alarm_number != incident_id
                ):
                    updates["alarm_number"] = alarm_number
                action = "updated"

            conn.execute(
                f"UPDATE incidents SET {', '.join(f'{c} = ?' for c in updates)} "
                "WHERE incident_id = ?",
                (*updates.values(), incident_id),
            )
            return {"action": action, "incident_id": incident_id}

    def _query_group_conn(
        self,
        conn: sqlite3.Connection,
        incident_id: str,
        *,
        max_messages: int = 200,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        cutoff = now_ms if now_ms is not None else int(time.time() * 1000)
        rows = conn.execute(
            "SELECT message_id, incident_id, group_id, sender_id, sender_name, role_name, "
            "message_type, content, send_time_ms FROM group_messages "
            "WHERE incident_id = ? AND is_withdraw = 0 AND send_time_ms <= ? "
            "ORDER BY send_time_ms DESC, message_id DESC LIMIT ?",
            (incident_id, cutoff, max_messages),
        ).fetchall()

        messages, group_ids, media_cnt, parse_errs = [], [], 0, 0
        for row in rows:
            if row["group_id"] not in group_ids:
                group_ids.append(row["group_id"])
            item = dict(row)
            raw = str(row["content"] or "")
            if str(row["message_type"] or "").lower() in _MEDIA_TYPES or '"media_id"' in raw:
                try:
                    parsed = json.loads(raw)
                    mid = parsed.get("media_id") if isinstance(parsed, dict) else None
                    if not isinstance(mid, str) or not mid.strip() or mid in {".", ".."}:
                        parse_errs += 1
                    else:
                        entry: dict[str, Any] = {
                            "type": row["message_type"] or "file",
                            "media_id": mid,
                            "url": f"/media/{mid}",
                        }
                        if isinstance(parsed.get("filename"), str):
                            entry["filename"] = parsed["filename"]
                        for sk, dk in (
                            ("duration_seconds", "durationSeconds"),
                            ("size_bytes", "sizeBytes"),
                        ):
                            if type(parsed.get(sk)) is int:
                                entry[dk] = parsed[sk]
                        item["media"] = [entry]
                        media_cnt += 1
                except ValueError:
                    parse_errs += 1
            messages.append(item)

        status = "NO_MESSAGES" if not messages else ("MEDIA_PARSE_FAILED" if parse_errs else "OK")
        return {
            "success": True,
            "status": status,
            "incident_id": incident_id,
            "group_ids": group_ids,
            "query_time_ms": cutoff,
            "message_count": len(messages),
            "media_count": media_cnt,
            "media_parse_failure_count": parse_errs,
            "messages": messages,
        }

    def query_group_messages(
        self, incident_id: str, *, max_messages: int = 200, now_ms: int | None = None
    ) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            return self._query_group_conn(
                conn, incident_id, max_messages=max_messages, now_ms=now_ms
            )

    def _assemble_timeline(
        self,
        incident_id: str,
        *,
        incident_row: dict[str, Any] | None,
        views: list[dict[str, Any]],
        reports: list[dict[str, Any]],
        field_updates: list[dict[str, Any]],
        group_res: dict[str, Any],
    ) -> dict[str, Any]:
        reports_by_call: dict[str, dict[str, Any]] = {}
        for r in reports:
            reports_by_call.setdefault(r["call_id"], r)

        sortable: list[tuple[tuple[bool, int, int, int, str], dict[str, Any]]] = []

        def _add(
            eid: str,
            raw_t: Any,
            seq: int,
            src: str,
            level: str,
            rank: int,
            actor: str,
            summary: str,
            details: dict[str, Any],
        ) -> None:
            ts_utc, ts_ms = normalize_timestamp(raw_t)
            sortable.append(
                (
                    (ts_ms is None, ts_ms or 0, seq, rank, eid),
                    {
                        "event_id": eid,
                        "timestamp_utc": ts_utc,
                        "timestamp_ms": ts_ms,
                        "raw_time": raw_t,
                        "source_type": src,
                        "verification_level": level,
                        "authority_rank": rank,
                        "actor": actor,
                        "summary": summary,
                        "details": details,
                    },
                )
            )

        for seq, vr in enumerate(reversed(views)):
            cid, view = vr["call_id"], vr["view"]
            rpt = reports_by_call.get(cid)
            quotes = [
                {k: e.get(k) for k in ("turn_id", "source_kind", "quote", "start", "end")}
                for e in view.get("evidence") or []
                if e.get("quote")
            ]
            _add(
                f"call:{cid}",
                vr.get("updated_at"),
                seq,
                "caller_intake",
                "caller_unverified",
                1,
                f"报警通话({cid})",
                _summarize_view(view, call_id=cid, report_meta=rpt),
                {
                    "call_id": cid,
                    "state_version": vr["state_version"],
                    "closed": rpt is not None,
                    "report_id": rpt["report_id"] if rpt else None,
                    "template_id": rpt["template_id"] if rpt else None,
                    "current_fact_count": len(view.get("current_facts") or []),
                    "unresolved_fact_count": len(view.get("unresolved_facts") or []),
                    "disputed_fact_count": len(view.get("disputed_facts") or []),
                    "pending_candidate_count": len(view.get("pending_candidates") or []),
                    "quotes": quotes,
                },
            )
        for seq, row in enumerate(field_updates):
            _add(
                f"field:{row['update_id']}",
                row.get("reported_at"),
                seq,
                "field_update",
                "field_confirmed",
                3,
                f"{row['reporter_name']}({row['reporter_unit']})",
                _summarize_field_update(row),
                {k: v for k, v in row.items() if k not in {"incident_id", "reported_at"}},
            )
        for seq, msg in enumerate(reversed(group_res["messages"])):
            txt = (
                f"上传媒体《{msg['media'][0].get('filename') or msg['media'][0].get('media_id')}》"
                if msg.get("media")
                else str(msg.get("content") or "")
            )
            _add(
                f"group:{msg['message_id']}",
                msg.get("send_time_ms"),
                seq,
                "group_message",
                "group_live",
                2,
                f"{msg['sender_name']}({msg['role_name']})",
                txt,
                {
                    "message_id": msg["message_id"],
                    "group_id": msg["group_id"],
                    "sender_name": msg["sender_name"],
                    "role_name": msg["role_name"],
                    "message_type": msg["message_type"],
                    "content": msg["content"],
                    "media": msg.get("media", []),
                },
            )

        sortable.sort(key=lambda p: p[0])
        timeline = [e for _, e in sortable]
        latest_of = lambda s: next((i for i in reversed(timeline) if i["source_type"] == s), None)  # noqa: E731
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
                "caller_intake": latest_of("caller_intake"),
                "field_update": latest_of("field_update"),
                "group_message": latest_of("group_message"),
            },
            "latest_overall": timeline[-1] if timeline else None,
            "timeline": timeline,
            "initial_reports": [{k: r[k] for k in _REPORT_SUMMARY_COLS} for r in reports],
            "group_messages": group_res,
        }

    def build_incident_timeline(
        self, incident_id: str, *, max_group_messages: int = 200, now_ms: int | None = None
    ) -> dict[str, Any]:
        with get_connection(self.db_path) as conn:
            inc = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
            views, reports = (
                self._fetch_views(conn, incident_id),
                self._fetch_reports(conn, incident_id),
            )
            fus = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM field_updates WHERE incident_id = ? "
                    "ORDER BY reported_at ASC, rowid ASC",
                    (incident_id,),
                ).fetchall()
            ]
            grp = self._query_group_conn(
                conn, incident_id, max_messages=max_group_messages, now_ms=now_ms
            )
        return self._assemble_timeline(
            incident_id,
            incident_row=dict(inc) if inc else None,
            views=views,
            reports=reports,
            field_updates=fus,
            group_res=grp,
        )

    def get_incident_dossier(self, incident_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            inc = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
            views, reports = (
                self._fetch_views(conn, incident_id),
                self._fetch_reports(conn, incident_id),
            )
            if inc is None and not views and not reports:
                return None
            units = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM dispatched_units WHERE incident_id = ? "
                    "ORDER BY dispatched_at ASC LIMIT 100",
                    (incident_id,),
                ).fetchall()
            ]
            fus = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM field_updates WHERE incident_id = ? "
                    "ORDER BY reported_at ASC, rowid ASC LIMIT 100",
                    (incident_id,),
                ).fetchall()
            ]
            grp = self._query_group_conn(conn, incident_id)

        inc_dict = dict(inc) if inc else None
        tl = self._assemble_timeline(
            incident_id,
            incident_row=inc_dict,
            views=views,
            reports=reports,
            field_updates=fus,
            group_res=grp,
        )
        return {
            "incident_id": incident_id,
            "sandbox_incident": inc_dict,
            "dispatched_units": units,
            "field_updates": list(reversed(fus)),
            "group_messages": grp,
            "upstream_view": views[0]["view"] if views else None,
            "upstream_views": views,
            "upstream_views_count": len(views),
            "initial_report": reports[0] if reports else None,
            "initial_reports": reports,
            "initial_reports_count": len(reports),
            "situation_timeline": {
                k: tl[k]
                for k in (
                    "has_on_site_feedback",
                    "source_counts",
                    "latest_by_source",
                    "latest_overall",
                    "timeline",
                )
            },
        }

    # ------------------------------------------------------------------
    # Conversations & Append-Only Session Tree (`session_entries`)
    # ------------------------------------------------------------------

    def upsert_conversation(
        self,
        *,
        conversation_id: str,
        first_prompt: str,
        user_id: str | None = None,
        incident_id: str | None = None,
    ) -> None:
        title, now = " ".join(first_prompt.split())[:30] or "新会话", _utc_now()
        with immediate_transaction(self.db_path) as conn:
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

    def list_conversations(self, user_id: str | None = None) -> list[dict[str, Any]]:
        clause, params = ("WHERE user_id = ?", (user_id,)) if user_id else ("", ())
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT conversation_id, user_id, title, incident_id, active_leaf_id, "
                f"created_at, updated_at FROM conversations {clause} "
                "ORDER BY updated_at DESC LIMIT 200",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT conversation_id, user_id, title, incident_id, active_leaf_id, "
                "created_at, updated_at FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def _decode_entry(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "entry_id": row["entry_id"],
            "conversation_id": row["conversation_id"],
            "parent_id": row["parent_id"],
            "entry_type": row["entry_type"],
            "role": row["role"],
            "turn_id": row["turn_id"],
            "incident_id": row["incident_id"],
            "content": row["content"],
            "payload": json.loads(row["payload_json"]) if row["payload_json"] else {},
            "token_estimate": row["token_estimate"],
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
        if entry_type not in VALID_SESSION_ENTRY_TYPES:
            raise ValueError(f"Invalid session entry_type={entry_type!r}")
        eid = (
            entry_id or f"{'ENT' if entry_type == 'message' else 'CMP'}_{uuid.uuid4().hex[:12]}"
        ).strip()
        p_dict, tok_est, now = dict(payload or {}), max(0, int(token_estimate)), _utc_now()

        with immediate_transaction(self.db_path) as conn:
            conv = conn.execute(
                "SELECT active_leaf_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conv is None:
                conn.execute(
                    "INSERT INTO conversations (conversation_id, user_id, title, incident_id, "
                    "active_leaf_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        conversation_id,
                        None,
                        " ".join(content.split())[:30] or "新会话",
                        incident_id,
                        None,
                        now,
                        now,
                    ),
                )
                cur_leaf = None
            else:
                cur_leaf = conv["active_leaf_id"]

            resolved_parent = cur_leaf if parent_id is _UNSET else parent_id
            if parent_id is not _UNSET and resolved_parent is not None:
                if not conn.execute(
                    "SELECT 1 FROM session_entries WHERE entry_id = ? AND conversation_id = ?",
                    (resolved_parent, conversation_id),
                ).fetchone():
                    raise ValueError(
                        f"Parent entry {resolved_parent!r} not found in "
                        f"conversation {conversation_id!r}"
                    )

            conn.execute(
                f"INSERT INTO session_entries ({_SESSION_COLS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    eid,
                    conversation_id,
                    resolved_parent,
                    entry_type,
                    role,
                    turn_id,
                    incident_id,
                    content,
                    json_dumps_canonical(p_dict),
                    tok_est,
                    now,
                ),
            )
            if advance_leaf:
                conn.execute(
                    "UPDATE conversations SET active_leaf_id = ?, "
                    "incident_id = COALESCE(?, incident_id), updated_at = ? "
                    "WHERE conversation_id = ?",
                    (eid, incident_id, now, conversation_id),
                )

        return {
            "entry_id": eid,
            "conversation_id": conversation_id,
            "parent_id": resolved_parent,
            "entry_type": entry_type,
            "role": role,
            "turn_id": turn_id,
            "incident_id": incident_id,
            "content": content,
            "payload": p_dict,
            "token_estimate": tok_est,
            "created_at": now,
        }

    def list_session_entries(self, conversation_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT {_SESSION_COLS} FROM session_entries "
                "WHERE conversation_id = ? ORDER BY rowid ASC",
                (conversation_id,),
            ).fetchall()
        return [self._decode_entry(r) for r in rows]

    def get_session_branch(
        self, conversation_id: str, *, leaf_id: str | None = None
    ) -> list[dict[str, Any]]:
        target = leaf_id
        if target is None:
            conv = self.get_conversation(conversation_id)
            if not conv or not conv.get("active_leaf_id"):
                return []
            target = conv["active_leaf_id"]
        return _walk_branch(self.list_session_entries(conversation_id), target, conversation_id)

    def switch_conversation_leaf(self, conversation_id: str, leaf_id: str | None) -> dict[str, Any]:
        conv = self.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Conversation {conversation_id!r} not found")
        active_path = (
            _walk_branch(self.list_session_entries(conversation_id), leaf_id, conversation_id)
            if leaf_id is not None
            else []
        )
        with immediate_transaction(self.db_path) as conn:
            conn.execute(
                "UPDATE conversations SET active_leaf_id = ?, updated_at = ? "
                "WHERE conversation_id = ?",
                (leaf_id, _utc_now(), conversation_id),
            )
        return {
            "conversation_id": conversation_id,
            "previous_leaf_id": conv.get("active_leaf_id"),
            "active_leaf_id": leaf_id,
            "active_path_entry_ids": [e["entry_id"] for e in active_path],
            "active_path_length": len(active_path),
        }

    def get_session_tree(self, conversation_id: str) -> dict[str, Any]:
        conv = self.get_conversation(conversation_id)
        entries = self.list_session_entries(conversation_id)
        children: dict[str, list[str]] = {}
        roots, used_parents, compactions = [], set(), []
        for e in entries:
            eid, pid = e["entry_id"], e["parent_id"]
            if pid is None:
                roots.append(eid)
            else:
                used_parents.add(pid)
                children.setdefault(pid, []).append(eid)
            if e["entry_type"] == "compaction":
                p = e["payload"]
                compactions.append(
                    {
                        "entry_id": eid,
                        "parent_id": pid,
                        "first_kept_entry_id": p.get("first_kept_entry_id"),
                        "compacted_entry_ids": list(p.get("compacted_entry_ids") or []),
                        "previous_compaction_id": p.get("previous_compaction_id"),
                        "tokens_before": p.get("tokens_before"),
                        "tokens_after": p.get("tokens_after"),
                        "trigger": p.get("trigger"),
                        "created_at": e["created_at"],
                    }
                )
        active_leaf = conv.get("active_leaf_id") if conv else None
        active_path = _walk_branch(entries, active_leaf, conversation_id) if active_leaf else []
        return {
            "conversation_id": conversation_id,
            "exists": conv is not None,
            "incident_id": conv.get("incident_id") if conv else None,
            "active_leaf_id": active_leaf,
            "entry_count": len(entries),
            "compaction_count": len(compactions),
            "roots": roots,
            "leaves": [e["entry_id"] for e in entries if e["entry_id"] not in used_parents],
            "active_path_entry_ids": [e["entry_id"] for e in active_path],
            "children_by_parent": children,
            "compactions": compactions,
            "entries": entries,
        }

    def list_chat_messages(
        self, conversation_id: str, *, leaf_id: str | None = None
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for e in self.get_session_branch(conversation_id, leaf_id=leaf_id):
            if e["entry_type"] != "message":
                continue
            role, p = e["role"], e["payload"]
            if role == "user":
                messages.append(
                    {
                        "role": "user",
                        "content": e["content"],
                        "thinking": None,
                        "tableDataList": [],
                        "chartList": [],
                        "incident_id": e["incident_id"],
                        "entry_id": e["entry_id"],
                        "turn_id": e["turn_id"],
                        "createdAt": e["created_at"],
                    }
                )
            elif role == "assistant" and not p.get("tool_calls"):
                messages.append(
                    {
                        "role": "assistant",
                        "content": e["content"],
                        "thinking": p.get("thinking"),
                        "tableDataList": p.get("result_sets") or [],
                        "chartList": p.get("charts") or [],
                        "incident_id": e["incident_id"],
                        "entry_id": e["entry_id"],
                        "turn_id": e["turn_id"],
                        "createdAt": e["created_at"],
                    }
                )
        return messages

    def delete_conversation(self, conversation_id: str) -> int:
        with immediate_transaction(self.db_path) as conn:
            c1 = conn.execute(
                "DELETE FROM session_entries WHERE conversation_id = ?", (conversation_id,)
            ).rowcount
            c2 = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).rowcount
        return c1 + c2
