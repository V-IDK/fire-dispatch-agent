"""Typed repository layer bridging upstream intake/admission and downstream command Q&A."""

from __future__ import annotations

import json
import sqlite3
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fire_dispatch_agent.admission.contracts import canonical_hash, json_dumps_canonical
from fire_dispatch_agent.admission.errors import AdmissionError, StateConflictError
from fire_dispatch_agent.storage.db import get_connection, init_database


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _registry_put(registry: dict[str, dict[str, Any]], record: dict[str, Any], key: str) -> None:
    identifier = record[key]
    if identifier in registry and registry[identifier] != record:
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
            raise AdmissionError(
                "Post-commit event replay state hash differs from in-memory execution state",
                code="replay_mismatch",
            )
        return replayed

    def replay_state(self, call_id: str, *, batch_id: str | None = None) -> dict[str, Any]:
        """Reconstruct admission state solely from the append-only SQLite event log.

        When `batch_id` is given (e.g. a whole-prefix rerun), replays that batch's
        append-only event stream while preserving all prior batches immutably.
        """
        with get_connection(self.db_path) as conn:
            if batch_id is not None:
                batch_rows = conn.execute(
                    """
                    SELECT batch_id, batch_json FROM admission_batches
                    WHERE call_id = ? AND batch_id = ?
                    ORDER BY rowid
                    """,
                    (call_id, batch_id),
                ).fetchall()
            else:
                batch_rows = conn.execute(
                    """
                    SELECT batch_id, batch_json FROM admission_batches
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
            "state_version": len(batch_rows),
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

    def get_incident_views(self, incident_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT incident_id, call_id, state_version, view_json, updated_at
                FROM incident_views
                WHERE incident_id = ?
                ORDER BY updated_at DESC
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

    def get_incident_reports(self, incident_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT report_id, incident_id, call_id, template_id, category_code,
                       category_name, district, handoff_status, markdown,
                       fact_plan_json, review_checks_json, created_at
                FROM incident_reports
                WHERE incident_id = ?
                ORDER BY created_at DESC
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
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    conversation_id, question, answer, thinking,
                    result_sets_json, charts_json, incident_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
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
                    SELECT conversation_id, user_id, title, incident_id, created_at, updated_at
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
                    SELECT conversation_id, user_id, title, incident_id, created_at, updated_at
                    FROM conversations
                    ORDER BY updated_at DESC
                    LIMIT 200
                    """
                ).fetchall()
        return [dict(row) for row in rows]

    def list_chat_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT question, answer, thinking, result_sets_json,
                       charts_json, incident_id, created_at
                FROM chat_messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                LIMIT 500
                """,
                (conversation_id,),
            ).fetchall()
        messages: list[dict[str, Any]] = []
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
            msg_cur = conn.execute(
                "DELETE FROM chat_messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            conv_cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )
            conn.commit()
        return msg_cur.rowcount + conv_cur.rowcount
