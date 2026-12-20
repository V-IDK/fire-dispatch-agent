"""Unit tests for strict same-cluster speaker-role adjudication (`intake/speaker_roles.py`)."""

from __future__ import annotations

from typing import Any

import pytest

from fire_dispatch_agent.intake.speaker_roles import (
    infer_speaker_roles,
    make_role_input,
    validate_role_evidence,
)
from fire_dispatch_agent.llm import OfflineReplayLLMClient


def _sample_task() -> dict[str, Any]:
    groups = ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_02", None, "SPEAKER_03")
    return {
        "case": {
            "incident_id": "INC_SR_01",
            "call_id": "CALL_SR_01",
            "cutoff_id": "end",
            "cutoff_turn": len(groups),
            "text_version": "text_v1_orig",
            "content_hash": "a" * 64,
        },
        "turns": [
            {
                "turn_id": f"T{i}",
                "turn_index": i,
                "source_segment_index": i,
                "speaker_id": group,
                "role": "unknown",
                "text": f"turn {i}",
            }
            for i, group in enumerate(groups, 1)
        ],
    }


def _group(
    speaker: str, caller: tuple[str, ...] = (), dispatcher: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "speaker_id": speaker,
        "caller_turn_ids": list(caller),
        "dispatcher_turn_ids": list(dispatcher),
    }


def test_multiple_groups_share_role_and_mixed_cluster_downgrades_to_unknown() -> None:
    task = _sample_task()
    result = {
        "groups": [
            _group("SPEAKER_00", caller=("T1",)),
            _group("SPEAKER_01", caller=("T2",)),
            _group("SPEAKER_02", caller=("T3",), dispatcher=("T4",)),
            _group("SPEAKER_03", dispatcher=("T6",)),
        ]
    }
    decisions = validate_role_evidence(result, make_role_input(task))
    assert [
        decisions[k]["role"] for k in ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_03")
    ] == [
        "caller",
        "caller",
        "unknown",
        "dispatcher",
    ]
    assert decisions["SPEAKER_02"]["reason"] == "mixed_role_evidence"


def test_cross_cluster_and_unassigned_turn_citations_rejected() -> None:
    task = _sample_task()
    base = {
        "groups": [
            _group("SPEAKER_00", caller=("T1",)),
            _group("SPEAKER_01", caller=("T2",)),
            _group("SPEAKER_02", caller=("T3",)),
            _group("SPEAKER_03", dispatcher=("T6",)),
        ]
    }
    for bad_turn_id in ("T2", "T5", "FOREIGN_TURN"):
        payload = {"groups": [dict(g) for g in base["groups"]]}
        payload["groups"][0]["caller_turn_ids"] = [bad_turn_id]
        with pytest.raises(ValueError, match="same cluster"):
            validate_role_evidence(payload, make_role_input(task))


def test_existing_role_excluded_and_hash_recomputed_on_change() -> None:
    task = _sample_task()
    task["turns"][2]["role"] = "dispatcher"
    role_input = make_role_input(task)
    assert "SPEAKER_02" not in role_input["speaker_ids"]

    client = OfflineReplayLLMClient(
        scripted_responses={
            "speaker_roles": {
                "groups": [
                    _group("SPEAKER_00", caller=("T1",)),
                    _group("SPEAKER_01", caller=("T2",)),
                    _group("SPEAKER_03", dispatcher=("T6",)),
                ]
            }
        }
    )
    updated, audit = infer_speaker_roles(task, client)
    assert audit["status"] == "success"
    assert audit["changed"] is True
    assert updated["turns"][0]["role"] == "caller"
    assert updated["turns"][5]["role"] == "dispatcher"
    # Unassigned turn T5 stays unknown
    assert updated["turns"][4]["role"] == "unknown"
    # Hash recomputed when roles changed
    assert updated["case"]["content_hash"] != task["case"]["content_hash"]


def test_invalid_model_evidence_leaves_task_unmodified() -> None:
    task = _sample_task()
    bad_client = OfflineReplayLLMClient(
        scripted_responses={
            "speaker_roles": {
                "groups": [
                    _group("SPEAKER_00", caller=("T5",)),  # T5 has speaker_id=None!
                    _group("SPEAKER_01", caller=("T2",)),
                    _group("SPEAKER_02", caller=("T3",)),
                    _group("SPEAKER_03", dispatcher=("T6",)),
                ]
            }
        }
    )
    updated, audit = infer_speaker_roles(task, bad_client)
    assert audit["status"] == "rejected"
    assert updated == task
