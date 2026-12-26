"""End-to-end offline tests for the Zero-Dify upstream intake & reporting pipeline."""

from __future__ import annotations

import json
import wave
from copy import deepcopy
from pathlib import Path

import pytest

from fire_dispatch_agent.admission.errors import AdmissionError
from fire_dispatch_agent.config import Settings
from fire_dispatch_agent.intake import (
    compile_extract_rows,
    prepare_extraction_input,
    prepare_wav_16k,
    run_intake_pipeline,
)
from fire_dispatch_agent.storage import StorageRepository

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "data" / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_e2e_offline_residential_smoke_call_produces_verified_t001(tmp_path: Path) -> None:
    task = _load_fixture("call_fire_residential.json")
    db_path = tmp_path / "upstream.sqlite3"
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    result = run_intake_pipeline(task, close=True, settings=settings, db_path=db_path)

    assert result["incident_id"] == "INC_SYN_2026_0001"
    # Speaker roles were adjudicated from unknown -> caller / dispatcher
    assert result["role_audit"]["status"] == "success"
    assert result["role_audit"]["groups"]["SPEAKER_00"]["role"] == "dispatcher"
    assert result["role_audit"]["groups"]["SPEAKER_01"]["role"] == "caller"

    # Floor self-correction (4 -> 5) applied in 3-column reportable view
    view = result["view"]
    floor_facts = [f for f in view["current_facts"] if f["relation"] == "incident_floor"]
    assert len(floor_facts) == 1
    assert floor_facts[0]["proposed_value"] == 5

    # Report routed to T001, district=东城区, smoke kept as 疑似火情, ETA not actual arrival
    report = result["report"]
    assert report is not None
    assert report["routing"]["template_id"] == "T001"
    assert report["routing"]["district"] == "东城区"
    assert report["routing"]["category_name"] == "疑似火情"
    assert report["routing"]["template_slots"]["actual_arrival_time"] is None
    assert "未取得明确人数" in report["markdown"]  # injured_count never coerced to 0!
    assert "## 重点待核" in report["markdown"]

    # Persisted cleanly under incident_id in storage/
    repo = StorageRepository(db_path)
    assert len(repo.get_incident_views("INC_SYN_2026_0001")) == 1
    assert len(repo.get_incident_reports("INC_SYN_2026_0001")) == 1


def test_e2e_offline_waterlogging_call_routes_to_t005(tmp_path: Path) -> None:
    task = _load_fixture("call_social_waterlogging.json")
    db_path = tmp_path / "t005.sqlite3"
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    result = run_intake_pipeline(task, close=True, settings=settings, db_path=db_path)
    report = result["report"]
    assert report is not None
    assert report["routing"]["category_code"] == "50000"
    assert report["routing"]["template_id"] == "T005"
    assert report["routing"]["district"] == "滨江区"
    assert "社会救助警情报告底稿" in report["markdown"]


def test_multisegment_append_only_prefix_check_and_mutation_rejection(tmp_path: Path) -> None:
    part1 = _load_fixture("call_multisegment_part1.json")
    part2 = _load_fixture("call_multisegment_part2.json")
    db_path = tmp_path / "multi.sqlite3"
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    # Part 1 cannot be sealed because cutoff_id != 'end'
    with pytest.raises(AdmissionError) as exc_info:
        run_intake_pipeline(part1, close=True, settings=settings, db_path=db_path)
    assert exc_info.value.code == "close_requires_end"

    # Part 1 open run succeeds
    r1 = run_intake_pipeline(part1, close=False, settings=settings, db_path=db_path, run_id="r1")
    assert r1["report"] is None

    # Mutating historical turn in part 2 MUST fail
    mutated = deepcopy(part2)
    mutated["turns"][1]["text"] = "被篡改的历史原话"
    with pytest.raises(AdmissionError) as mut_exc:
        run_intake_pipeline(
            mutated, close=True, settings=settings, db_path=db_path, run_id="r2_bad"
        )
    assert mut_exc.value.code == "prefix_mutated"

    # Valid append-only part 2 with close=True succeeds and produces verified report
    r2 = run_intake_pipeline(part2, close=True, settings=settings, db_path=db_path, run_id="r2_ok")
    assert r2["report"] is not None
    assert r2["report"]["routing"]["district"] == "高新区"


def test_observation_target_quarantine_and_wav_prep(tmp_path: Path) -> None:
    task = _load_fixture("call_multisegment_part2.json")
    _, ctx = prepare_extraction_input(task, {"policy_rules": [], "knowledge_refs": []})
    rows = {
        "transport_version": "extract_rows.1",
        "subjects": [
            {
                "key": "s1",
                "subject_type": "event",
                "label": "事件",
                "parent_key": None,
                "evidence_turn_ids": ["M1"],
            }
        ],
        "items": [
            {
                "claim": {
                    "key": "obs1",
                    "subject_key": "s1",
                    "relation": "initial.incident",
                    "scope": None,
                    "value_proposal": None,
                    "unit": None,
                    "normalization_candidates": [],
                    "knowledge_rule_refs": [],
                    "polarity": "positive",
                    "epistemic": "uncertain",
                    "speech_act": "question",
                    "source_kind": "dispatcher",
                    "source_context": None,
                    "time_text": None,
                    "context_required": False,
                    "evidence_turn_ids": ["M1"],
                },
                "operation": None,
            },
            {
                "claim": {
                    "key": "bad_corr",
                    "subject_key": None,
                    "relation": None,
                    "scope": None,
                    "value_proposal": {
                        "value": "配电房冒烟",
                        "basis": {"kind": "literal", "refs": [], "explanation": "原话"},
                    },
                    "unit": None,
                    "normalization_candidates": [],
                    "knowledge_rule_refs": [],
                    "polarity": "positive",
                    "epistemic": "asserted",
                    "speech_act": "statement",
                    "source_kind": "caller",
                    "source_context": None,
                    "time_text": None,
                    "context_required": False,
                    "evidence_turn_ids": ["M2"],
                },
                "operation": {
                    "operation_type": "CORRECT",
                    "target_claim_keys": ["obs1"],
                    "evidence_turn_ids": ["M2"],
                    "time_relation": "same_scope",
                    "reason": "错误指向观察项",
                },
            },
        ],
        "issues": [],
    }
    proposal, audit = compile_extract_rows(rows, ctx)
    assert proposal["structural_validation"] == "passed"
    assert len(audit["rejected_observation_target_rows"]) == 1
    assert any(i["code"] == "OPERATION_TARGET_IS_OBSERVATION" for i in proposal["issues"])

    # Create a tiny valid 16kHz mono PCM WAV and verify prepare_wav_16k
    wav_path = tmp_path / "test_16k.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    meta = prepare_wav_16k(wav_path)
    assert meta.is_standard_16k_mono is True
    assert meta.duration_seconds == 0.1


def test_intake_enforces_a_v2_contract_and_increments_multisegment_state_version(
    tmp_path: Path,
) -> None:
    from fire_dispatch_agent.admission.contracts import assert_valid

    # All 4 shipped synthetic fixtures must pass strict A_v2 task_input contract validation
    for name in (
        "call_fire_residential.json",
        "call_social_waterlogging.json",
        "call_multisegment_part1.json",
        "call_multisegment_part2.json",
    ):
        assert_valid(_load_fixture(name))

    db_path = tmp_path / "contract_and_version.sqlite3"
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)

    # Malformed task_input (reversed segment timestamps) is rejected by A_v2 contract gate
    bad_task = _load_fixture("call_multisegment_part1.json")
    bad_task["turns"][0]["start_time"] = 5.0
    bad_task["turns"][0]["end_time"] = 2.0
    with pytest.raises(AdmissionError) as exc_info:
        run_intake_pipeline(bad_task, close=False, settings=settings, db_path=db_path)
    assert exc_info.value.code == "invalid_input"

    # Multi-segment call increments state_version: part1 -> 1, part2 -> 2
    part1 = _load_fixture("call_multisegment_part1.json")
    part2 = _load_fixture("call_multisegment_part2.json")
    r1 = run_intake_pipeline(part1, close=False, settings=settings, db_path=db_path, run_id="sv_1")
    r2 = run_intake_pipeline(part2, close=True, settings=settings, db_path=db_path, run_id="sv_2")
    assert r1["view"]["state_version"] == 1
    assert r2["view"]["state_version"] == 2

    repo = StorageRepository(db_path)
    views = repo.get_incident_views(part2["case"]["incident_id"], call_id=part2["case"]["call_id"])
    assert views[0]["state_version"] == 2
    assert repo.replay_state(part2["case"]["call_id"], batch_id="sv_1")["state_version"] == 1
    assert repo.replay_state(part2["case"]["call_id"], batch_id="sv_2")["state_version"] == 2


def test_audio_speaker_alignment_and_cli_wav_error_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fire_dispatch_agent.cli import main
    from fire_dispatch_agent.intake.audio import align_speaker_id

    segments = [(0.0, 2.5, "SPK_00"), (2.6, 8.0, "SPK_01")]
    assert align_speaker_id(0.2, 2.0, segments) == "SPK_00"
    assert align_speaker_id(2.2, 6.0, segments) == "SPK_01"
    assert align_speaker_id(9.0, 10.0, segments) is None
    assert align_speaker_id(0.0, 2.0, None) is None

    wav_path = tmp_path / "call_sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)

    # With default FDA_ASR_BACKEND=none, CLI returns exit code 1 with clear ASR hint
    rc = main(["intake", str(wav_path), "--db", str(tmp_path / "wav.sqlite3")])
    assert rc == 1
    assert "FDA_ASR_BACKEND=none" in capsys.readouterr().err


def test_rows_schema_uses_defs_and_keeps_serialized_size_compact() -> None:
    from fire_dispatch_agent.intake.proposal import ROWS_SCHEMA, check_schema
    from fire_dispatch_agent.json_utils import StrictValidator

    assert "$defs" in ROWS_SCHEMA
    serialized = json.dumps(ROWS_SCHEMA, ensure_ascii=False, separators=(",", ":"))
    assert len(serialized) < 12_500  # shrunk ~38% from 19,145 chars via $defs factoring

    sample = {
        "transport_version": "extract_rows.1",
        "subjects": [
            {
                "key": "s1",
                "subject_type": "event",
                "label": "事件",
                "parent_key": None,
                "evidence_turn_ids": ["T1"],
            }
        ],
        "items": [],
        "issues": [{"code": "NO_EXTRACTABLE_CONTENT", "description": "空", "refs": []}],
    }
    StrictValidator(ROWS_SCHEMA).validate(sample)
    check_schema(sample, ROWS_SCHEMA)
