"""Unit and integration tests for the unified `fda` CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fire_dispatch_agent.cli import main
from fire_dispatch_agent.config import detect_project_root

FIXTURES_DIR = detect_project_root() / "data" / "fixtures"


def test_cli_seed_intake_chat_and_replay_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_unified.sqlite3"

    # 1. fda seed --json
    assert main(["seed", "--db", str(db_path), "--json"]) == 0
    seed_out = json.loads(capsys.readouterr().out)
    assert seed_out["status"] == "ok"
    assert Path(seed_out["db_path"]).is_file()

    # 2. fda intake <fixture> --json
    fixture = FIXTURES_DIR / "call_social_waterlogging.json"
    assert main(["intake", str(fixture), "--db", str(db_path), "--mode", "offline", "--json"]) == 0
    intake_out = json.loads(capsys.readouterr().out)
    assert intake_out["incident_id"] == "INC_SYN_2026_0002"
    assert intake_out["report"]["template_id"] == "T005"

    # 3. fda chat <query> --incident-id ... --json
    assert (
        main(
            [
                "chat",
                "这起警情周边500米有哪些消火栓？",
                "--incident-id",
                "INC_SYN_2026_0001",
                "--db",
                str(db_path),
                "--mode",
                "offline",
                "--json",
            ]
        )
        == 0
    )
    chat_out = json.loads(capsys.readouterr().out)
    assert chat_out["incident_id"] == "INC_SYN_2026_0001"
    assert "消火栓" in chat_out["answer"]
    assert len(chat_out["result_sets"]) >= 1

    # 4. fda replay --json on a fresh DB
    replay_db = tmp_path / "cli_replay.sqlite3"
    assert main(["replay", "--db", str(replay_db), "--json"]) == 0
    replay_out = json.loads(capsys.readouterr().out)
    assert replay_out["mode"] == "offline"
    assert replay_out["upstream"]["incident_id"] == "INC_SYN_2026_0001"
    assert replay_out["upstream"]["report"]["template_id"] == "T001"
    assert len(replay_out["downstream_qa"]) == 3
    assert replay_out["downstream_qa"][0]["has_upstream_context"] is True
    assert replay_out["downstream_qa"][0]["group_message_count"] >= 2
    assert len(replay_out["downstream_qa"][2]["charts"]) >= 2


def test_cli_replay_plain_text_and_missing_file_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "cli_plain.sqlite3"
    assert main(["replay", "--db", str(db_path)]) == 0
    out = capsys.readouterr().out
    assert "End-to-End Offline Replay" in out
    assert "上游报警人原话" in out
    assert "重点待核" in out

    # Missing fixture returns non-zero exit code
    rc = main(["intake", str(tmp_path / "missing.json"), "--db", str(db_path)])
    assert rc == 1
    assert "not found" in capsys.readouterr().err
