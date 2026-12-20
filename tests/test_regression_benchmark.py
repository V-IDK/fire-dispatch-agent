"""Automated offline regression benchmark suite (Phase 4.3 quality gate).

Verifies all core engineering invariants in `FDA_MODE=offline` with zero API keys:
1. 3-tier deterministic router accuracy across 12 representative Chinese queries.
2. 100% SQLite sandbox executability of every `sqlId` template in `SKILL.md` and
   `configs/scenarios/*.yaml`, paired with 100% AST blocking of adversarial SQL vectors.
3. Upstream anti-hallucination guarantees (exact char-level slices, `null != 0`,
   smoke != confirmed fire, district containment, replay hash verification, floor
   self-correction) across residential, social-rescue, and multi-segment fixtures.
4. End-to-end `incident_id` coupling between upstream admission/reporting and
   downstream Command Q&A + unretracted group-chat fusion.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fire_dispatch_agent.admission.contracts import canonical_hash
from fire_dispatch_agent.command.agent import CommandAgent
from fire_dispatch_agent.command.router import (
    CommandRouter,
    GuideQuestionMatcher,
    ScenarioRegistry,
)
from fire_dispatch_agent.command.skill_loader import SkillSectionLoader
from fire_dispatch_agent.command.sql_catalog import annotate_guide_sqls, bind_incident_parameters
from fire_dispatch_agent.command.sql_guard import (
    UnsafeSQLError,
    execute_readonly_sql,
    validate_readonly_sql,
)
from fire_dispatch_agent.config import Settings, detect_project_root
from fire_dispatch_agent.intake.pipeline import run_intake_pipeline
from fire_dispatch_agent.knowledge.retriever import LocalHybridRetriever
from fire_dispatch_agent.storage.repository import StorageRepository
from fire_dispatch_agent.storage.sandbox import seed_sandbox

ROOT = detect_project_root()
FIXTURES_DIR = ROOT / "data" / "fixtures"

ROUTER_BENCHMARK_CASES: list[tuple[str, str, str | None]] = [
    # Tier 1: YAML scenario matching (critical / high / exclusion / minScore)
    ("请分析明湖市近三年火灾警情趋势变化", "yaml_scenario", "fire-trend-analysis"),
    ("统计最近三年全市各类火灾起数同比走势", "yaml_scenario", "fire-trend-analysis"),
    ("这起警情现在什么情况？有哪些报警人原话？", "yaml_scenario", "incident-command-inquiry"),
    ("这起警情周边500米有哪些市政消火栓和水源？", "yaml_scenario", "incident-command-inquiry"),
    ("目前调派了哪些消防站的出动力量和车辆到场？", "yaml_scenario", "incident-command-inquiry"),
    ("这起警情的被困人数和现场最新反馈是什么？", "yaml_scenario", "incident-command-inquiry"),
    ("目前哪些消防站人员在位率不足？", "yaml_scenario", "command-operations-qa"),
    ("各行政区举高车和泡沫车配备情况如何？", "yaml_scenario", "command-operations-qa"),
    ("重点单位中哪些高风险单位近期未开展演练？", "yaml_scenario", "command-operations-qa"),
    ("本月哪个行政区警情环比增长最快？", "yaml_scenario", "command-operations-qa"),
    # Tier 2: Canonical question character-bigram fallback (>= 0.45)
    ("现场现在处于什么阶段？", "bigram_guide", "incident-command-inquiry"),
    # Tier 3: Local hybrid KB fallback (SOP / DOC_QA)
    ("锂电池充电起火毒烟如何降温防止热失控复燃？", "kb_fallback", None),
]


def _build_router() -> CommandRouter:
    registry = ScenarioRegistry(ROOT / "configs" / "scenarios")
    skill_loader = SkillSectionLoader(ROOT / "configs" / "skills")
    matcher = GuideQuestionMatcher(skill_loader, registry)
    retriever = LocalHybridRetriever(ROOT / "data" / "knowledge")
    return CommandRouter(
        scenario_registry=registry,
        guide_matcher=matcher,
        retriever=retriever,
    )


def test_benchmark_router_12_query_accuracy() -> None:
    router = _build_router()
    correct = 0
    failures: list[str] = []
    for query, expected_tier, expected_scenario in ROUTER_BENCHMARK_CASES:
        decision = router.route(query)
        actual_scenario = decision.scenario.id if decision.scenario else None
        if decision.tier == expected_tier and (
            expected_scenario is None or actual_scenario == expected_scenario
        ):
            correct += 1
        else:
            failures.append(
                f"{query!r}: expected ({expected_tier}, {expected_scenario}), "
                f"got ({decision.tier}, {actual_scenario})"
            )
    assert not failures, f"Router benchmark regressions ({correct}/12):\n" + "\n".join(failures)
    assert correct == len(ROUTER_BENCHMARK_CASES)


def test_benchmark_every_guide_and_scenario_sql_template_executes_cleanly(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "bench_templates.sqlite3")
    loader = SkillSectionLoader(ROOT / "configs" / "skills")
    annotated = annotate_guide_sqls(loader.load("command-guide"))
    assert len(annotated.sqls) >= 12

    # Every SQL block in SKILL.md must pass AST guard AND execute on the seeded sandbox
    for sql_id, raw_sql in annotated.sqls.items():
        bound_sql, params = bind_incident_parameters(raw_sql, "INC_SYN_2026_0001")
        res = execute_readonly_sql(db_path, bound_sql, params=params, max_rows=500)
        assert res.columns, f"Template {sql_id} returned no columns"

    # Every SQL template in YAML scenarios must also pass AST guard & execute cleanly
    registry = ScenarioRegistry(ROOT / "configs" / "scenarios")
    scenario_sql_count = 0
    for scenario in registry.scenarios:
        for entry in scenario.sqls:
            scenario_sql_count += 1
            bound_sql, params = bind_incident_parameters(entry.sql, "INC_SYN_2026_0001")
            res = execute_readonly_sql(db_path, bound_sql, params=params, max_rows=500)
            assert res.row_count >= 1, f"Scenario SQL {scenario.id}/{entry.id} returned 0 rows"
    assert scenario_sql_count >= 2


def test_benchmark_adversarial_sql_block_rate_is_100_percent() -> None:
    adversarial = [
        "DELETE FROM incidents",
        "UPDATE incidents SET status='closed'",
        "INSERT INTO hydrants VALUES ('H9','x',0,0,'正常',0.4)",
        "DROP TABLE admission_events",
        "PRAGMA table_info(incidents)",
        "ATTACH DATABASE '/tmp/x.db' AS x",
        "SELECT * FROM incidents; DROP TABLE fire_stations;",
        "WITH t AS (SELECT 1) UPDATE incidents SET status='x'",
        "SELECT load_extension('evil.so')",
        "VACUUM",
    ]
    blocked = 0
    for stmt in adversarial:
        with pytest.raises(UnsafeSQLError):
            validate_readonly_sql(stmt)
        blocked += 1
    assert blocked == len(adversarial)


def test_benchmark_upstream_anti_hallucination_and_e2e_bridge(tmp_path: Path) -> None:
    db_path = seed_sandbox(tmp_path / "bench_e2e.sqlite3")
    settings = Settings(_env_file=None, mode="offline", sandbox_db=db_path)
    repo = StorageRepository(db_path)

    # 1. Residential smoke call (T001)
    fire_task = json.loads(
        (FIXTURES_DIR / "call_fire_residential.json").read_text(encoding="utf-8")
    )
    fire_res = run_intake_pipeline(fire_task, close=True, settings=settings, db_path=db_path)
    assert fire_res["admission"]["receipt"]["committed"] is True
    replayed_fire = repo.replay_state(
        fire_res["call_id"],
        batch_id=fire_res["admission"]["receipt"]["batch_id"],
    )
    assert canonical_hash(replayed_fire) == canonical_hash(fire_res["admission"]["state"])
    assert fire_res["report"]["routing"]["template_id"] == "T001"
    assert fire_res["report"]["routing"]["category_name"] == "疑似火情"
    assert fire_res["report"]["routing"]["district"] == "东城区"
    # Caller said "好像有2个人被困...听不太清楚" -> value=2 with status=uncertain (NOT confirmed!)
    assert fire_res["report"]["fact_plan"]["fields"]["trapped_count"]["value"] == 2
    assert fire_res["report"]["fact_plan"]["fields"]["trapped_count"]["status"] == "uncertain"
    # Casualties were never mentioned -> MUST stay None (never coerced to 0)
    assert fire_res["report"]["fact_plan"]["fields"]["injured_count"]["value"] is None
    assert fire_res["report"]["fact_plan"]["fields"]["injured_count"]["status"] == "not_stated"
    # Floor self-correction ("刚才看错了，是5楼，不是4楼。") must set admitted incident_floor=5
    floor_facts = [
        f for f in fire_res["view"]["current_facts"] if f.get("relation") == "incident_floor"
    ]
    assert floor_facts and floor_facts[0]["proposed_value"] == 5

    # Verify 100% character-slice accuracy & speaker-role consistency across admitted evidence
    turns_by_id = {t["turn_id"]: t for t in fire_res["task_input"]["turns"]}
    evidence = fire_res["view"]["evidence"]
    assert len(evidence) >= 4
    for ev in evidence:
        turn = turns_by_id[ev["turn_id"]]
        assert 0 <= ev["start"] < ev["end"] <= len(turn["text"])
        assert turn["text"][ev["start"] : ev["end"]] == ev["quote"]
        assert ev["source_kind"] == turn["role"]

    # 2. Social rescue waterlogging call (T005)
    water_task = json.loads(
        (FIXTURES_DIR / "call_social_waterlogging.json").read_text(encoding="utf-8")
    )
    water_res = run_intake_pipeline(water_task, close=True, settings=settings, db_path=db_path)
    assert water_res["admission"]["receipt"]["committed"] is True
    assert water_res["report"]["routing"]["template_id"] == "T005"
    assert water_res["report"]["routing"]["district"] == "滨江区"

    # 3. Multi-segment call (append-only prefix check + closing T001 report)
    part1 = json.loads((FIXTURES_DIR / "call_multisegment_part1.json").read_text(encoding="utf-8"))
    part2 = json.loads((FIXTURES_DIR / "call_multisegment_part2.json").read_text(encoding="utf-8"))
    r1 = run_intake_pipeline(part1, close=False, settings=settings, db_path=db_path)
    r2 = run_intake_pipeline(part2, close=True, settings=settings, db_path=db_path)
    assert r1["admission"]["receipt"]["committed"] is True
    assert r2["admission"]["receipt"]["committed"] is True
    assert r2["report"] is not None

    # 4. Downstream CommandAgent bridges upstream quotes & excludes retracted group messages
    agent = CommandAgent(settings=settings, db_path=db_path)
    qa = agent.ask(
        "这起警情现在被困人数核实了吗？报警人原话怎么说的？",
        incident_id="INC_SYN_2026_0001",
    )
    assert qa.upstream_context is not None
    assert qa.upstream_context["has_upstream_view"] is True
    assert "好像有2个人被困在楼道里" in qa.answer
    assert "重点待核" in qa.answer
    assert "误报" not in qa.answer
