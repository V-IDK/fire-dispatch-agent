"""Unit tests for the 3-tier deterministic command router (`command/router.py`)."""

from __future__ import annotations

from fire_dispatch_agent.command.router import (
    CommandRouter,
    GuideQuestionMatcher,
    ScenarioRegistry,
    bigram_dice_similarity,
)
from fire_dispatch_agent.command.skill_loader import SkillSectionLoader
from fire_dispatch_agent.config import detect_project_root
from fire_dispatch_agent.knowledge import LocalHybridRetriever


def _build_router() -> CommandRouter:
    root = detect_project_root()
    skill_loader = SkillSectionLoader(root / "configs" / "skills")
    registry = ScenarioRegistry(root / "configs" / "scenarios")
    matcher = GuideQuestionMatcher(
        skill_loader,
        registry,
        guide_skill="command-guide",
        min_similarity=0.45,
    )
    retriever = LocalHybridRetriever(root / "data" / "knowledge")
    return CommandRouter(
        scenario_registry=registry,
        guide_matcher=matcher,
        retriever=retriever,
    )


def test_tier1_yaml_scenario_scoring_and_priority_and_exclusions() -> None:
    router = _build_router()

    # Critical priority wins for 3-year fire trend analysis
    r_trend = router.route("研判近三年火灾高发区域和高发时段分布")
    assert r_trend.tier == "yaml_scenario"
    assert r_trend.scenario is not None
    assert r_trend.scenario.id == "fire-trend-analysis"
    assert r_trend.scenario.is_critical is True

    # Exclude terms prevent critical scenario from stealing active-incident queries
    r_alarm = router.route("这起警情被困人数核实了吗？报警人原话怎么说？")
    assert r_alarm.tier == "yaml_scenario"
    assert r_alarm.scenario is not None
    assert r_alarm.scenario.id == "incident-command-inquiry"

    # Operations QA wins for station readiness & special trucks
    r_ops = router.route("哪些消防站人员在位不足？")
    assert r_ops.tier == "yaml_scenario"
    assert r_ops.scenario is not None
    assert r_ops.scenario.id == "command-operations-qa"


def test_tier2_bigram_canonical_question_matcher_fallback() -> None:
    router = _build_router()
    # "现场现在处于什么阶段？" has no strong keywords (score < 40) -> falls back cleanly to Tier 2!
    r_stage = router.route("现场现在处于什么阶段？")
    assert r_stage.tier == "bigram_guide"
    assert r_stage.scenario is not None
    assert r_stage.scenario.id == "incident-command-inquiry"
    assert r_stage.score >= 0.45
    assert r_stage.section_key is not None and "快速掌握" in r_stage.section_key

    assert bigram_dice_similarity("abc", "abc") == 1.0
    assert bigram_dice_similarity("", "abc") == 0.0
    assert 0.0 < bigram_dice_similarity("现场现在处于什么阶段", "现在处于什么阶段") <= 1.0


def test_tier3_local_hybrid_kb_fallback() -> None:
    router = _build_router()
    # Pure domain policy question with no scenario keywords -> falls back to Tier 3 KB DOC_QA
    r_kb = router.route("锂电池充电起火毒烟如何降温防止热失控复燃？")
    assert r_kb.tier == "kb_fallback"
    assert r_kb.kb_result is not None
    assert r_kb.kb_result["success"] is True
    assert r_kb.kb_result["intent"] == "DOC_QA"


def test_normal_priority_yaml_scenario_is_reachable_after_tier2(tmp_path) -> None:
    import shutil

    root = detect_project_root()
    scen_dir = tmp_path / "scenarios"
    shutil.copytree(root / "configs" / "scenarios", scen_dir)
    (scen_dir / "custom-normal.yaml").write_text(
        "\n".join(
            [
                "id: custom-normal-drill",
                "name: 常规演练统计",
                "enabled: true",
                "priority: normal",
                "match:",
                "  minScore: 40",
                "  strong:",
                "    - 季度拉动考核",
                "  normal:",
                "    - 达标",
            ]
        ),
        encoding="utf-8",
    )
    registry = ScenarioRegistry(scen_dir)
    skill_loader = SkillSectionLoader(root / "configs" / "skills")
    matcher = GuideQuestionMatcher(skill_loader, registry)
    retriever = LocalHybridRetriever(root / "data" / "knowledge")
    router = CommandRouter(
        scenario_registry=registry,
        guide_matcher=matcher,
        retriever=retriever,
    )

    decision = router.route("本季度拉动考核是否达标？")
    assert decision.tier == "yaml_scenario"
    assert decision.scenario is not None
    assert decision.scenario.id == "custom-normal-drill"
    assert decision.scenario.is_high_priority is False
