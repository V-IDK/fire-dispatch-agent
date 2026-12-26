"""3-tier deterministic command router: YAML scoring -> bigram matcher -> local hybrid KB.

Combines `ScenarioDefinition`, `ScenarioRegistry`, and `GuideQuestionMatcher`:
- Tier 1: YAML scenario scoring (`strong=+30`, `normal=+10`, hard `exclude`, `critical=+1000`
  or `high=+100` priority bonus only when `strong_hits > 0`, threshold `minScore` default 40)
- Tier 2: Character-bigram Dice similarity (`>= 0.45`) against `SKILL.md` `### 问...` headings
  and `典型问法：...` variants, routing by owning `guideSections`
- Tier 3: Pure-Python local hybrid KB fallback (`DATA_QUERY` / `DOC_QA` / `BOTH` / `NONE`)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from fire_dispatch_agent.command.skill_loader import SkillSectionLoader
from fire_dispatch_agent.knowledge.retriever import LocalHybridRetriever

STRONG_WEIGHT = 30
NORMAL_WEIGHT = 10
BONUS_CRITICAL = 1000
BONUS_HIGH = 100

_NORMALIZE_RE = re.compile(r"[^\u4e00-\u9fa5a-z0-9]+")


def normalize_query(text: str) -> str:
    """Keep only Chinese characters, lowercase ASCII letters, and digits."""
    return _NORMALIZE_RE.sub("", text.lower())


def bigram_dice_similarity(a: str, b: str) -> float:
    """Compute character-bigram multiset Dice similarity in `[0.0, 1.0]`."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 0.0
    grams_a = Counter(a[i : i + 2] for i in range(len(a) - 1))
    grams_b = Counter(b[i : i + 2] for i in range(len(b) - 1))
    common = sum((grams_a & grams_b).values())
    total = (len(a) - 1) + (len(b) - 1)
    return (2.0 * common) / total


@dataclass(frozen=True)
class SqlTemplateEntry:
    id: str
    purpose: str
    sql: str


@dataclass(frozen=True)
class ScenarioDefinition:
    id: str
    name: str
    enabled: bool = True
    priority: str = "normal"
    database: str = "sandbox"
    result_type: str = "list"
    description: str = ""
    execution_mode: str = "attr"
    guide_skill: str = ""
    guide_sections: tuple[str, ...] = ()
    min_score: int = 40
    strong: tuple[str, ...] = ()
    normal: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    sqls: tuple[SqlTemplateEntry, ...] = ()
    answer_guide: tuple[str, ...] = ()

    @property
    def is_critical(self) -> bool:
        return self.priority.lower() == "critical"

    @property
    def is_high_priority(self) -> bool:
        return self.priority.lower() in {"high", "critical"}

    @property
    def is_alarm_mode(self) -> bool:
        return self.execution_mode.lower() == "alarm"

    @property
    def priority_bonus(self) -> int:
        if self.is_critical:
            return BONUS_CRITICAL
        if self.is_high_priority:
            return BONUS_HIGH
        return 0

    def match(self, query: str) -> ScenarioMatch | None:
        if not self.enabled or not query or not query.strip():
            return None
        q = query.lower()
        for term in self.exclude:
            if term.lower() in q:
                return None

        score = 0
        strong_hits = 0
        hits: list[str] = []
        for term in self.strong:
            if term.lower() in q:
                score += STRONG_WEIGHT
                strong_hits += 1
                hits.append(term)
        for term in self.normal:
            if term.lower() in q:
                score += NORMAL_WEIGHT
                hits.append(term)

        if strong_hits > 0:
            score += self.priority_bonus

        if score < self.min_score:
            return None
        return ScenarioMatch(scenario=self, score=score, hits=tuple(hits))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScenarioDefinition:
        match_cfg = data.get("match") if isinstance(data.get("match"), dict) else {}
        sql_entries = tuple(
            SqlTemplateEntry(
                id=str(item.get("id") or "default").strip(),
                purpose=str(item.get("purpose") or "").strip(),
                sql=str(item.get("sql") or "").strip(),
            )
            for item in (data.get("sqls") or [])
            if isinstance(item, dict) and str(item.get("sql") or "").strip()
        )
        return cls(
            id=str(data.get("id") or "").strip(),
            name=str(data.get("name") or data.get("id") or "").strip(),
            enabled=bool(data.get("enabled", True)),
            priority=str(data.get("priority") or "normal").strip(),
            database=str(data.get("database") or "sandbox").strip(),
            result_type=str(data.get("resultType") or "list").strip(),
            description=str(data.get("description") or "").strip(),
            execution_mode=str(data.get("executionMode") or "attr").strip(),
            guide_skill=str(data.get("guideSkill") or "").strip(),
            guide_sections=tuple(
                str(s).strip() for s in (data.get("guideSections") or []) if str(s).strip()
            ),
            min_score=int(match_cfg.get("minScore", 40)),
            strong=tuple(str(s).strip() for s in (match_cfg.get("strong") or []) if str(s).strip()),
            normal=tuple(str(s).strip() for s in (match_cfg.get("normal") or []) if str(s).strip()),
            exclude=tuple(
                str(s).strip() for s in (match_cfg.get("exclude") or []) if str(s).strip()
            ),
            rules=tuple(str(s).strip() for s in (data.get("rules") or []) if str(s).strip()),
            sqls=sql_entries,
            answer_guide=tuple(
                str(s).strip() for s in (data.get("answerGuide") or []) if str(s).strip()
            ),
        )


@dataclass(frozen=True)
class ScenarioMatch:
    scenario: ScenarioDefinition
    score: int
    hits: tuple[str, ...]
    section_key: str | None = None
    question_label: str | None = None


@dataclass(frozen=True)
class CanonicalQuestionEntry:
    label: str
    chapter: str
    match_texts: tuple[str, ...]


@dataclass
class RouteDecision:
    tier: str  # "yaml_scenario" | "bigram_guide" | "kb_fallback"
    scenario: ScenarioDefinition | None = None
    score: float = 0.0
    hits: list[str] = field(default_factory=list)
    section_key: str | None = None
    question_label: str | None = None
    kb_result: dict[str, Any] | None = None


class ScenarioRegistry:
    """Loads `configs/scenarios/*.yaml` and scores natural-language command queries."""

    def __init__(self, scenarios_dir: str | Path) -> None:
        self.scenarios_dir = Path(scenarios_dir).resolve()
        self.scenarios: list[ScenarioDefinition] = []
        self.reload()

    def reload(self) -> None:
        self.scenarios = []
        if not self.scenarios_dir.is_dir():
            return
        for path in sorted(self.scenarios_dir.iterdir()):
            if path.suffix.lower() not in {".yaml", ".yml"} or not path.is_file():
                continue
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                continue
            definition = ScenarioDefinition.from_dict(loaded)
            if definition.id and definition.enabled:
                self.scenarios.append(definition)

    def match(self, query: str) -> ScenarioMatch | None:
        best: ScenarioMatch | None = None
        for scenario in self.scenarios:
            res = scenario.match(query)
            if res is not None and (best is None or res.score > best.score):
                best = res
        return best

    def match_high_priority(self, query: str) -> ScenarioMatch | None:
        res = self.match(query)
        return res if (res is not None and res.scenario.is_high_priority) else None

    def find_by_id(self, scenario_id: str) -> ScenarioDefinition | None:
        for sc in self.scenarios:
            if sc.id.lower() == scenario_id.strip().lower():
                return sc
        return None

    def find_by_guide_skill(self, guide_skill: str) -> ScenarioDefinition | None:
        for sc in self.scenarios:
            if sc.guide_skill == guide_skill:
                return sc
        return None

    def find_scenario_sql(self, scenario_id: str | None, sql_id: str) -> str | None:
        if not scenario_id or not sql_id:
            return None
        sc = self.find_by_id(scenario_id)
        if sc is None:
            return None
        for entry in sc.sqls:
            if entry.id.lower() == sql_id.strip().lower():
                return entry.sql
        return None


class GuideQuestionMatcher:
    """Tier-2 deterministic character-bigram Dice similarity matcher over `SKILL.md`."""

    def __init__(
        self,
        skill_loader: SkillSectionLoader,
        scenario_registry: ScenarioRegistry,
        *,
        guide_skill: str = "command-guide",
        min_similarity: float = 0.45,
    ) -> None:
        self.skill_loader = skill_loader
        self.scenario_registry = scenario_registry
        self.guide_skill = guide_skill
        self.min_similarity = min_similarity

    def load_entries(self) -> list[CanonicalQuestionEntry]:
        entries: list[CanonicalQuestionEntry] = []
        sections = self.skill_loader.sections(self.guide_skill)
        for sec in sections[1:]:
            chapter = sec.title
            phrases: list[str] = []
            for raw_line in sec.content.splitlines():
                trimmed = raw_line.strip()
                if trimmed.startswith("### 问"):
                    # Keep full canonical text after "### " and also strip leading "问 N："
                    full_heading = trimmed[4:].strip()
                    clean_question = re.sub(r"^问\s*\d+\s*[：:]\s*", "", full_heading).strip()
                    phrases = [full_heading]
                    if clean_question and clean_question != full_heading:
                        phrases.append(clean_question)
                    entries.append(
                        CanonicalQuestionEntry(
                            label=full_heading,
                            chapter=chapter,
                            match_texts=tuple(phrases),
                        )
                    )
                elif trimmed.startswith("典型问法") and entries:
                    sep = trimmed.find("：")
                    if sep < 0:
                        sep = trimmed.find(":")
                    if sep >= 0 and sep + 1 < len(trimmed):
                        extra = [
                            p.strip()
                            for p in re.split(r"[／/|、]", trimmed[sep + 1 :])
                            if p.strip()
                        ]
                        prev = entries[-1]
                        entries[-1] = CanonicalQuestionEntry(
                            label=prev.label,
                            chapter=prev.chapter,
                            match_texts=tuple(dict.fromkeys([*prev.match_texts, *extra])),
                        )
                elif not trimmed:
                    phrases = []
        return entries

    def _resolve_scenario(self, chapter: str) -> ScenarioDefinition | None:
        first_alarm: ScenarioDefinition | None = None
        for sc in self.scenario_registry.scenarios:
            if sc.guide_skill != self.guide_skill:
                continue
            if not any(key in chapter for key in sc.guide_sections):
                continue
            if not sc.is_alarm_mode:
                return sc
            if first_alarm is None:
                first_alarm = sc
        return first_alarm

    def match(self, query: str) -> ScenarioMatch | None:
        if not query or not query.strip():
            return None
        nq = normalize_query(query)
        if len(nq) < 4:
            return None

        best_entry: CanonicalQuestionEntry | None = None
        best_sim = 0.0
        for entry in self.load_entries():
            for text in entry.match_texts:
                sim = bigram_dice_similarity(nq, normalize_query(text))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry

        if best_entry is None or best_sim < self.min_similarity:
            return None

        scenario = self._resolve_scenario(best_entry.chapter)
        if scenario is None:
            return None
        return ScenarioMatch(
            scenario=scenario,
            score=round(best_sim * 100),
            hits=(f"指南母问题「{best_entry.label}」",),
            section_key=best_entry.chapter,
            question_label=best_entry.label,
        )


class CommandRouter:
    """Unified 3-tier deterministic router: YAML -> Bigram Guide -> Local Hybrid KB."""

    def __init__(
        self,
        *,
        scenario_registry: ScenarioRegistry,
        guide_matcher: GuideQuestionMatcher,
        retriever: LocalHybridRetriever,
    ) -> None:
        self.scenario_registry = scenario_registry
        self.guide_matcher = guide_matcher
        self.retriever = retriever

    def route(self, query: str) -> RouteDecision:
        # Tier 1: High-priority YAML scenario scoring
        tier1 = self.scenario_registry.match_high_priority(query)
        if tier1 is not None:
            return RouteDecision(
                tier="yaml_scenario",
                scenario=tier1.scenario,
                score=float(tier1.score),
                hits=list(tier1.hits),
                section_key=tier1.section_key,
            )

        # Tier 2: Character-bigram Dice similarity against SKILL.md canonical questions (>= 0.45)
        tier2 = self.guide_matcher.match(query)
        if tier2 is not None:
            return RouteDecision(
                tier="bigram_guide",
                scenario=tier2.scenario,
                score=round(tier2.score / 100.0, 4),
                hits=list(tier2.hits),
                section_key=tier2.section_key,
                question_label=tier2.question_label,
            )

        # Tier 1b: Normal-priority YAML scenarios (reachable when high/critical & bigram miss)
        tier1_normal = self.scenario_registry.match(query)
        if tier1_normal is not None:
            return RouteDecision(
                tier="yaml_scenario",
                scenario=tier1_normal.scenario,
                score=float(tier1_normal.score),
                hits=list(tier1_normal.hits),
                section_key=tier1_normal.section_key,
            )

        # Tier 3: Pure-Python local hybrid KB fallback
        kb_res = self.retriever.retrieve_dual_intent(query)
        return RouteDecision(
            tier="kb_fallback",
            scenario=None,
            score=0.0,
            hits=[],
            kb_result=kb_res,
        )
