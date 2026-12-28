"""3-tier deterministic command router: YAML scoring -> bigram matcher -> local hybrid KB."""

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


def _str_tuple(raw: Any) -> tuple[str, ...]:
    return tuple(s for item in (raw or ()) if (s := str(item).strip()))


def normalize_query(text: str) -> str:
    return _NORMALIZE_RE.sub("", text.lower())


def bigram_dice_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ga = Counter(a[i : i + 2] for i in range(len(a) - 1))
    gb = Counter(b[i : i + 2] for i in range(len(b) - 1))
    return (2.0 * sum((ga & gb).values())) / ((len(a) - 1) + (len(b) - 1))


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

    def match(self, query: str) -> ScenarioMatch | None:
        if not self.enabled or not query or not query.strip():
            return None
        q = query.lower()
        if any(term.lower() in q for term in self.exclude):
            return None
        score, strong_hits, hits = 0, 0, []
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
            score += (
                BONUS_CRITICAL if self.is_critical else (BONUS_HIGH if self.is_high_priority else 0)
            )
        return (
            ScenarioMatch(scenario=self, score=score, hits=tuple(hits))
            if score >= self.min_score
            else None
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScenarioDefinition:
        m = data.get("match") if isinstance(data.get("match"), dict) else {}
        sqls = tuple(
            SqlTemplateEntry(
                id=str(i.get("id") or "default").strip(),
                purpose=str(i.get("purpose") or "").strip(),
                sql=str(i.get("sql") or "").strip(),
            )
            for i in (data.get("sqls") or [])
            if isinstance(i, dict) and str(i.get("sql") or "").strip()
        )
        return cls(
            id=str(data.get("id") or "").strip(),
            name=str(data.get("name") or data.get("id") or "").strip(),
            enabled=bool(data.get("enabled", True)),
            priority=str(data.get("priority") or "normal").strip(),
            execution_mode=str(data.get("executionMode") or "attr").strip(),
            guide_skill=str(data.get("guideSkill") or "").strip(),
            guide_sections=_str_tuple(data.get("guideSections")),
            min_score=int(m.get("minScore", 40)),
            strong=_str_tuple(m.get("strong")),
            normal=_str_tuple(m.get("normal")),
            exclude=_str_tuple(m.get("exclude")),
            rules=_str_tuple(data.get("rules")),
            sqls=sqls,
            answer_guide=_str_tuple(data.get("answerGuide")),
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
            if path.suffix.lower() in {".yaml", ".yml"} and path.is_file():
                loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
                if (
                    isinstance(loaded, dict)
                    and (defn := ScenarioDefinition.from_dict(loaded)).id
                    and defn.enabled
                ):
                    self.scenarios.append(defn)

    def match(self, query: str) -> ScenarioMatch | None:
        best: ScenarioMatch | None = None
        for sc in self.scenarios:
            if (res := sc.match(query)) is not None and (best is None or res.score > best.score):
                best = res
        return best

    def find_by_id(self, scenario_id: str) -> ScenarioDefinition | None:
        key = scenario_id.strip().lower()
        return next((sc for sc in self.scenarios if sc.id.lower() == key), None)

    def find_scenario_sql(self, scenario_id: str | None, sql_id: str) -> str | None:
        if not scenario_id or not sql_id or (sc := self.find_by_id(scenario_id)) is None:
            return None
        key = sql_id.strip().lower()
        return next((e.sql for e in sc.sqls if e.id.lower() == key), None)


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
        for sec in self.skill_loader.sections(self.guide_skill)[1:]:
            for line in sec.content.splitlines():
                trimmed = line.strip()
                if trimmed.startswith("### 问"):
                    heading = trimmed[4:].strip()
                    clean = re.sub(r"^问\s*\d+\s*[：:]\s*", "", heading).strip()
                    entries.append(
                        CanonicalQuestionEntry(
                            label=heading,
                            chapter=sec.title,
                            match_texts=(heading, clean)
                            if clean and clean != heading
                            else (heading,),
                        )
                    )
                elif trimmed.startswith("典型问法") and entries:
                    sep = trimmed.find("：") if "：" in trimmed else trimmed.find(":")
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
        return entries

    def _resolve_scenario(self, chapter: str) -> ScenarioDefinition | None:
        first_alarm = None
        for sc in self.scenario_registry.scenarios:
            if sc.guide_skill == self.guide_skill and any(k in chapter for k in sc.guide_sections):
                if not sc.is_alarm_mode:
                    return sc
                first_alarm = first_alarm or sc
        return first_alarm

    def match(self, query: str) -> ScenarioMatch | None:
        nq = normalize_query(query or "")
        if len(nq) < 4:
            return None
        best_entry, best_sim = None, 0.0
        for entry in self.load_entries():
            for txt in entry.match_texts:
                if (sim := bigram_dice_similarity(nq, normalize_query(txt))) > best_sim:
                    best_sim, best_entry = sim, entry
        if (
            best_entry is None
            or best_sim < self.min_similarity
            or (sc := self._resolve_scenario(best_entry.chapter)) is None
        ):
            return None
        return ScenarioMatch(
            scenario=sc,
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
        tier1 = self.scenario_registry.match(query)
        if tier1 is not None and tier1.scenario.is_high_priority:
            return RouteDecision(
                tier="yaml_scenario",
                scenario=tier1.scenario,
                score=float(tier1.score),
                hits=list(tier1.hits),
                section_key=tier1.section_key,
            )
        if (tier2 := self.guide_matcher.match(query)) is not None:
            return RouteDecision(
                tier="bigram_guide",
                scenario=tier2.scenario,
                score=round(tier2.score / 100.0, 4),
                hits=list(tier2.hits),
                section_key=tier2.section_key,
                question_label=tier2.question_label,
            )
        if tier1 is not None:
            return RouteDecision(
                tier="yaml_scenario",
                scenario=tier1.scenario,
                score=float(tier1.score),
                hits=list(tier1.hits),
                section_key=tier1.section_key,
            )
        return RouteDecision(
            tier="kb_fallback", kb_result=self.retriever.retrieve_dual_intent(query)
        )
