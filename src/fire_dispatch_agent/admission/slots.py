"""23-slot firefighting domain definitions and anti-hallucination red-line validator."""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from fire_dispatch_agent.config import detect_project_root

CASUALTY_OR_PERSON_COUNT_SLOTS = frozenset(
    {
        "trapped_count",
        "inside_count",
        "evacuated_count",
        "rescued_count",
        "civilian_injured_count",
        "civilian_dead_count",
        "team_injured_count",
        "team_dead_count",
    }
)
CIVILIAN_CASUALTY_SLOTS = frozenset({"civilian_injured_count", "civilian_dead_count"})
TEAM_CASUALTY_SLOTS = frozenset({"team_injured_count", "team_dead_count"})

INITIAL_RELATION_SLOT_MAP: dict[str, str] = {
    "initial.trapped_count": "trapped_count",
    "initial.injured_count": "civilian_injured_count",
    "initial.location": "incident_address",
    "initial.incident": "event_type",
}

_ZERO_EVIDENCE_RE = re.compile(
    r"(?:^|[^\d.])0(?![\d.])|零|没有(?:人|受伤|伤亡|被困|死亡)|无(?:人|伤亡|人员伤亡|被困|受伤|死亡)|没人",
    re.IGNORECASE,
)
_SMOKE_ONLY_RE = re.compile(r"冒烟|烟雾|黑烟|白烟|浓烟|焦糊味")
_FIRE_CONFIRMED_QUOTE_RE = re.compile(r"明火|着火|起火|火苗|大火|燃烧|火光|火焰|失火")
_CONFIRMED_FIRE_VALUE_RE = re.compile(r"已确认火灾|火灾扑救|明火火灾|确认起火")
_TEAM_WORDS_RE = re.compile(r"消防员|指战员|消防队员|救援队员|队伍|中队|消防站人员")
_CIVILIAN_WORDS_RE = re.compile(r"群众|居民|住户|路人|老人|小孩|工人|店员|市民|业主")


@dataclass(frozen=True)
class SlotRule:
    slot: str
    subject_types: tuple[str, ...]
    value_type: str
    minimum: int | None
    maximum: int | None
    unit: str


@lru_cache(maxsize=8)
def load_field_definitions(csv_path: Path | None = None) -> dict[str, SlotRule]:
    """Load the 23-slot field dictionary from `configs/field_definitions.csv`."""
    path = (
        Path(csv_path).resolve()
        if csv_path is not None
        else (detect_project_root() / "configs" / "field_definitions.csv").resolve()
    )
    rules: dict[str, SlotRule] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            slot = row["slot"].strip()
            rules[slot] = SlotRule(
                slot=slot,
                subject_types=tuple(
                    p.strip() for p in row["subject_types"].split("|") if p.strip()
                ),
                value_type=row["value_type"].strip(),
                minimum=int(row["minimum"]) if row["minimum"].strip() else None,
                maximum=int(row["maximum"]) if row["maximum"].strip() else None,
                unit=row["unit"].strip(),
            )
    return rules


def resolve_slot_name(
    relation: str, *, rules: Mapping[str, SlotRule] | None = None
) -> tuple[str | None, bool]:
    dictionary = rules if rules is not None else load_field_definitions()
    if relation in dictionary:
        return relation, False
    mapped = INITIAL_RELATION_SLOT_MAP.get(relation)
    return (mapped, True) if (mapped and mapped in dictionary) else (None, False)


def validate_slot_redlines(
    slot: str,
    *,
    subject_type: str | None = None,
    normalized_value: Any = None,
    raw_value: str | None = None,
    polarity: str = "positive",
    epistemic: str = "asserted",
    speech_act: str = "statement",
    quotes: list[str] | None = None,
    check_subject_type: bool = True,
    rules: Mapping[str, SlotRule] | None = None,
) -> list[str]:
    """Check 23-slot domain anti-hallucination red lines on LLM-extracted values."""
    dictionary = rules if rules is not None else load_field_definitions()
    rule = dictionary.get(slot)
    if rule is None:
        return []

    violations: list[str] = []
    quote = " ".join(q for q in (quotes or []) if isinstance(q, str)) or (raw_value or "")

    if check_subject_type and subject_type and subject_type not in rule.subject_types:
        if any(subject_type in r.subject_types for r in dictionary.values()):
            violations.append("slot_subject_type_mismatch")

    if epistemic == "explicit_unknown" and normalized_value is not None:
        violations.append("explicit_unknown_has_value")

    if normalized_value is not None:
        if rule.value_type == "text" and not isinstance(normalized_value, str):
            violations.append("slot_value_type_mismatch")
        elif rule.value_type == "boolean" and type(normalized_value) is not bool:
            violations.append("slot_value_type_mismatch")
        elif rule.value_type == "integer_or_range":
            bounds: list[int] = []
            if type(normalized_value) is int:
                bounds = [normalized_value]
            elif (
                isinstance(normalized_value, Mapping)
                and normalized_value.get("kind") == "range"
                and type(normalized_value.get("min")) is int
                and type(normalized_value.get("max")) is int
            ):
                if normalized_value["min"] > normalized_value["max"]:
                    violations.append("slot_range_inverted")
                if rule.unit and normalized_value.get("unit") != rule.unit:
                    violations.append("slot_range_unit_mismatch")
                bounds = [normalized_value["min"], normalized_value["max"]]
            else:
                violations.append("slot_value_type_mismatch")
            for b in bounds:
                if rule.minimum is not None and b < rule.minimum:
                    violations.append("slot_value_below_minimum")
                if rule.maximum is not None and b > rule.maximum:
                    violations.append("slot_value_above_maximum")

    if slot in CASUALTY_OR_PERSON_COUNT_SLOTS and normalized_value == 0:
        if not quote or not _ZERO_EVIDENCE_RE.search(quote):
            violations.append("unfounded_zero_count")

    if slot == "event_type" and isinstance(normalized_value, str):
        if _CONFIRMED_FIRE_VALUE_RE.search(normalized_value) and (
            _SMOKE_ONLY_RE.search(quote) and not _FIRE_CONFIRMED_QUOTE_RE.search(quote)
        ):
            violations.append("inferred_confirmed_fire_from_smoke")

    if (
        slot == "trapped_status"
        and type(normalized_value) is bool
        and polarity == "negative"
        and normalized_value is False
    ):
        violations.append("double_negation_polarity")

    if slot in CIVILIAN_CASUALTY_SLOTS and (
        subject_type == "response_team"
        or (quote and _TEAM_WORDS_RE.search(quote) and not _CIVILIAN_WORDS_RE.search(quote))
    ):
        violations.append("civilian_team_casualty_mix")
    if slot in TEAM_CASUALTY_SLOTS and (
        subject_type in {"civilian", "trapped_person", "inside_person", "evacuated_person"}
        or (quote and _CIVILIAN_WORDS_RE.search(quote) and not _TEAM_WORDS_RE.search(quote))
    ):
        violations.append("civilian_team_casualty_mix")

    if slot == "evacuation_status" and speech_act == "instruction":
        violations.append("instruction_treated_as_completed_evacuation")

    return list(dict.fromkeys(violations))
