"""Numeric (Arabic + Chinese), evidence-slice, and district-in-address report verifiers."""

from __future__ import annotations

import re
from typing import Any

INITIAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("alarm_time", "接报时间"),
    ("location", "接报地点"),
    ("incident", "警情描述"),
    ("trapped_count", "被困人数"),
    ("injured_count", "受伤人数"),
    ("occupancy", "人员在场情况"),
    ("dispatch_force", "出动力量"),
    ("contact", "处置沟通"),
    ("arrival", "到场情况"),
)

COUNT_FIELDS = frozenset({"trapped_count", "injured_count"})
REPORT_RELATION_PREFIX = "initial."
AUTO_INITIAL_SCHEMA = "auto_initial_fields.1"
REVIEWED_INITIAL_SCHEMA = "reviewed_initial_fields.1"
ROUTE_REQUEST = "initial_report_route_request.1"
ROUTE_RESULT = "initial_report_route_result.1"

SLOT_SOURCES: dict[str, str] = {
    "alarm_time": "alarm_time",
    "command_note": "dispatch_force",
    "actual_arrival_time": "arrival",
}
ROUTE_FIELDS = frozenset(
    {"category_code", "template_id", "evidence_fields", "district", "template_slots"}
)

INCIDENT_CATEGORIES: dict[str, str] = {
    "10000": "火灾扑救",
    "20000": "抢险救援",
    "30000": "反恐排爆",
    "40000": "公务执勤",
    "50000": "社会救助",
    "60000": "其他出动",
}

REPORT_TEMPLATES: tuple[str, ...] = ("T001", "T005")


def count_supported(count: Any, quote: str) -> bool:
    """Verify an integer person count is supported by Arabic or Chinese numerals in quote."""
    if type(count) is not int or count < 0:
        return False
    if re.search(
        rf"(?<![\d.]){count}\s*(?:个人|人|名|people\b|persons?\b)",
        quote,
        re.IGNORECASE,
    ):
        return True
    digits = "零一二三四五六七八九"
    if count < 10:
        numeral = digits[count]
    elif count < 100:
        tens, ones = divmod(count, 10)
        numeral = (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")
    else:
        return False
    alternatives = "二|两" if count == 2 else re.escape(numeral)
    return (
        re.search(
            rf"(?<![零一二两三四五六七八九十百千])(?:{alternatives})(?:个)?人",
            quote,
        )
        is not None
    )


def validate_initial_fields(plan: dict[str, Any], task_input: dict[str, Any]) -> None:
    """Validate that every field in an initial-report plan has verified quotes and strict types."""
    if plan.get("schema_version") not in {REVIEWED_INITIAL_SCHEMA, AUTO_INITIAL_SCHEMA}:
        raise ValueError("Initial fields plan schema_version is unsupported")
    if plan["case_ref"] != task_input["case"]:
        raise ValueError("Initial fields case_ref does not match registered task_input")
    if set(plan["fields"]) != {key for key, _ in INITIAL_FIELDS}:
        raise ValueError("Initial fields plan must contain exact 9 standard fields")

    turns = {turn["turn_id"]: turn for turn in task_input["turns"]}
    for key, field in plan["fields"].items():
        status, value = field["status"], field["value"]
        if status == "not_stated":
            if value is not None:
                raise ValueError(f"{key} with status=not_stated must keep value=None")
        else:
            if status not in {"reported", "uncertain"} or not field["evidence"]:
                raise ValueError(f"{key} with status={status} requires verified evidence")
            if key in COUNT_FIELDS:
                valid_value = (type(value) is int and value >= 0) or (
                    status == "uncertain" and value is None
                )
            else:
                valid_value = isinstance(value, str) and bool(value.strip())
            if not valid_value:
                raise ValueError(f"{key} has invalid value type for status={status}")
        for ev in field["evidence"]:
            turn = turns.get(ev["turn_id"])
            if turn is None:
                raise ValueError(f"{key} cites unknown turn_id={ev['turn_id']}")
            original = turn["text"]
            start, end = ev["start"], ev["end"]
            if (
                type(start) is not int
                or type(end) is not int
                or not (0 <= start < end <= len(original))
                or original[start:end] != ev["quote"]
                or turn["role"] != ev["role"]
            ):
                raise ValueError(f"{key} evidence quote/coordinates/role do not match source turn")


def validate_route(route: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Enforce template rules, incident citation, district containment, and slot verbatim match."""
    if not isinstance(route, dict) or set(route) != ROUTE_FIELDS:
        raise ValueError("Initial report route fields are incomplete")
    category = route["category_code"]
    template = route["template_id"]
    refs = route["evidence_fields"]

    if category is not None and category not in plan["categories"]:
        raise ValueError(f"Unknown incident category_code: {category}")
    if template not in plan["templates"]:
        raise ValueError(f"Unknown report template_id: {template}")
    if template == "T005" and category not in {"20000", "50000"}:
        raise ValueError("T005 social/public rescue template requires category 20000 or 50000")
    if (
        not isinstance(refs, list)
        or any(ref not in plan["facts"] for ref in refs)
        or len(refs) != len(set(refs))
    ):
        raise ValueError("Route evidence_fields references unknown or duplicate facts")
    if (category is None and refs) or (category is not None and "incident" not in refs):
        raise ValueError("Non-null category_code must cite 'incident' in evidence_fields")

    district = route["district"]
    if district is not None:
        location = str(plan["facts"].get("location", {}).get("value") or "")
        if (
            not isinstance(district, str)
            or not district.endswith(("区", "县"))
            or len(district) > 16
            or district not in location
        ):
            raise ValueError(f"District '{district}' failed containment check against '{location}'")

    slots = route["template_slots"]
    if not isinstance(slots, dict) or set(slots) != set(SLOT_SOURCES):
        raise ValueError("Route template_slots are incomplete")
    for slot, source in SLOT_SOURCES.items():
        value = slots[slot]
        fact = plan["facts"].get(source, {})
        if value is not None and (
            not isinstance(value, str)
            or not value.strip()
            or fact.get("status") != "reported"
            or value not in str(fact.get("value") or "")
        ):
            raise ValueError(f"Template slot '{slot}' lacks verbatim reported source evidence")
    return route
