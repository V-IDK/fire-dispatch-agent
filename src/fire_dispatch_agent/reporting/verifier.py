"""Numeric (Arabic + Chinese) and district-in-address report verifiers (LLM output boundary)."""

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
ROUTE_REQUEST = "initial_report_route_request.1"
SLOT_SOURCES = {
    "alarm_time": "alarm_time",
    "command_note": "dispatch_force",
    "actual_arrival_time": "arrival",
}
INCIDENT_CATEGORIES = {
    "10000": "火灾扑救",
    "20000": "抢险救援",
    "30000": "反恐排爆",
    "40000": "公务执勤",
    "50000": "社会救助",
    "60000": "其他出动",
}
REPORT_TEMPLATES = ("T001", "T005")


def count_supported(count: Any, quote: str) -> bool:
    """Verify an integer person count is supported by Arabic or Chinese numerals in quote."""
    if type(count) is not int or count < 0:
        return False
    if re.search(rf"(?<![\d.]){count}\s*(?:个人|人|名|people\b|persons?\b)", quote, re.IGNORECASE):
        return True
    digits = "零一二三四五六七八九"
    if count < 10:
        numeral = digits[count]
    elif count < 100:
        tens, ones = divmod(count, 10)
        numeral = (digits[tens] if tens > 1 else "") + "十" + (digits[ones] if ones else "")
    else:
        return False
    alts = "二|两" if count == 2 else re.escape(numeral)
    return re.search(rf"(?<![零一二两三四五六七八九十百千])(?:{alts})(?:个)?人", quote) is not None


def validate_route(route: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Verify LLM route output: category, template, incident citation, district & verbatim slots."""
    category, template, refs = (
        route["category_code"],
        route["template_id"],
        route["evidence_fields"],
    )
    if category is not None and category not in plan["categories"]:
        raise ValueError(f"Unknown incident category_code: {category}")
    if template not in plan["templates"]:
        raise ValueError(f"Unknown report template_id: {template}")
    if template == "T005" and category not in {"20000", "50000"}:
        raise ValueError("T005 template requires category 20000 or 50000")
    if any(ref not in plan["facts"] for ref in refs) or len(refs) != len(set(refs)):
        raise ValueError("Route evidence_fields references unknown or duplicate facts")
    if (category is None and refs) or (category is not None and "incident" not in refs):
        raise ValueError("Non-null category_code must cite 'incident' in evidence_fields")

    district = route["district"]
    if district is not None:
        location = str(plan["facts"].get("location", {}).get("value") or "")
        if not district.endswith(("区", "县")) or len(district) > 16 or district not in location:
            raise ValueError(f"District '{district}' failed containment check against '{location}'")

    slots = route["template_slots"]
    for slot, source in SLOT_SOURCES.items():
        value = slots[slot]
        fact = plan["facts"].get(source, {})
        if value is not None and (
            not value.strip()
            or fact.get("status") != "reported"
            or value not in str(fact.get("value") or "")
        ):
            raise ValueError(f"Template slot '{slot}' lacks verbatim reported source evidence")
    return route
