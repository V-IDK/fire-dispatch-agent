"""Post-admission verification and T001/T005 Markdown initial report rendering."""

from fire_dispatch_agent.reporting.renderer import (
    ROUTE_RESPONSE_SCHEMA,
    build_automatic_initial_fields,
    generate_and_persist_initial_report,
    render_initial_report,
    route_initial_report,
)
from fire_dispatch_agent.reporting.verifier import (
    AUTO_INITIAL_SCHEMA,
    COUNT_FIELDS,
    INCIDENT_CATEGORIES,
    INITIAL_FIELDS,
    REPORT_RELATION_PREFIX,
    REPORT_TEMPLATES,
    SLOT_SOURCES,
    count_supported,
    validate_initial_fields,
    validate_route,
)

__all__ = [
    "AUTO_INITIAL_SCHEMA",
    "COUNT_FIELDS",
    "INCIDENT_CATEGORIES",
    "INITIAL_FIELDS",
    "REPORT_RELATION_PREFIX",
    "REPORT_TEMPLATES",
    "ROUTE_RESPONSE_SCHEMA",
    "SLOT_SOURCES",
    "build_automatic_initial_fields",
    "count_supported",
    "generate_and_persist_initial_report",
    "render_initial_report",
    "route_initial_report",
    "validate_initial_fields",
    "validate_route",
]
