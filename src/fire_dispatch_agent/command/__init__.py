"""Downstream Command Q&A ReAct agent, 3-tier router, SKILL slicer, sqlId catalog & SQL guard."""

from fire_dispatch_agent.command.agent import (
    AgentEvent,
    CommandAgent,
    CommandResponse,
    should_prefetch_situation_context,
)
from fire_dispatch_agent.command.memory import (
    CompactionPlan,
    ContextCompactor,
    ProjectedContext,
    build_deterministic_compaction_summary,
    build_session_context,
    coalesce_consecutive_user_messages,
    compact_tool_call_arguments,
    compact_tool_output,
    estimate_message_tokens,
    estimate_tokens,
    plan_compaction,
    sanitize_message_sequence,
)
from fire_dispatch_agent.command.router import (
    CommandRouter,
    GuideQuestionMatcher,
    RouteDecision,
    ScenarioDefinition,
    ScenarioMatch,
    ScenarioRegistry,
)
from fire_dispatch_agent.command.skill_loader import SkillSection, SkillSectionLoader
from fire_dispatch_agent.command.sql_catalog import annotate_guide_sqls, bind_incident_parameters
from fire_dispatch_agent.command.sql_guard import (
    DEFAULT_ALLOWED_SQL_TABLES,
    SQLQueryResult,
    UnsafeSQLError,
    execute_readonly_sql,
    inspect_readonly_schema,
    validate_readonly_sql,
)
from fire_dispatch_agent.command.tools import (
    CommandSessionState,
    CommandToolset,
    validate_charts_payload,
)

__all__ = [
    "AgentEvent",
    "CommandAgent",
    "CommandResponse",
    "CommandRouter",
    "CommandSessionState",
    "CommandToolset",
    "CompactionPlan",
    "ContextCompactor",
    "DEFAULT_ALLOWED_SQL_TABLES",
    "GuideQuestionMatcher",
    "ProjectedContext",
    "RouteDecision",
    "SQLQueryResult",
    "ScenarioDefinition",
    "ScenarioMatch",
    "ScenarioRegistry",
    "SkillSection",
    "SkillSectionLoader",
    "UnsafeSQLError",
    "annotate_guide_sqls",
    "bind_incident_parameters",
    "build_deterministic_compaction_summary",
    "build_session_context",
    "coalesce_consecutive_user_messages",
    "compact_tool_call_arguments",
    "compact_tool_output",
    "estimate_message_tokens",
    "estimate_tokens",
    "execute_readonly_sql",
    "inspect_readonly_schema",
    "plan_compaction",
    "sanitize_message_sequence",
    "should_prefetch_situation_context",
    "validate_charts_payload",
    "validate_readonly_sql",
]
