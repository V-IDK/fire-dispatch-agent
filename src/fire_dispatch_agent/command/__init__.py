"""Downstream Command Q&A ReAct agent, 3-tier router, SKILL slicer, sqlId catalog & SQL guard."""

from fire_dispatch_agent.command.agent import (
    AgentEvent,
    CommandAgent,
    CommandResponse,
    should_prefetch_group_messages,
    should_prefetch_situation_context,
)
from fire_dispatch_agent.command.memory import MessageTrimHook
from fire_dispatch_agent.command.router import (
    CommandRouter,
    GuideQuestionMatcher,
    RouteDecision,
    ScenarioDefinition,
    ScenarioMatch,
    ScenarioRegistry,
    bigram_dice_similarity,
    normalize_query,
)
from fire_dispatch_agent.command.skill_loader import (
    SkillSection,
    SkillSectionLoader,
    split_markdown_sections,
)
from fire_dispatch_agent.command.sql_catalog import (
    AnnotatedGuide,
    annotate_guide_sqls,
    bind_incident_parameters,
    statement_spans,
    strip_leading_comments,
)
from fire_dispatch_agent.command.sql_guard import (
    SQLQueryResult,
    UnsafeSQLError,
    execute_readonly_sql,
    inspect_readonly_schema,
    validate_readonly_sql,
)
from fire_dispatch_agent.command.tools import (
    CommandSessionState,
    CommandToolset,
    render_rows_as_markdown,
    validate_charts_payload,
)

__all__ = [
    "AgentEvent",
    "AnnotatedGuide",
    "CommandAgent",
    "CommandResponse",
    "CommandRouter",
    "CommandSessionState",
    "CommandToolset",
    "GuideQuestionMatcher",
    "MessageTrimHook",
    "RouteDecision",
    "SQLQueryResult",
    "ScenarioDefinition",
    "ScenarioMatch",
    "ScenarioRegistry",
    "SkillSection",
    "SkillSectionLoader",
    "UnsafeSQLError",
    "annotate_guide_sqls",
    "bigram_dice_similarity",
    "bind_incident_parameters",
    "execute_readonly_sql",
    "inspect_readonly_schema",
    "normalize_query",
    "render_rows_as_markdown",
    "should_prefetch_group_messages",
    "should_prefetch_situation_context",
    "split_markdown_sections",
    "statement_spans",
    "strip_leading_comments",
    "validate_charts_payload",
    "validate_readonly_sql",
]
