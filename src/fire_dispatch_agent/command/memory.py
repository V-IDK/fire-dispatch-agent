"""Multi-turn conversation memory trimming (`MessageTrimHook`).

Deterministic pre-model message trimming rules:
1. Keep only the most recent `max_turns` user turns (sliced at `role == 'user'` boundaries)
2. Deduplicate repeated `system` / instruction messages, keeping only the latest instruction
3. Strip leading orphan `role == 'tool'` messages so assistant(tool_calls)/tool pairing stays valid
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class MessageTrimHook:
    """Deterministic pre-model message history trimmer preventing prompt/context bloat."""

    def __init__(self, *, max_turns: int = 5, enabled: bool = True) -> None:
        self.max_turns = max_turns
        self.enabled = enabled

    def trim(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.enabled or not messages:
            return deepcopy(messages)

        # 1. Identify real user-turn indices
        user_indices = [idx for idx, msg in enumerate(messages) if msg.get("role") == "user"]

        # 2. Keep latest instruction message (system role) plus recent `max_turns` turns
        latest_system_idx: int | None = None
        for idx, msg in enumerate(messages):
            if msg.get("role") == "system":
                latest_system_idx = idx

        keep_from = 0
        if self.max_turns > 0 and len(user_indices) > self.max_turns:
            keep_from = user_indices[-self.max_turns]

        kept: list[dict[str, Any]] = []
        # If the latest system instruction appeared before `keep_from`, preserve it at index 0
        if latest_system_idx is not None and latest_system_idx < keep_from:
            kept.append(deepcopy(messages[latest_system_idx]))

        for idx in range(keep_from, len(messages)):
            msg = messages[idx]
            if msg.get("role") == "system" and idx != latest_system_idx:
                continue
            kept.append(deepcopy(msg))

        # 3. Strip any orphan leading tool response messages after the optional system message
        start_after_sys = 1 if (kept and kept[0].get("role") == "system") else 0
        while len(kept) > start_after_sys and kept[start_after_sys].get("role") == "tool":
            kept.pop(start_after_sys)

        return kept
