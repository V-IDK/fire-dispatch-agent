"""Section-sliced `SKILL.md` loader with fence-aware `## ` splitting and mtime cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillSection:
    title: str
    content: str


def split_markdown_sections(markdown: str) -> list[SkillSection]:
    """Split Markdown by `## ` headings while ignoring headings inside fenced code blocks."""
    sections: list[SkillSection] = []
    cur_lines: list[str] = []
    cur_title = ""
    in_fence = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("## "):
            if cur_lines or not sections:
                sections.append(
                    SkillSection(title=cur_title, content="\n".join(cur_lines).rstrip())
                )
            cur_title, cur_lines = line[3:].strip(), [line]
        else:
            cur_lines.append(line)
    if cur_lines or not sections:
        sections.append(SkillSection(title=cur_title, content="\n".join(cur_lines).rstrip()))
    return sections


class SkillSectionLoader:
    """Loads and caches section-sliced playbooks from `configs/skills/<name>/SKILL.md`."""

    def __init__(self, skills_dir: str | Path) -> None:
        self.skills_dir = Path(skills_dir).resolve()
        self._cache: dict[Path, tuple[int, list[SkillSection]]] = {}

    def sections(self, skill_name: str) -> list[SkillSection]:
        if not skill_name or not skill_name.strip():
            return []
        path = self.skills_dir / skill_name.strip() / "SKILL.md"
        if not path.is_file():
            return []
        mtime = path.stat().st_mtime_ns
        cached = self._cache.get(path)
        if cached is None or cached[0] != mtime:
            cached = (mtime, split_markdown_sections(path.read_text(encoding="utf-8")))
            self._cache[path] = cached
        return list(cached[1])

    def load(self, skill_name: str, section_keys: list[str] | None = None) -> str:
        secs = self.sections(skill_name)
        if not secs:
            return ""
        if not section_keys:
            return "\n\n".join(s.content for s in secs if s.content).strip()
        selected = [secs[0].content] if secs[0].content else []
        seen: set[str] = set()
        for key in section_keys:
            for sec in secs[1:]:
                if key in sec.title and sec.title not in seen:
                    selected.append(sec.content)
                    seen.add(sec.title)
        return "\n\n".join(selected).strip()
