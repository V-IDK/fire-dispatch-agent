"""Section-sliced `SKILL.md` loader with fence-aware `## ` splitting and mtime cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SkillSection:
    title: str
    content: str


@dataclass
class _CachedSkill:
    mtime_ns: int
    sections: list[SkillSection]


def split_markdown_sections(markdown: str) -> list[SkillSection]:
    """Split Markdown by `## ` headings while ignoring headings inside fenced code blocks.

    Element 0 is always the common header (frontmatter + global rules before the first `## `).
    """
    sections: list[SkillSection] = []
    current_lines: list[str] = []
    current_title = ""
    in_fence = False

    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("## "):
            if current_lines or not sections:
                sections.append(
                    SkillSection(
                        title=current_title,
                        content="\n".join(current_lines).rstrip(),
                    )
                )
            current_title = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines or not sections:
        sections.append(
            SkillSection(
                title=current_title,
                content="\n".join(current_lines).rstrip(),
            )
        )
    return sections


class SkillSectionLoader:
    """Loads and caches section-sliced playbooks from `configs/skills/<name>/SKILL.md`."""

    def __init__(self, skills_dir: str | Path) -> None:
        self.skills_dir = Path(skills_dir).resolve()
        self._cache: dict[Path, _CachedSkill] = {}

    def sections(self, skill_name: str) -> list[SkillSection]:
        if not skill_name or not skill_name.strip():
            return []
        file_path = self.skills_dir / skill_name.strip() / "SKILL.md"
        if not file_path.is_file():
            return []
        stat = file_path.stat()
        cached = self._cache.get(file_path)
        if cached is None or cached.mtime_ns != stat.st_mtime_ns:
            content = file_path.read_text(encoding="utf-8")
            cached = _CachedSkill(
                mtime_ns=stat.st_mtime_ns,
                sections=split_markdown_sections(content),
            )
            self._cache[file_path] = cached
        return list(cached.sections)

    def header(self, skill_name: str) -> str:
        secs = self.sections(skill_name)
        return secs[0].content if secs else ""

    def load(self, skill_name: str, section_keys: list[str] | None = None) -> str:
        """Return common header + all sections whose title contains any key in `section_keys`."""
        secs = self.sections(skill_name)
        if not secs:
            return ""
        if not section_keys:
            return "\n\n".join(s.content for s in secs if s.content).strip()

        selected: list[str] = []
        if secs[0].content:
            selected.append(secs[0].content)
        seen_titles: set[str] = set()
        for key in section_keys:
            for sec in secs[1:]:
                if key in sec.title and sec.title not in seen_titles:
                    selected.append(sec.content)
                    seen_titles.add(sec.title)
        return "\n\n".join(selected).strip()

    def table_of_contents(self, skill_name: str, section_keys: list[str] | None = None) -> str:
        """Return compact TOC (`## ` chapter headings + `### ` question lines, no SQL)."""
        secs = self.sections(skill_name)
        if len(secs) <= 1:
            return ""
        lines: list[str] = []
        for sec in secs[1:]:
            if section_keys and not any(key in sec.title for key in section_keys):
                continue
            lines.append(f"## {sec.title}")
            for line in sec.content.splitlines():
                if line.startswith("### "):
                    lines.append(f"  {line}")
        return "\n".join(lines)
