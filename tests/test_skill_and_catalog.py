"""Unit tests for `SKILL.md` section slicing & `sqlId` template catalog."""

from __future__ import annotations

import pytest

from fire_dispatch_agent.command.skill_loader import SkillSectionLoader, split_markdown_sections
from fire_dispatch_agent.command.sql_catalog import (
    annotate_guide_sqls,
    bind_incident_parameters,
    statement_spans,
)
from fire_dispatch_agent.config import detect_project_root


def test_skill_section_slicing_respects_code_fences_and_toc() -> None:
    sample = (
        "# Header\nGlobal rule\n\n"
        "## Section One\n```sql\n-- ## Not a heading inside fence\nSELECT 1;\n```\n\n"
        "## Section Two\n### 问 1：测试问题\nSELECT 2;\n"
    )
    sections = split_markdown_sections(sample)
    assert len(sections) == 3
    assert sections[0].title == ""
    assert sections[1].title == "Section One"
    assert "## Not a heading" in sections[1].content
    assert sections[2].title == "Section Two"

    loader = SkillSectionLoader(detect_project_root() / "configs" / "skills")
    sliced = loader.load("command-guide", ["通用SQL", "周边资源"])
    assert "## 通用SQL" in sliced
    assert "## 周边资源" in sliced
    assert "## 执勤战备" not in sliced
    assert "问 7：" not in sliced

    toc = loader.table_of_contents("command-guide")
    assert "## 快速掌握" in toc
    assert "### 问 1" in toc
    assert "SELECT" not in toc


def test_sql_catalog_annotates_multi_statement_blocks_and_binds_safely() -> None:
    loader = SkillSectionLoader(detect_project_root() / "configs" / "skills")
    full_guide = loader.load("command-guide")
    annotated = annotate_guide_sqls(full_guide)
    assert "SQL1-1" in annotated.sqls
    assert "公共块A-1" in annotated.sqls
    assert "问4-1" in annotated.sqls
    assert "问7-1" in annotated.sqls
    assert "-- sqlId: 问4-1" in annotated.text

    # Top-level semicolon splitter ignores semicolons inside quotes & comments
    multi = "SELECT 'a;b' AS x; -- comment ; ignored\nSELECT 2;"
    spans = statement_spans(multi)
    assert len(spans) == 2

    # Safe parameter binding replaces @incident_id with ? and validates ID
    bound_sql, params = bind_incident_parameters(
        "SELECT * FROM incidents WHERE incident_id = @incident_id",
        "INC_SYN_2026_0001",
    )
    assert bound_sql == "SELECT * FROM incidents WHERE incident_id = ?"
    assert params == ("INC_SYN_2026_0001",)

    with pytest.raises(ValueError, match="Unsafe incident_id"):
        bind_incident_parameters(
            "SELECT * FROM incidents WHERE incident_id = @incident_id",
            "INC_1' OR '1'='1",
        )


def test_skill_nearby_key_units_and_dynamic_mom_growth_sqls(tmp_path) -> None:
    from fire_dispatch_agent.command.sql_guard import execute_readonly_sql
    from fire_dispatch_agent.storage import seed_sandbox

    db_path = seed_sandbox(tmp_path / "skill_dynamic.sqlite3")
    loader = SkillSectionLoader(detect_project_root() / "configs" / "skills")
    annotated = annotate_guide_sqls(loader.load("command-guide"))

    # 问5-2 queries nearby key_units (not just fire_stations)
    assert "问5-2" in annotated.sqls
    ku_sql, ku_params = bind_incident_parameters(annotated.sqls["问5-2"], "INC_SYN_2026_0001")
    ku_res = execute_readonly_sql(db_path, ku_sql, params=ku_params)
    assert ku_res.row_count >= 1
    assert "重点单位名称" in ku_res.columns

    # 问10-1 dynamically derives latest two months without hardcoded year=2026
    assert "2026" not in annotated.sqls["问10-1"]
    mom_res = execute_readonly_sql(db_path, annotated.sqls["问10-1"])
    assert mom_res.row_count >= 1
    assert mom_res.rows[0]["行政区"] == "经开区"
    assert mom_res.rows[0]["净增起数"] == 21
    by_district = {r["行政区"]: r for r in mom_res.rows}
    assert by_district["高新区"]["净增起数"] == 15
