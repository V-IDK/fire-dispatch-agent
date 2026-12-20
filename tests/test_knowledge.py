"""Unit tests for pure-Python local hybrid knowledge retriever (`knowledge/`)."""

from __future__ import annotations

import pytest

from fire_dispatch_agent.knowledge import (
    LocalHybridRetriever,
    compute_rule_id,
    decide_kb_intent,
    merge_knowledge_cards,
    validate_knowledge_queries,
)


def test_retriever_loads_all_six_sanitized_domains() -> None:
    retriever = LocalHybridRetriever()
    roles_present = {card.role for card in retriever.cards}
    assert {"SCENE", "ALIAS", "WRITING", "CASE", "SOP", "SCHEMA_DICT"} <= roles_present


def test_query_plan_validation_enforces_budget_roles_and_length() -> None:
    ok = validate_knowledge_queries({"queries": [{"role": "SCENE", "query": "冒烟与确认火灾"}]})
    assert len(ok) == 1

    with pytest.raises(ValueError, match="at most 8"):
        validate_knowledge_queries(
            {"queries": [{"role": "SCENE", "query": f"q{i}"} for i in range(9)]}
        )

    with pytest.raises(ValueError, match="unknown knowledge tool role"):
        validate_knowledge_queries({"queries": [{"role": "INVALID", "query": "test"}]})

    with pytest.raises(ValueError, match="250-character"):
        validate_knowledge_queries({"queries": [{"role": "WRITING", "query": "x" * 251}]})


def test_deterministic_rule_id_deduplication() -> None:
    retriever = LocalHybridRetriever()
    hits = retriever.search("冒烟 确认火灾 被困人数", roles=["SCENE"], top_k=3)
    assert hits
    # Merging duplicate cards produces deterministic deduplicated rules
    cards = [hits[0][0], hits[0][0]]
    merged = merge_knowledge_cards(cards)
    assert len(merged["policy_rules"]) == 1
    assert len(merged["knowledge_refs"]) == 1
    expected_id = compute_rule_id(
        hits[0][0].dataset_id,
        hits[0][0].document_id,
        hits[0][0].segment_id,
        hits[0][0].content_hash,
    )
    assert merged["policy_rules"][0]["rule_id"] == expected_id


def test_dual_intent_retrieval_separates_doc_qa_and_data_query() -> None:
    retriever = LocalHybridRetriever()

    doc_res = retriever.retrieve_dual_intent("危险化学品泄漏事故处置规范有哪些要求？")
    assert doc_res["success"] is True
    assert doc_res["intent"] == "DOC_QA"
    assert any("危险化学品" in d["title"] or "危化" in d["content"] for d in doc_res["documents"])

    data_res = retriever.retrieve_dual_intent("消防站当前在位人数和可用车辆数量统计明细")
    assert data_res["success"] is True
    assert data_res["intent"] == "DATA_QUERY"
    assert any(r["table_name"] == "fire_stations" for r in data_res["records"])

    assert decide_kb_intent("应急响应分几级？", True, True) == "DOC_QA"
    assert decide_kb_intent("近三年火灾数量统计占比", True, True) == "DATA_QUERY"
    assert decide_kb_intent("高层建筑", True, True) == "BOTH"
    assert decide_kb_intent("无关", False, False) == "NONE"
