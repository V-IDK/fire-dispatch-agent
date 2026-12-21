"""Unit tests for pure-Python local hybrid knowledge retriever (`knowledge/`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fire_dispatch_agent.knowledge import (
    LocalHybridRetriever,
    compute_rule_id,
    decide_kb_intent,
    merge_knowledge_cards,
    validate_knowledge_queries,
)
from fire_dispatch_agent.knowledge.retriever import tokenize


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
    # Balanced data + doc hints (e.g. standard threshold or compound query) must keep BOTH
    assert decide_kb_intent("市政消火栓的水压标准是多少？", True, True) == "BOTH"
    assert (
        decide_kb_intent("查一下东城区重点单位数量，顺便说下高层火灾处置要点", True, True)
        == "BOTH"
    )
    assert decide_kb_intent("按规定统计近三年各区火灾数量和占比分布", True, True) == "DATA_QUERY"


class _StubEmbeddingClient:
    """Deterministic zero-network embedder mapping semantic topics to orthogonal vectors."""

    def __init__(self) -> None:
        self.embed_calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        out: list[list[float]] = []
        for t in texts:
            if any(k in t for k in ("锂电池", "电动自行车", "电瓶车", "自燃")):
                out.append([1.0, 0.0, 0.0])
            elif any(k in t for k in ("氯气", "危化", "槽罐")):
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    def complete(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError

    def complete_json(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError


def test_dual_path_semantic_recall_finds_zero_lexical_overlap_and_persists_cache(
    tmp_path: Path,
) -> None:
    sop_dir = tmp_path / "sop"
    sop_dir.mkdir(parents=True)
    (sop_dir / "battery.md").write_text(
        "# 专题指南\n\n## SOP_EV 锂电池热失控处置\n持续开花水降温并监测热成像温度。\n\n"
        "## SOP_OTHER 常规器材检查\n每日检查空气呼吸器压力表。\n",
        encoding="utf-8",
    )
    cache_file = tmp_path / "embed_cache.json"
    embedder = _StubEmbeddingClient()

    # Query "电瓶车自燃" has ZERO character overlap with "锂电池热失控处置 / 持续开花水..."
    r1 = LocalHybridRetriever(
        tmp_path,
        llm_client=embedder,
        embedding_cache_path=cache_file,
        embedding_model="embed-v1",
    )
    hits = r1.search("电瓶车自燃", roles=["SOP"], top_k=2)
    assert hits
    assert hits[0][0].title == "SOP_EV 锂电池热失控处置"
    assert hits[0][1] >= 0.65
    assert cache_file.is_file()
    # First search embedded 2 cards + 1 query = 2 calls
    assert len(embedder.embed_calls) == 2

    # Fresh retriever instance reloads disk cache -> 0 card re-embeddings, only 1 query call!
    embedder2 = _StubEmbeddingClient()
    r2 = LocalHybridRetriever(
        tmp_path,
        llm_client=embedder2,
        embedding_cache_path=cache_file,
        embedding_model="embed-v1",
    )
    hits2 = r2.search("电瓶车自燃", roles=["SOP"], top_k=2)
    assert hits2 and hits2[0][0].title == "SOP_EV 锂电池热失控处置"
    assert len(embedder2.embed_calls) == 1
    assert embedder2.embed_calls[0] == ["电瓶车自燃"]

    # Switching embedding_model isolates cache keys and triggers fresh card embeddings
    embedder3 = _StubEmbeddingClient()
    r3 = LocalHybridRetriever(
        tmp_path,
        llm_client=embedder3,
        embedding_cache_path=cache_file,
        embedding_model="embed-v2",
    )
    r3.search("电瓶车自燃", roles=["SOP"], top_k=1)
    assert len(embedder3.embed_calls) == 2


def test_smart_chunking_preserves_preamble_splits_long_sections_and_filters_stopwords(
    tmp_path: Path,
) -> None:
    sop_dir = tmp_path / "sop"
    sop_dir.mkdir(parents=True)
    para = "高层建筑火灾必须优先保障内攻搜救与防烟排烟通道畅通，严禁盲目破拆承重墙体。"
    long_body = "\n\n".join(f"第{i}条：{para}" for i in range(1, 25))
    (sop_dir / "long_sop.md").write_text(
        "# 总体应急处置总则\n\n"
        "本总则适用于明湖市全域灭火救援与抢险救灾联合指挥行动，各支队须严格遵照执行。\n\n"
        f"## 长章节规范\n{long_body}\n",
        encoding="utf-8",
    )

    retriever = LocalHybridRetriever(tmp_path, max_chunk_chars=350, chunk_overlap=60)
    titles = [c.title for c in retriever.cards]
    assert "总体应急处置总则" in titles
    long_chunks = [c for c in retriever.cards if c.title.startswith("长章节规范")]
    assert len(long_chunks) >= 3
    for chunk in long_chunks:
        assert chunk.content.startswith("## 长章节规范\n")
        assert len(chunk.content) <= 350 + 80
    # Tail clause (第24条) is searchable without silent truncation
    tail_hits = retriever.search("第24条 承重墙体", roles=["SOP"], top_k=2)
    assert tail_hits and "第24条" in tail_hits[0][0].content

    # Chinese function stopwords are excluded from unigrams
    toks = tokenize("这是我的消防站")
    assert "的" not in toks
    assert "是" not in toks
    assert "消防" in toks
