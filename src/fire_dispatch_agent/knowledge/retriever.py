"""Pure-Python local hybrid retriever (BM25/lexical + optional embeddings + rule_id dedup)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fire_dispatch_agent.config import detect_project_root
from fire_dispatch_agent.llm.gateway import LLMClient

VALID_ROLES = ("SCENE", "ALIAS", "WRITING", "CASE", "SOP", "SCHEMA_DICT")
UPSTREAM_ROLES = ("SCENE", "ALIAS", "WRITING", "CASE")

DATA_HINTS = (
    "多少",
    "几起",
    "几个",
    "几条",
    "几辆",
    "几家",
    "几台",
    "几支",
    "几次",
    "数量",
    "总数",
    "统计",
    "排行",
    "排名",
    "占比",
    "比例",
    "分布",
    "趋势",
    "增长",
    "下降",
    "同比",
    "环比",
    "最多",
    "最少",
    "平均",
    "对比",
    "明细",
    "清单",
    "列表",
)

DOC_HINTS = (
    "规定",
    "要求",
    "标准",
    "流程",
    "职责",
    "预案",
    "方案",
    "办法",
    "怎么办",
    "如何",
    "是否",
    "允许",
    "禁止",
    "依据",
    "条款",
    "制度",
    "规范",
    "程序",
    "条件",
    "原则",
    "等级",
    "级别",
    "分几级",
    "演练",
    "培训",
    "应急",
    "响应",
    "措施",
    "注意事项",
    "要点",
)

_TABLE_DICT_MARK = re.compile(r"【字段列表】|数据类型\s*[:：]|表\s*[:：].*?\(\w+\)")
_TABLE_PATTERN = re.compile(r"表[：:]\s*([^\n(（]+?)\s*[（(]\s*([A-Za-z0-9_]+)\s*[)）]")
_DATA_TYPE_PATTERN = re.compile(r"数据类型\s*\*{0,2}\s*[：:]\s*([A-Za-z0-9_\-]+)")
_TOKEN_WORD_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese + English text into words and Chinese character unigrams/bigrams."""
    tokens: list[str] = []
    for chunk in _TOKEN_WORD_RE.findall(text.lower()):
        if chunk[0].isascii():
            tokens.append(chunk)
        else:
            if len(chunk) == 1:
                tokens.append(chunk)
            else:
                # Include bigrams (high precision) and unigrams (recall on short terms)
                for idx in range(len(chunk) - 1):
                    tokens.append(chunk[idx : idx + 2])
                tokens.extend(chunk)
    return tokens


def compute_rule_id(
    dataset_id: str,
    document_id: str,
    segment_id: str,
    content_hash: str,
) -> str:
    """Deterministic `rule_id` matching the original content-hash deduplication invariant."""
    identity = json.dumps(
        [dataset_id, document_id, segment_id, content_hash],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "KB_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def validate_knowledge_queries(
    plan: dict[str, Any],
    *,
    allowed_roles: tuple[str, ...] = UPSTREAM_ROLES,
    max_queries: int = 8,
    max_query_chars: int = 250,
) -> list[dict[str, str]]:
    """Validate LLM-generated knowledge queries (budget <= 8, valid roles, <= 250 chars)."""
    queries = plan.get("queries")
    if not isinstance(queries, list):
        raise ValueError("queries must be an array")
    if len(queries) > max_queries:
        raise ValueError(f"knowledge tool budget exceeded: at most {max_queries} queries")
    validated: list[dict[str, str]] = []
    for req in queries:
        if not isinstance(req, dict):
            raise ValueError("each knowledge query must be an object")
        role = req.get("role")
        query = req.get("query")
        if role not in allowed_roles:
            raise ValueError(f"unknown knowledge tool role: {role}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("knowledge query must be a nonempty string")
        if len(query) > max_query_chars:
            raise ValueError(f"knowledge query exceeds {max_query_chars}-character limit")
        validated.append({"role": role, "query": query.strip()})
    return validated


@dataclass(frozen=True)
class KnowledgeCard:
    role: str
    dataset_id: str
    document_id: str
    segment_id: str
    title: str
    content: str
    content_hash: str
    rule_id: str
    source_ref: str
    tokens: tuple[str, ...]


def merge_knowledge_cards(cards: list[KnowledgeCard]) -> dict[str, Any]:
    """Deduplicate retrieved cards by `rule_id` into `{policy_rules, knowledge_refs}`."""
    rules: list[dict[str, Any]] = []
    refs: list[str] = []
    seen: set[str] = set()
    for card in cards:
        if card.rule_id in seen:
            continue
        seen.add(card.rule_id)
        rules.append(
            {
                "rule_id": card.rule_id,
                "kb_id": card.dataset_id,
                "title": card.title,
                "content": card.content,
                "source_ref": card.source_ref,
                "source_version": f"content-sha256:{card.content_hash[:16]}",
                "rule_version": "local_kb_fragment.1",
                "content_hash": card.content_hash,
            }
        )
        refs.append(card.source_ref)
    return {"policy_rules": rules, "knowledge_refs": refs}


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class LocalHybridRetriever:
    """Pure-Python hybrid retriever (BM25 lexical + optional OpenAI-compatible embeddings)."""

    def __init__(
        self,
        knowledge_dir: Path | None = None,
        *,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.knowledge_dir = (
            Path(knowledge_dir).resolve()
            if knowledge_dir is not None
            else (detect_project_root() / "data" / "knowledge").resolve()
        )
        self.llm_client = llm_client
        self.cards: list[KnowledgeCard] = []
        self._doc_freqs: dict[str, Counter[str]] = {}
        self._avg_len: dict[str, float] = {}
        self._embeddings: dict[str, list[float]] = {}
        self.reload()

    def reload(self) -> None:
        self.cards = []
        self._embeddings.clear()
        if not self.knowledge_dir.is_dir():
            return
        for role in VALID_ROLES:
            role_dir = self.knowledge_dir / role.lower()
            if not role_dir.is_dir():
                continue
            for file_path in sorted(role_dir.glob("*.md")):
                self._load_markdown_file(role, file_path)
        self._build_bm25_index()

    def _load_markdown_file(self, role: str, file_path: Path) -> None:
        text = file_path.read_text(encoding="utf-8")
        doc_id = file_path.stem
        sections: list[tuple[str, str]] = []
        current_title = doc_id
        current_lines: list[str] = []
        for line in text.splitlines():
            if line.startswith("## "):
                if current_lines and current_title != doc_id:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                current_title = line[3:].strip()
                current_lines = [line]
            elif current_title != doc_id:
                current_lines.append(line)
        if current_lines and current_title != doc_id:
            sections.append((current_title, "\n".join(current_lines).strip()))

        if not sections and text.strip():
            sections = [(doc_id, text.strip())]

        for idx, (title, content) in enumerate(sections, 1):
            if not content:
                continue
            seg_id = f"seg_{idx:03d}"
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            dataset_id = f"local_{role.lower()}"
            rule_id = compute_rule_id(dataset_id, doc_id, seg_id, content_hash)
            source_ref = (
                f"local:dataset/{dataset_id}/document/{doc_id}/segment/{seg_id}"
                f"#sha256={content_hash[:16]}"
            )
            self.cards.append(
                KnowledgeCard(
                    role=role,
                    dataset_id=dataset_id,
                    document_id=doc_id,
                    segment_id=seg_id,
                    title=title,
                    content=content,
                    content_hash=content_hash,
                    rule_id=rule_id,
                    source_ref=source_ref,
                    tokens=tuple(tokenize(title + " " + content)),
                )
            )

    def _build_bm25_index(self) -> None:
        self._doc_freqs = {}
        self._avg_len = {}
        by_role: dict[str, list[KnowledgeCard]] = {}
        for card in self.cards:
            by_role.setdefault(card.role, []).append(card)
        for role, items in by_role.items():
            df: Counter[str] = Counter()
            total_len = 0
            for card in items:
                total_len += len(card.tokens)
                for tok in set(card.tokens):
                    df[tok] += 1
            self._doc_freqs[role] = df
            self._avg_len[role] = total_len / max(1, len(items))

    def search(
        self,
        query: str,
        *,
        roles: list[str] | tuple[str, ...] | None = None,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[KnowledgeCard, float]]:
        """Search cards by BM25 lexical score (optionally fused 0.7/0.3 with embeddings)."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        target_roles = {r.upper() for r in roles} if roles else set(VALID_ROLES)
        pool = [card for card in self.cards if card.role in target_roles]
        if not pool:
            return []

        k1, b = 1.5, 0.75
        lexical_raw: list[tuple[KnowledgeCard, float]] = []
        for card in pool:
            role_cards = [c for c in self.cards if c.role == card.role]
            n_docs = max(1, len(role_cards))
            df = self._doc_freqs.get(card.role, Counter())
            avg_len = self._avg_len.get(card.role, 1.0)
            tf = Counter(card.tokens)
            doc_len = len(card.tokens)
            score = 0.0
            for tok in query_tokens:
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
                score += idf * (freq * (k1 + 1.0)) / denom
            if score > 0.0:
                lexical_raw.append((card, score))

        if not lexical_raw:
            return []

        max_lex = max(s for _, s in lexical_raw) or 1.0
        # Normalize lexical score smoothly to (0, 1] using saturation + relative scaling
        normalized: dict[str, tuple[KnowledgeCard, float]] = {}
        for card, raw in lexical_raw:
            norm = min(1.0, (raw / (raw + 3.0)) * 0.6 + (raw / max_lex) * 0.4)
            normalized[card.rule_id] = (card, norm)

        # Optional vector hybrid fusion (0.7 vector + 0.3 lexical) in live embedding mode
        if self.llm_client is not None:
            vec_scores = self._vector_scores(
                query, [c for c, _ in lexical_raw[: max(top_k * 2, 10)]]
            )
            if vec_scores:
                for rid, vscore in vec_scores.items():
                    if rid in normalized:
                        card, lscore = normalized[rid]
                        normalized[rid] = (card, 0.7 * max(0.0, vscore) + 0.3 * lscore)

        ranked = sorted(normalized.values(), key=lambda pair: (-pair[1], pair[0].rule_id))
        return [(c, round(s, 4)) for c, s in ranked if s >= min_score][:top_k]

    def _vector_scores(self, query: str, cards: list[KnowledgeCard]) -> dict[str, float]:
        if self.llm_client is None or not cards:
            return {}
        missing = [c for c in cards if c.rule_id not in self._embeddings]
        if missing:
            vectors = self.llm_client.embed([c.content[:1500] for c in missing])
            if vectors is None:
                return {}
            for card, vec in zip(missing, vectors, strict=False):
                self._embeddings[card.rule_id] = vec
        q_vecs = self.llm_client.embed([query])
        if not q_vecs:
            return {}
        q_vec = q_vecs[0]
        return {
            c.rule_id: _cosine(q_vec, self._embeddings[c.rule_id])
            for c in cards
            if c.rule_id in self._embeddings
        }

    def execute_plan(
        self,
        plan: dict[str, Any],
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Validate & execute a multi-role upstream knowledge query plan and dedup fragments."""
        validated = validate_knowledge_queries(plan, allowed_roles=UPSTREAM_ROLES)
        collected: list[KnowledgeCard] = []
        for req in validated:
            hits = self.search(req["query"], roles=[req["role"]], top_k=top_k)
            collected.extend(card for card, _ in hits)
        return merge_knowledge_cards(collected)

    def retrieve_dual_intent(
        self,
        query: str,
        *,
        top_k: int = 4,
        data_min_score: float = 0.25,
        doc_min_score: float = 0.35,
    ) -> dict[str, Any]:
        """Retrieve both schema-dict (DATA_QUERY) and SOP/writing docs (DOC_QA) with intent."""
        data_hits = self.search(query, roles=["SCHEMA_DICT"], top_k=top_k, min_score=data_min_score)
        doc_hits = self.search(
            query,
            roles=["SOP", "WRITING", "SCENE", "CASE"],
            top_k=top_k,
            min_score=doc_min_score,
        )

        records: list[dict[str, Any]] = []
        for card, score in data_hits:
            if not _TABLE_DICT_MARK.search(card.content):
                continue
            table_match = _TABLE_PATTERN.search(card.content)
            db_match = _DATA_TYPE_PATTERN.search(card.content)
            if table_match:
                records.append(
                    {
                        "database": db_match.group(1).strip() if db_match else "sandbox",
                        "table_name": table_match.group(2).strip(),
                        "table_comment": table_match.group(1).strip(),
                        "content": card.content,
                        "score": score,
                    }
                )

        documents: list[dict[str, Any]] = [
            {
                "rule_id": card.rule_id,
                "title": card.title,
                "dataset": card.role,
                "content": card.content,
                "score": score,
            }
            for card, score in doc_hits
        ]

        intent = decide_kb_intent(query, bool(records), bool(documents))
        result: dict[str, Any] = {
            "success": bool(records or documents),
            "intent": intent,
        }
        if records and intent in {"DATA_QUERY", "BOTH"}:
            result["records"] = records
        if documents and intent in {"DOC_QA", "BOTH"}:
            result["documents"] = documents
        return result


def decide_kb_intent(query: str, data_hit: bool, doc_hit: bool) -> str:
    """Classify KB intent combining retrieval hits with lexical DATA_HINTS / DOC_HINTS."""
    if not data_hit and not doc_hit:
        return "NONE"
    if data_hit and not doc_hit:
        return "DATA_QUERY"
    if not data_hit and doc_hit:
        return "DOC_QA"
    data_score = sum(1 for hint in DATA_HINTS if hint in query)
    doc_score = sum(1 for hint in DOC_HINTS if hint in query)
    if data_score > 0 and data_score >= doc_score:
        return "DATA_QUERY"
    if doc_score > 0 and doc_score > data_score:
        return "DOC_QA"
    return "BOTH"
