"""Pure-Python local hybrid retriever (dual BM25 + vector recall, disk cache & overlap chunking)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fire_dispatch_agent.config import detect_project_root, lock_for_path
from fire_dispatch_agent.json_utils import canonical_hash
from fire_dispatch_agent.llm.gateway import LLMClient
from fire_dispatch_agent.observability import get_tracer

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

_ZH_STOPWORDS = frozenset("的了是在有和与及也就都而或这那把被让对将之个为以于吗呢啊吧呀嘛不")
_TABLE_RE = re.compile(r"表[：:]\s*([^\n(（]+?)\s*[（(]\s*([A-Za-z0-9_]+)\s*[)）]")
_DATA_TYPE_RE = re.compile(r"数据类型\s*\*{0,2}\s*[：:]\s*([A-Za-z0-9_\-]+)")
_META_HEADER_RE = re.compile(r"^(?:表\s*[：:]|数据类型\s*\*{0,2}\s*[：:]|【字段列表】)")
_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")
_SENTENCE_RE = re.compile(r"(?<=[。！？；.!?\n])")


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese + English text into ASCII words, Chinese bigrams, and non-stop unigrams."""
    tokens: list[str] = []
    fallback: list[str] = []
    for chunk in _TOKEN_RE.findall(text.lower()):
        if chunk[0].isascii():
            tokens.append(chunk)
        else:
            fallback.extend(chunk)
            if len(chunk) > 1:
                tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
            tokens.extend(ch for ch in chunk if ch not in _ZH_STOPWORDS)
    return tokens or fallback


def _split_long_section(
    title: str, content: str, *, max_chars: int, overlap: int
) -> list[tuple[str, str]]:
    if max_chars <= 0 or len(content) <= max_chars:
        return [(title, content)]
    lines = content.splitlines()
    has_h2 = bool(lines and lines[0].startswith("## "))
    header = [lines[0]] if has_h2 else [f"## {title}"]
    idx = 1 if has_h2 else 0
    while idx < len(lines) and _META_HEADER_RE.match(lines[idx].strip()):
        header.append(lines[idx])
        idx += 1
    body = "\n".join(lines[idx:]).strip()
    if not body:
        return [(title, content)]

    prefix = "\n".join(header) + "\n"
    budget = max(120, max_chars - len(prefix))
    ov = max(0, min(overlap, budget // 3))

    units: list[str] = []
    for para in (p.strip() for p in re.split(r"\n{2,}", body) if p.strip()):
        if len(para) <= budget:
            units.append(para)
        else:
            for sent in (s.strip() for s in _SENTENCE_RE.split(para) if s.strip()):
                if len(sent) <= budget:
                    units.append(sent)
                else:
                    step = max(1, budget - ov)
                    units.extend(sent[pos : pos + budget] for pos in range(0, len(sent), step))

    chunks: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > budget:
            chunks.append(cur)
            tail = cur[-ov:].strip() if ov > 0 else ""
            cur = f"{tail}\n{u}".strip() if tail else u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    if len(chunks) <= 1:
        return [(title, f"{prefix}{chunks[0]}" if chunks else content)]
    return [(f"{title} ({i}/{len(chunks)})", f"{prefix}{c}") for i, c in enumerate(chunks, 1)]


def compute_rule_id(dataset_id: str, document_id: str, segment_id: str, content_hash: str) -> str:
    return "KB_" + canonical_hash([dataset_id, document_id, segment_id, content_hash])[:24]


def validate_knowledge_queries(
    plan: dict[str, Any],
    *,
    allowed_roles: tuple[str, ...] = UPSTREAM_ROLES,
    max_queries: int = 8,
    max_query_chars: int = 250,
) -> list[dict[str, str]]:
    """Validate LLM-generated knowledge queries once at the LLM output boundary."""
    queries = plan.get("queries")
    if not isinstance(queries, list) or len(queries) > max_queries:
        raise ValueError(f"queries must be a list with at most {max_queries} items")
    validated: list[dict[str, str]] = []
    for req in queries:
        if not isinstance(req, dict):
            raise ValueError("each knowledge query must be an object")
        role, query = req.get("role"), req.get("query")
        if role not in allowed_roles:
            raise ValueError(f"unknown knowledge role: {role}")
        if not isinstance(query, str) or not query.strip() or len(query) > max_query_chars:
            raise ValueError(f"knowledge query must be 1..{max_query_chars} chars")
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
    rules: list[dict[str, Any]] = []
    refs: list[str] = []
    seen: set[str] = set()
    for c in cards:
        if c.rule_id in seen:
            continue
        seen.add(c.rule_id)
        rules.append(
            {
                "rule_id": c.rule_id,
                "kb_id": c.dataset_id,
                "title": c.title,
                "content": c.content,
                "source_ref": c.source_ref,
                "source_version": f"content-sha256:{c.content_hash[:16]}",
                "rule_version": "local_kb_fragment.1",
                "content_hash": c.content_hash,
            }
        )
        refs.append(c.source_ref)
    return {"policy_rules": rules, "knowledge_refs": refs}


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else dot / (na * nb)


def _read_cache_file(path: Path) -> dict[str, list[float]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("entries") if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return {}
    if not isinstance(entries, dict):
        return {}
    return {
        k: [float(v) for v in vec]
        for k, vec in entries.items()
        if isinstance(k, str) and isinstance(vec, list) and vec
    }


class LocalHybridRetriever:
    """Dual-path BM25 + semantic vector retriever with atomic disk cache & circuit breaker."""

    def __init__(
        self,
        knowledge_dir: Path | None = None,
        *,
        llm_client: LLMClient | None = None,
        embedding_cache_path: str | Path | None = None,
        embedding_model: str = "",
        embedding_batch_size: int = 16,
        max_chunk_chars: int = 1000,
        chunk_overlap: int = 150,
        embedding_error_cooldown_seconds: float = 60.0,
    ) -> None:
        self.knowledge_dir = (
            Path(knowledge_dir).resolve()
            if knowledge_dir is not None
            else (detect_project_root() / "data" / "knowledge").resolve()
        )
        self.llm_client = llm_client
        self.embedding_cache_path = (
            Path(embedding_cache_path).resolve() if embedding_cache_path else None
        )
        self.embedding_model = embedding_model.strip() or "default"
        self.embedding_batch_size = max(1, embedding_batch_size)
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        self.embedding_error_cooldown_seconds = max(0.0, embedding_error_cooldown_seconds)
        self.cards: list[KnowledgeCard] = []
        self._doc_freqs: dict[str, Counter[str]] = {}
        self._role_total_len: dict[str, int] = {}
        self._card_tfs: dict[str, Counter[str]] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._query_embed_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._embed_disabled_until = 0.0
        self._cache_lock = threading.RLock()
        self._disk_lock = lock_for_path(self.embedding_cache_path)
        self.reload()

    def _cache_key(self, card: KnowledgeCard) -> str:
        return f"{self.embedding_model}:{card.content_hash}"

    def _save_embedding_cache(self) -> None:
        if self.embedding_cache_path is None:
            return
        with self._disk_lock:
            self.embedding_cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged = _read_cache_file(self.embedding_cache_path)
            with self._cache_lock:
                merged.update(self._embeddings)
                self._embeddings.update(merged)
            tmp = self.embedding_cache_path.with_name(
                f".{self.embedding_cache_path.name}.{uuid.uuid4().hex[:8]}.tmp"
            )
            try:
                tmp.write_text(
                    json.dumps(
                        {"version": 1, "entries": merged}, ensure_ascii=False, separators=(",", ":")
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp, self.embedding_cache_path)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

    def reload(self) -> None:
        self.cards = []
        with self._cache_lock:
            self._embeddings.clear()
        if self.embedding_cache_path is not None:
            with self._disk_lock:
                loaded = _read_cache_file(self.embedding_cache_path)
            if loaded:
                with self._cache_lock:
                    self._embeddings.update(loaded)
        if not self.knowledge_dir.is_dir():
            return
        for role in VALID_ROLES:
            role_dir = self.knowledge_dir / role.lower()
            if role_dir.is_dir():
                for file_path in sorted(role_dir.glob("*.md")):
                    self._load_markdown_file(role, file_path)
        self._doc_freqs, self._role_total_len, self._card_tfs = {}, {}, {}
        for card in self.cards:
            tf = Counter(card.tokens)
            self._card_tfs[card.rule_id] = tf
            df = self._doc_freqs.setdefault(card.role, Counter())
            for tok in tf:
                df[tok] += 1
            self._role_total_len[card.role] = self._role_total_len.get(card.role, 0) + len(
                card.tokens
            )

    def _load_markdown_file(self, role: str, file_path: Path) -> None:
        text = file_path.read_text(encoding="utf-8")
        doc_id = doc_heading = file_path.stem
        preamble: list[str] = []
        sections: list[tuple[str, str]] = []
        cur_title: str | None = None
        cur_lines: list[str] = []

        for line in text.splitlines():
            if line.startswith("# ") and cur_title is None and doc_heading == doc_id:
                doc_heading = line[2:].strip() or doc_id
            elif line.startswith("## "):
                if cur_title is not None and cur_lines:
                    sections.append((cur_title, "\n".join(cur_lines).strip()))
                cur_title, cur_lines = line[3:].strip(), [line]
            elif cur_title is not None:
                cur_lines.append(line)
            else:
                preamble.append(line)
        if cur_title is not None and cur_lines:
            sections.append((cur_title, "\n".join(cur_lines).strip()))

        if sections:
            pre_body = "\n".join(
                ln for ln in preamble if ln.strip() and not ln.lstrip().startswith(">")
            ).strip()
            if len(pre_body) >= 20:
                sections.insert(0, (doc_heading, f"## {doc_heading}\n{pre_body}"))
        elif text.strip():
            sections = [(doc_heading, text.strip())]

        chunked = [
            chunk
            for t, c in sections
            for chunk in _split_long_section(
                t, c, max_chars=self.max_chunk_chars, overlap=self.chunk_overlap
            )
        ]
        dataset_id = f"local_{role.lower()}"
        for idx, (title, content) in enumerate(chunked, 1):
            if not content:
                continue
            seg_id = f"seg_{idx:03d}"
            chash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            self.cards.append(
                KnowledgeCard(
                    role=role,
                    dataset_id=dataset_id,
                    document_id=doc_id,
                    segment_id=seg_id,
                    title=title,
                    content=content,
                    content_hash=chash,
                    rule_id=compute_rule_id(dataset_id, doc_id, seg_id, chash),
                    source_ref=f"local:dataset/{dataset_id}/document/{doc_id}/segment/{seg_id}#sha256={chash[:16]}",
                    tokens=tuple(tokenize(title + " " + content)),
                )
            )

    def _trip_circuit(self) -> None:
        if self.embedding_error_cooldown_seconds > 0.0:
            with self._cache_lock:
                self._embed_disabled_until = (
                    time.monotonic() + self.embedding_error_cooldown_seconds
                )

    def _vector_scores(self, query: str, cards: list[KnowledgeCard]) -> dict[str, float]:
        if self.llm_client is None or not cards:
            return {}
        with self._cache_lock:
            if time.monotonic() < self._embed_disabled_until:
                return {}
            missing = [c for c in cards if self._cache_key(c) not in self._embeddings]
        if missing:
            for start in range(0, len(missing), self.embedding_batch_size):
                batch = missing[start : start + self.embedding_batch_size]
                try:
                    vectors = self.llm_client.embed([c.content for c in batch])
                except Exception:
                    self._trip_circuit()
                    return {}
                if vectors is None or len(vectors) != len(batch):
                    return {}
                with self._cache_lock:
                    for card, vec in zip(batch, vectors, strict=True):
                        self._embeddings[self._cache_key(card)] = list(vec)
            try:
                self._save_embedding_cache()
            except OSError:
                pass

        q_key = (self.embedding_model, query)
        with self._cache_lock:
            q_vec = self._query_embed_cache.get(q_key)
            if q_vec is not None:
                self._query_embed_cache.move_to_end(q_key)
        if q_vec is None:
            try:
                q_vecs = self.llm_client.embed([query])
            except Exception:
                self._trip_circuit()
                return {}
            if not q_vecs or not q_vecs[0]:
                return {}
            q_vec = list(q_vecs[0])
            with self._cache_lock:
                self._query_embed_cache[q_key] = q_vec
                while len(self._query_embed_cache) > 64:
                    self._query_embed_cache.popitem(last=False)

        with self._cache_lock:
            return {
                c.rule_id: _cosine(q_vec, self._embeddings[self._cache_key(c)])
                for c in cards
                if self._cache_key(c) in self._embeddings
            }

    def search(
        self,
        query: str,
        *,
        roles: list[str] | tuple[str, ...] | None = None,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[tuple[KnowledgeCard, float]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        target_roles = {r.upper() for r in roles} if roles else set(VALID_ROLES)
        pool = [c for c in self.cards if c.role in target_roles]
        if not pool:
            return []

        pool_by_id = {c.rule_id: c for c in pool}
        uniq_q = set(q_tokens)
        n_docs = len(pool)
        pool_df = (
            self._doc_freqs.get(next(iter(target_roles)), Counter())
            if len(target_roles) == 1
            else sum((self._doc_freqs.get(r, Counter()) for r in target_roles), Counter())
        )
        avg_len = sum(self._role_total_len.get(r, 0) for r in target_roles) / max(1, n_docs)

        k1, b = 1.5, 0.75
        lexical: dict[str, float] = {}
        for card in pool:
            tf = self._card_tfs[card.rule_id]
            raw = 0.0
            for tok in q_tokens:
                if freq := tf.get(tok, 0):
                    df = pool_df.get(tok, 0)
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    raw += (
                        idf
                        * (freq * (k1 + 1.0))
                        / (freq + k1 * (1.0 - b + b * (len(card.tokens) / max(1.0, avg_len))))
                    )
            if raw > 0.0:
                cov = sum(1 for tok in uniq_q if tf.get(tok, 0) > 0) / max(1, len(uniq_q))
                lexical[card.rule_id] = min(1.0, (raw / (raw + 5.0)) * (0.2 + 0.8 * math.sqrt(cov)))

        vec_scores = self._vector_scores(query, pool) if self.llm_client is not None else {}
        cand_ids = set(lexical) | {rid for rid, s in vec_scores.items() if s > 0.0}
        if not cand_ids:
            return []
        fused = (
            [
                (
                    pool_by_id[r],
                    0.7 * max(0.0, min(1.0, vec_scores.get(r, 0.0))) + 0.3 * lexical.get(r, 0.0),
                )
                for r in cand_ids
            ]
            if vec_scores
            else [(pool_by_id[r], s) for r, s in lexical.items()]
        )
        ranked = sorted(fused, key=lambda pair: (-pair[1], pair[0].rule_id))
        return [(c, round(s, 4)) for c, s in ranked if s >= min_score][:top_k]

    def execute_plan(
        self, queries: list[dict[str, str]] | dict[str, Any], *, top_k: int = 5
    ) -> dict[str, Any]:
        """Execute validated multi-role knowledge queries and deduplicate retrieved fragments."""
        with get_tracer().start_span(
            "knowledge.execute_plan", kind="retrieval", attributes={"kb.top_k": top_k}
        ) as span:
            items = (
                validate_knowledge_queries(queries, allowed_roles=UPSTREAM_ROLES)
                if isinstance(queries, dict)
                else queries
            )
            span.set_attribute("kb.query_count", len(items))
            collected = [
                card
                for req in items
                for card, _ in self.search(req["query"], roles=[req["role"]], top_k=top_k)
            ]
            merged = merge_knowledge_cards(collected)
            span.set_attribute("kb.rule_count", len(merged["policy_rules"]))
            return merged

    def retrieve_dual_intent(
        self,
        query: str,
        *,
        top_k: int = 4,
        data_min_score: float = 0.25,
        doc_min_score: float = 0.35,
    ) -> dict[str, Any]:
        with get_tracer().start_span(
            "knowledge.retrieve_dual_intent", kind="retrieval", attributes={"kb.top_k": top_k}
        ) as span:
            span.set_content_attribute("kb.query", query)
            data_hits = self.search(
                query, roles=["SCHEMA_DICT"], top_k=top_k, min_score=data_min_score
            )
            doc_hits = self.search(
                query,
                roles=["SOP", "WRITING", "SCENE", "CASE"],
                top_k=top_k,
                min_score=doc_min_score,
            )

            records = [
                {
                    "database": dm.group(1).strip()
                    if (dm := _DATA_TYPE_RE.search(c.content))
                    else "sandbox",
                    "table_name": tm.group(2).strip(),
                    "table_comment": tm.group(1).strip(),
                    "content": c.content,
                    "score": score,
                }
                for c, score in data_hits
                if (tm := _TABLE_RE.search(c.content))
            ]
            documents = [
                {
                    "rule_id": c.rule_id,
                    "title": c.title,
                    "dataset": c.role,
                    "content": c.content,
                    "score": score,
                }
                for c, score in doc_hits
            ]
            intent = decide_kb_intent(query, bool(records), bool(documents))
            result: dict[str, Any] = {"success": bool(records or documents), "intent": intent}
            if records and intent in {"DATA_QUERY", "BOTH"}:
                result["records"] = records
            if documents and intent in {"DOC_QA", "BOTH"}:
                result["documents"] = documents
            span.set_attributes(
                {
                    "kb.intent": intent,
                    "kb.record_count": len(records),
                    "kb.document_count": len(documents),
                    "kb.success": result["success"],
                }
            )
            return result


def decide_kb_intent(query: str, data_hit: bool, doc_hit: bool) -> str:
    if not data_hit and not doc_hit:
        return "NONE"
    if data_hit and not doc_hit:
        return "DATA_QUERY"
    if not data_hit and doc_hit:
        return "DOC_QA"
    d_score = sum(1 for h in DATA_HINTS if h in query)
    doc_score = sum(1 for h in DOC_HINTS if h in query)
    if d_score == 0 and doc_score == 0:
        return "BOTH"
    if d_score > 0 and (doc_score == 0 or d_score >= doc_score * 2):
        return "DATA_QUERY"
    if doc_score > 0 and (d_score == 0 or doc_score >= d_score * 2):
        return "DOC_QA"
    return "BOTH"
