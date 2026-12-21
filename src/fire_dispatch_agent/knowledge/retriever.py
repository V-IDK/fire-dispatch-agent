"""Pure-Python local hybrid retriever (dual BM25 + vector recall, disk cache & smart chunking)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fire_dispatch_agent.config import detect_project_root
from fire_dispatch_agent.llm.gateway import LLMClient
from fire_dispatch_agent.observability import get_tracer

_CACHE_PATH_LOCKS_GUARD = threading.Lock()
_CACHE_PATH_LOCKS: dict[str, threading.RLock] = {}


def _cache_lock_for_path(path: Path | None) -> threading.RLock:
    if path is None:
        return threading.RLock()
    key = str(path)
    with _CACHE_PATH_LOCKS_GUARD:
        lock = _CACHE_PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _CACHE_PATH_LOCKS[key] = lock
        return lock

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

# High-frequency Chinese function chars dropped from unigrams (bigrams still preserved)
_ZH_STOPWORDS = frozenset("的了是在有和与及也就都而或这那把被让对将之个为以于吗呢啊吧呀嘛不")

_TABLE_DICT_MARK = re.compile(r"【字段列表】|数据类型\s*[:：]|表\s*[:：].*?\(\w+\)")
_TABLE_PATTERN = re.compile(r"表[：:]\s*([^\n(（]+?)\s*[（(]\s*([A-Za-z0-9_]+)\s*[)）]")
_DATA_TYPE_PATTERN = re.compile(r"数据类型\s*\*{0,2}\s*[：:]\s*([A-Za-z0-9_\-]+)")
_META_HEADER_LINE_RE = re.compile(r"^(?:表\s*[：:]|数据类型\s*\*{0,2}\s*[：:]|【字段列表】)")
_TOKEN_WORD_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?\n])")


def tokenize(text: str) -> list[str]:
    """Tokenize Chinese + English text into words, Chinese bigrams, and non-stop unigrams."""
    tokens: list[str] = []
    fallback: list[str] = []
    for chunk in _TOKEN_WORD_RE.findall(text.lower()):
        if chunk[0].isascii():
            tokens.append(chunk)
        else:
            fallback.extend(chunk)
            if len(chunk) == 1:
                if chunk not in _ZH_STOPWORDS:
                    tokens.append(chunk)
            else:
                # Bigrams for precision; filtered unigrams for recall without stopword noise
                for idx in range(len(chunk) - 1):
                    tokens.append(chunk[idx : idx + 2])
                tokens.extend(ch for ch in chunk if ch not in _ZH_STOPWORDS)
    return tokens or fallback


def _split_long_section(
    title: str,
    content: str,
    *,
    max_chunk_chars: int,
    chunk_overlap: int,
) -> list[tuple[str, str]]:
    """Split an oversized Markdown section along paragraph/sentence boundaries with overlap."""
    if max_chunk_chars <= 0 or len(content) <= max_chunk_chars:
        return [(title, content)]

    lines = content.splitlines()
    header_lines: list[str] = []
    body_start = 0
    if lines and lines[0].startswith("## "):
        header_lines.append(lines[0])
        body_start = 1
    else:
        header_lines.append(f"## {title}")

    # Preserve leading structured metadata lines (e.g. SCHEMA_DICT table/type/field markers)
    # on every chunk so split table chunks remain discoverable by `retrieve_dual_intent`.
    while body_start < len(lines) and _META_HEADER_LINE_RE.match(lines[body_start].strip()):
        header_lines.append(lines[body_start])
        body_start += 1

    body = "\n".join(lines[body_start:]).strip()
    if not body:
        return [(title, content)]

    prefix = "\n".join(header_lines) + "\n"
    budget = max(120, max_chunk_chars - len(prefix))
    overlap = max(0, min(chunk_overlap, budget // 3))

    # Build atomic units by paragraphs first, then sentences if a paragraph exceeds budget
    units: list[str] = []
    for para in re.split(r"\n{2,}", body):
        para = para.strip()
        if not para:
            continue
        if len(para) <= budget:
            units.append(para)
        else:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if len(sent) <= budget:
                    units.append(sent)
                else:
                    step = max(1, budget - overlap)
                    for pos in range(0, len(sent), step):
                        units.append(sent[pos : pos + budget])

    chunks: list[str] = []
    current = ""
    for unit in units:
        sep = "\n" if current else ""
        if current and len(current) + len(sep) + len(unit) > budget:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n{unit}".strip() if tail else unit
        else:
            current = f"{current}{sep}{unit}" if current else unit
    if current:
        chunks.append(current)

    if len(chunks) <= 1:
        return [(title, f"{prefix}{chunks[0]}" if chunks else content)]
    return [
        (f"{title} ({idx}/{len(chunks)})", f"{prefix}{chunk}")
        for idx, chunk in enumerate(chunks, 1)
    ]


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
    """Pure-Python hybrid retriever with dual BM25 + semantic recall and disk vector cache."""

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
    ) -> None:
        self.knowledge_dir = (
            Path(knowledge_dir).resolve()
            if knowledge_dir is not None
            else (detect_project_root() / "data" / "knowledge").resolve()
        )
        self.llm_client = llm_client
        self.embedding_cache_path = (
            Path(embedding_cache_path).resolve() if embedding_cache_path is not None else None
        )
        self.embedding_model = embedding_model.strip() or "default"
        self.embedding_batch_size = max(1, embedding_batch_size)
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        self.cards: list[KnowledgeCard] = []
        self._doc_freqs: dict[str, Counter[str]] = {}
        self._avg_len: dict[str, float] = {}
        self._card_tfs: dict[str, Counter[str]] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._query_embed_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._disk_lock = _cache_lock_for_path(self.embedding_cache_path)
        self.reload()

    def _cache_key(self, card: KnowledgeCard) -> str:
        return f"{self.embedding_model}:{card.content_hash}"

    def _load_embedding_cache(self) -> None:
        if self.embedding_cache_path is None or not self.embedding_cache_path.is_file():
            return
        with self._disk_lock:
            try:
                raw = json.loads(self.embedding_cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return
        with self._cache_lock:
            for key, vec in entries.items():
                if isinstance(key, str) and isinstance(vec, list) and vec:
                    self._embeddings[key] = [float(v) for v in vec]

    def _save_embedding_cache(self) -> None:
        if self.embedding_cache_path is None:
            return
        with self._disk_lock:
            self.embedding_cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged_entries: dict[str, list[float]] = {}
            if self.embedding_cache_path.is_file():
                try:
                    existing = json.loads(self.embedding_cache_path.read_text(encoding="utf-8"))
                    if isinstance(existing, dict) and isinstance(existing.get("entries"), dict):
                        for k, v in existing["entries"].items():
                            if isinstance(k, str) and isinstance(v, list) and v:
                                merged_entries[k] = [float(x) for x in v]
                except (OSError, ValueError):
                    pass
            with self._cache_lock:
                merged_entries.update(self._embeddings)
                self._embeddings.update(merged_entries)

            payload = {"version": 1, "entries": merged_entries}
            unique_tmp = self.embedding_cache_path.parent / (
                f".{self.embedding_cache_path.name}."
                f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            try:
                unique_tmp.write_text(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
                os.replace(unique_tmp, self.embedding_cache_path)
            finally:
                if unique_tmp.exists():
                    try:
                        unique_tmp.unlink()
                    except OSError:
                        pass

    def reload(self) -> None:
        self.cards = []
        with self._cache_lock:
            self._embeddings.clear()
        self._load_embedding_cache()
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
        doc_heading = doc_id
        preamble_lines: list[str] = []
        sections: list[tuple[str, str]] = []
        current_title: str | None = None
        current_lines: list[str] = []

        for line in text.splitlines():
            if line.startswith("# ") and current_title is None and doc_heading == doc_id:
                doc_heading = line[2:].strip() or doc_id
                continue
            if line.startswith("## "):
                if current_title is not None and current_lines:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                current_title = line[3:].strip()
                current_lines = [line]
            elif current_title is not None:
                current_lines.append(line)
            else:
                preamble_lines.append(line)

        if current_title is not None and current_lines:
            sections.append((current_title, "\n".join(current_lines).strip()))

        # Preserve substantive preamble text above the first `## ` (skip boilerplate `>` notes)
        if sections:
            substantive_preamble = [
                ln for ln in preamble_lines if ln.strip() and not ln.lstrip().startswith(">")
            ]
            preamble_body = "\n".join(substantive_preamble).strip()
            if len(preamble_body) >= 20:
                sections.insert(0, (doc_heading, f"## {doc_heading}\n{preamble_body}"))
        elif text.strip():
            sections = [(doc_heading, text.strip())]

        chunked_sections: list[tuple[str, str]] = []
        for sec_title, sec_content in sections:
            chunked_sections.extend(
                _split_long_section(
                    sec_title,
                    sec_content,
                    max_chunk_chars=self.max_chunk_chars,
                    chunk_overlap=self.chunk_overlap,
                )
            )

        for idx, (title, content) in enumerate(chunked_sections, 1):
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
        self._card_tfs = {}
        by_role: dict[str, list[KnowledgeCard]] = {}
        for card in self.cards:
            self._card_tfs[card.rule_id] = Counter(card.tokens)
            by_role.setdefault(card.role, []).append(card)
        for role, items in by_role.items():
            df: Counter[str] = Counter()
            total_len = 0
            for card in items:
                total_len += len(card.tokens)
                for tok in self._card_tfs[card.rule_id]:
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
        """Dual-path retrieval: pooled BM25 lexical + full-pool semantic vector union fusion."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        target_roles = {r.upper() for r in roles} if roles else set(VALID_ROLES)
        pool = [card for card in self.cards if card.role in target_roles]
        if not pool:
            return []

        pool_by_id = {card.rule_id: card for card in pool}
        unique_query_tokens = set(query_tokens)

        # Compute IDF & avg_len over the combined target pool (eliminates cross-role IDF bias)
        n_docs = len(pool)
        if len(target_roles) == 1:
            only_role = next(iter(target_roles))
            pool_df = self._doc_freqs.get(only_role, Counter())
            pool_avg_len = self._avg_len.get(only_role, 1.0)
        else:
            pool_df = Counter()
            total_pool_len = 0
            for card in pool:
                total_pool_len += len(card.tokens)
                for tok in self._card_tfs[card.rule_id]:
                    pool_df[tok] += 1
            pool_avg_len = total_pool_len / max(1, n_docs)

        # Path 1: BM25 lexical scoring with absolute coverage-weighted saturation (no max_lex floor)
        k1, b = 1.5, 0.75
        lexical_norm: dict[str, float] = {}
        for card in pool:
            tf = self._card_tfs[card.rule_id]
            doc_len = len(card.tokens)
            raw = 0.0
            for tok in query_tokens:
                freq = tf.get(tok, 0)
                if freq == 0:
                    continue
                doc_freq = pool_df.get(tok, 0)
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = freq + k1 * (1.0 - b + b * (doc_len / max(1.0, pool_avg_len)))
                raw += idf * (freq * (k1 + 1.0)) / denom
            if raw > 0.0:
                matched_unique = sum(1 for tok in unique_query_tokens if tf.get(tok, 0) > 0)
                coverage = matched_unique / max(1, len(unique_query_tokens))
                saturated = raw / (raw + 5.0)
                lexical_norm[card.rule_id] = min(
                    1.0,
                    saturated * (0.2 + 0.8 * math.sqrt(coverage)),
                )

        # Path 2: Independent full-pool semantic vector recall (degrades cleanly to BM25 on error)
        vec_scores: dict[str, float] = {}
        if self.llm_client is not None:
            vec_scores = self._vector_scores(query, pool)

        candidate_ids = set(lexical_norm) | {rid for rid, s in vec_scores.items() if s > 0.0}
        if not candidate_ids:
            return []

        fused: list[tuple[KnowledgeCard, float]] = []
        if vec_scores:
            for rid in candidate_ids:
                lscore = lexical_norm.get(rid, 0.0)
                vscore = max(0.0, min(1.0, vec_scores.get(rid, 0.0)))
                fused.append((pool_by_id[rid], 0.7 * vscore + 0.3 * lscore))
        else:
            for rid, lscore in lexical_norm.items():
                fused.append((pool_by_id[rid], lscore))

        ranked = sorted(fused, key=lambda pair: (-pair[1], pair[0].rule_id))
        return [(c, round(s, 4)) for c, s in ranked if s >= min_score][:top_k]

    def _get_query_embedding(self, query: str) -> list[float] | None:
        if self.llm_client is None:
            return None
        cache_key = (self.embedding_model, query)
        with self._cache_lock:
            cached = self._query_embed_cache.get(cache_key)
            if cached is not None:
                self._query_embed_cache.move_to_end(cache_key)
                return cached
        try:
            q_vecs = self.llm_client.embed([query])
        except Exception:
            return None
        if not q_vecs or not q_vecs[0]:
            return None
        vec = [float(v) for v in q_vecs[0]]
        with self._cache_lock:
            self._query_embed_cache[cache_key] = vec
            while len(self._query_embed_cache) > 64:
                self._query_embed_cache.popitem(last=False)
        return vec

    def _vector_scores(self, query: str, cards: list[KnowledgeCard]) -> dict[str, float]:
        if self.llm_client is None or not cards:
            return {}
        with self._cache_lock:
            missing = [c for c in cards if self._cache_key(c) not in self._embeddings]
        if missing:
            added_any = False
            for start in range(0, len(missing), self.embedding_batch_size):
                batch = missing[start : start + self.embedding_batch_size]
                try:
                    vectors = self.llm_client.embed([c.content for c in batch])
                except Exception:
                    return {}
                if vectors is None or len(vectors) != len(batch):
                    return {}
                with self._cache_lock:
                    for card, vec in zip(batch, vectors, strict=True):
                        self._embeddings[self._cache_key(card)] = [float(v) for v in vec]
                added_any = True
            if added_any:
                try:
                    self._save_embedding_cache()
                except OSError:
                    pass

        q_vec = self._get_query_embedding(query)
        if q_vec is None:
            return {}
        with self._cache_lock:
            return {
                c.rule_id: _cosine(q_vec, self._embeddings[self._cache_key(c)])
                for c in cards
                if self._cache_key(c) in self._embeddings
            }

    def execute_plan(
        self,
        plan: dict[str, Any],
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Validate & execute a multi-role upstream knowledge query plan and dedup fragments."""
        with get_tracer().start_span(
            "knowledge.execute_plan",
            kind="retrieval",
            attributes={"kb.top_k": top_k},
        ) as span:
            validated = validate_knowledge_queries(plan, allowed_roles=UPSTREAM_ROLES)
            span.set_attribute("kb.query_count", len(validated))
            collected: list[KnowledgeCard] = []
            for req in validated:
                hits = self.search(req["query"], roles=[req["role"]], top_k=top_k)
                collected.extend(card for card, _ in hits)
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
        """Retrieve both schema-dict (DATA_QUERY) and SOP/writing docs (DOC_QA) with intent."""
        with get_tracer().start_span(
            "knowledge.retrieve_dual_intent",
            kind="retrieval",
            attributes={"kb.top_k": top_k},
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
    """Classify KB intent combining retrieval hits with DATA_HINTS / DOC_HINTS.

    When both data and doc hints appear in balanced proportions (e.g. '水压标准是多少' or
    compound data+SOP questions), return `BOTH` rather than discarding one branch.
    """
    if not data_hit and not doc_hit:
        return "NONE"
    if data_hit and not doc_hit:
        return "DATA_QUERY"
    if not data_hit and doc_hit:
        return "DOC_QA"
    data_score = sum(1 for hint in DATA_HINTS if hint in query)
    doc_score = sum(1 for hint in DOC_HINTS if hint in query)
    if data_score == 0 and doc_score == 0:
        return "BOTH"
    if data_score > 0 and doc_score == 0:
        return "DATA_QUERY"
    if doc_score > 0 and data_score == 0:
        return "DOC_QA"
    if data_score >= doc_score * 2:
        return "DATA_QUERY"
    if doc_score >= data_score * 2:
        return "DOC_QA"
    return "BOTH"
