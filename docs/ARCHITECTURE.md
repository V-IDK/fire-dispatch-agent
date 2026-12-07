# Architecture Specification — Fire Dispatch Agent

## 1. Design Goals

1. **Single Unified Pure-Python Runtime**: Merge the upstream call-intake/admission pipeline and downstream command Q&A ReAct agent into one cohesive Python (`>=3.11`) codebase.
2. **Zero External Platform Lock-In**: Remove hard dependencies on Dify, Docker, intranet MySQL/MongoDB/SeaweedFS, and vendor-specific cloud ASR/LLM SDKs.
3. **Deterministic Guardrails Around Non-Deterministic LLMs**:
   - Every factual claim extracted from an emergency call is bound to exact character offsets (`turn.text[start:end] == quote`).
   - State mutations pass through a 7-operation topological state machine backed by an append-only SQLite event log.
   - Command queries are routed deterministically (YAML scenario scoring → bigram canonical matching → local hybrid KB), grounded by curated `sqlId` templates, and verified by `sqlglot` AST read-only inspection.
4. **Out-of-the-Box Reproducibility**: Provide a fully synthetic SQLite sandbox and deterministic offline replay mode so all tests and end-to-end demos execute without API keys or real incident data.

---

## 2. Package Boundaries (`src/fire_dispatch_agent/`)

| Package | Responsibility |
|---|---|
| `config.py` | Typed environment configuration (`FDA_MODE=offline|live`, OpenAI-compatible endpoint, paths). |
| `llm/` | Provider-agnostic OpenAI-compatible HTTP client (`httpx`), JSON Schema structured output helper, attempt call ledger, and deterministic offline replay provider. |
| `knowledge/` | Pure-Python local hybrid retriever (BM25/lexical + optional OpenAI-compatible embeddings) with deterministic `rule_id` deduplication across `SCENE`, `ALIAS`, `WRITING`, `CASE`, and `SOP` corpora. |
| `intake/` | Audio normalization (16kHz WAV), optional local ASR/diarization hooks, strict same-cluster speaker-role adjudication, and open-relation proposal compiler. |
| `admission/` | Core deterministic engine: identity hash checks, character-level citation slice verification, 7-op DAG execution (`ADD`, `CORRECT`, `CONFIRM`, `RETRACT`, `UPDATE_EVENT_STATE`, `LINK_CONFLICT`, `NO_OP`), append-only SQLite event store, replay consistency verification, and 3-column reportable view (`current` / `unresolved` / `disputed`). |
| `reporting/` | Post-admission numeric quantifier verification (Arabic + Chinese numerals), district containment validation, and `T001` / `T005` Markdown initial report rendering with *Pending Verification* items. |
| `command/` | Multi-source ReAct command agent: 3-tier deterministic router, `SKILL.md` section slicer, `sqlId` parameterized SQL catalog, `sqlglot` AST read-only single-statement SQL guard, group-chat context fusion, structured chart emitter, and message-trimming memory hook. |
| `api/` | FastAPI HTTP + SSE streaming server exposing intake, incident state inspection, and command Q&A endpoints. |
| `cli.py` | Unified command-line interface (`fda replay`, `fda intake`, `fda chat`, `fda serve`). |

---

## 3. Data & Security Boundaries

- **No Real Incident Data**: All fixtures, transcripts, database seeds, and knowledge documents in this repository are strictly synthetic or public-standard abstractions.
- **No Hardcoded Secrets**: All credentials are injected exclusively via environment variables (`.env` is gitignored; `.env.example` documents required keys).
- **Read-Only SQL Enforcement**: Dynamic SQL execution parses every query into a `sqlglot` AST and rejects any non-`SELECT` / multi-statement / write / DDL / PRAGMA / attach expressions before touching the database.
