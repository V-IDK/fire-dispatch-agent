# Architecture Specification — Fire Dispatch Agent

> **Status**: Streamlined Live-First Architecture (v0.2)  
> **Scope**: Unified pure-Python firefighting dispatch & command AI agent, bridging upstream evidence-grounded call intake with downstream multi-source command Q&A via a shared `incident_id` storage hub.

---

## 1. Design Goals & Principles

1. **Single Unified Pure-Python Runtime (`>=3.11`, Live-First)**: Unify upstream emergency call intake/admission/reporting and downstream command Q&A ReAct agent into one concise, synchronous pure-Python core (FastAPI streams sync SSE generators off the event loop via Starlette's threadpool — zero sync/async mirror duplication).
2. **Zero External Platform Lock-In**: No Dify, Docker, intranet DBs, or vendor-locked orchestration platforms. Any OpenAI-compatible `/chat/completions` (and optional `/embeddings`) endpoint works via the official `openai` Python SDK with configurable `base_url`.
3. **Validate Once at External & LLM Boundaries**:
   - External user inputs (`task_input` A_v2 entry contract, HTTP fixture/media IDs) are validated once at system entry.
   - Non-deterministic LLM outputs are validated once at their output boundaries: same-cluster speaker roles, `extract_rows.1` compilation + 23-slot anti-hallucination red lines (`null != 0`, smoke ≠ confirmed fire, civilian/team separation), Arabic+Chinese numeral & district-in-address report checks, and `sqlglot` single-statement read-only SQL AST + table allowlist.
   - Internal Python-to-Python hops trust upstream code output without redundant re-validation.
4. **End-to-End `incident_id` Continuity**: Facts, verbatim turn evidence, 3-column reportable views, and initial reports persisted by upstream intake are immediately queryable by the downstream command agent on the same `incident_id`.

---

## 2. Four-Layer System Skeleton

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 4: Unified Interfaces                                            │
│     • cli.py   — CLI (`fda seed`, `fda replay`, `fda intake`, `chat`,   │
│                  `serve`)                                               │
│     • api/     — FastAPI + SSE streaming + optional same-origin SPA     │
│     • web/     — Optional React + TypeScript + Vite + ECharts Web UI    │
├───────────────────────────────────┬─────────────────────────────────────┤
│  Layer 3A: Upstream Intake        │  Layer 3B: Downstream Command       │
│     • intake/     audio/turns,    │     • command/                      │
│                   role guard,     │       - 3-tier deterministic router │
│                   proposal build  │       - SKILL.md section slicer     │
│     • admission/  A_v2 entry gate,│       - sqlId template catalog      │
│                   23-slot redline,│       - sqlglot AST read-only guard │
│                   7-op DAG SM,    │       - upstream fact/evidence tool │
│                   3-column view   │       - group-chat & chart fusion   │
│     • reporting/  num/district    │       - session-tree compactor      │
│                   T001/T005 draft │                                     │
├───────────────────────────────────┴─────────────────────────────────────┤
│  Layer 2: Shared Data Hub (`storage/`)                                  │
│     • Unified SQLite engine keyed by `incident_id`:                     │
│       (1) Append-only admission event ledger + 3-col view + reports     │
│       (2) Synthetic command sandbox (incidents, units, stations,        │
│           hydrants, key sites, historical stats)                        │
│       (3) Incident group-chat messages (unretracted + media metadata)   │
│       (4) Append-only conversation session tree (`session_entries` +    │
│           `active_leaf_id`) for lossless compaction & branching         │
├─────────────────────────────────────────────────────────────────────────┤
│  Layer 1: Shared Foundation & Cross-Cutting Observability               │
│     • config.py      — Typed `.env` settings (live OpenAI-compatible)   │
│     • json_utils.py  — Canonical JSON, strict parser & StrictValidator  │
│     • llm/           — Thin `openai` SDK gateway (auto-retry/SSE + JSON │
│                        fallback/self-repair/compat/embeddings)          │
│     • knowledge/     — Dual BM25+vector retriever, disk cache & chunks  │
│     • observability/ — Contextvars span tracer, ring store & JSONL      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Module Boundaries & Responsibilities (`src/fire_dispatch_agent/`)

| Module | Layer | Core Responsibilities | Key Boundary Invariants |
|---|---|---|---|
| `config.py` | Foundation | Pydantic Settings loader for `.env` (OpenAI-compatible URL/model/key, retry/JSON fallback, paths, tracing, optional embedding & ASR flags). | Never hardcode keys; redact keys in `repr()`/`safe_dump()`. |
| `json_utils.py` | Foundation | Pure Layer 1 canonical JSON (`json_dumps_canonical`, `canonical_hash`), `strict_json_loads`, and `StrictValidator` (`bool != int`). | Zero upward dependencies. |
| `llm/` | Foundation | Thin wrapper over the official `openai` SDK (`OpenAI(base_url=...)`) handling connection pooling, retries, and SSE natively while adding `max_completion_tokens`/no-`temperature`/`stream_options` 400 auto-adaptation, `json_schema -> json_object -> none` fallback + self-repair, `<think>` & parallel `tool_calls` guard, and cross-origin embedding key isolation. | All LLM calls are traced via `observability/`; Layer 1 never imports Layer 2/3. |
| `knowledge/` | Foundation | Pure-Python dual-path hybrid retriever (BM25 + batched semantic vector union fusion, locked atomic disk embedding cache, dead-endpoint circuit breaker, overlap chunking) over `SCENE`, `ALIAS`, `WRITING`, `CASE`, `SOP`, `SCHEMA_DICT`. | Deterministic `rule_id` deduplication via `dataset/document/segment/content_hash`. |
| `observability/` | Cross-Cutting | Zero-dependency `contextvars` parent-child span tracer (`use_tracer` request isolation), secret redaction, bounded in-memory ring store (`/api/traces`), and optional JSONL export/hydration. | Auto-redacts secret keys and tokens (`Bearer`/`sk-`/URL creds). |
| `intake/` | Upstream | `A_v2` `task_input` entry contract gate; optional 16kHz WAV/ASR; strict same-cluster speaker-role adjudication; single-pass `extract_rows.1` LLM output validator & whole-turn evidence materializer; multi-segment append-only prefix consistency check. | Validate LLM outputs once at boundary; cross-cluster role citations rejected; mixed clusters downgrade to `unknown`. |
| `admission/` | Upstream | `A_v2` entry validator; 23-slot anti-hallucination red lines (`configs/field_definitions.csv`, covering direct slots & `initial.*` aliases); 7-op topological DAG (`ADD`, `CORRECT`, `CONFIRM`, `RETRACT`, `UPDATE_EVENT_STATE`, `LINK_CONFLICT`, `NO_OP`) with cycle rejection; 3-column reportable view projector (`current` / `unresolved` / `disputed`). | `null != 0` for casualties/trapped; smoke ≠ confirmed fire; no double-negation; civilian/team separation; cycles fail hard. |
| `reporting/` | Upstream | Projection of `initial.*` fields with Arabic + Chinese numeral verification; LLM `T001`/`T005` routing with district-in-address containment and verbatim template slot verification; Markdown renderer + *Pending Verification* list. | Never emit unverified numbers or out-of-address districts. |
| `storage/` | Shared Hub | Unified SQLite schema and repository connecting upstream & downstream by `incident_id`: append-only `admission_events`/`admission_batches`, `incident_views`, `incident_reports`, `pipeline_checkpoints`, non-destructive upstream-to-`incidents` projection, shared `get_upstream_context`, `build_incident_timeline`, `get_incident_dossier`, synthetic sandbox tables, `group_messages`, and append-only `session_entries` tree. | `admission_events` forbids `UPDATE`/`DELETE` via SQLite triggers; `session_entries` forbids `UPDATE`; `BEGIN IMMEDIATE` write transactions. |
| `command/` | Downstream | 3-tier deterministic router (YAML → bigram matcher `>= 0.45` → hybrid KB); `SKILL.md` `## ` section slicer; `sqlId` parameterized template catalog (`?` binding); `sqlglot` AST read-only SQL guard + table allowlist; single sync ReAct loop with streaming SSE; multi-source situation prefetch & auto-fusion; chart emitter; session-tree `ContextCompactor`. | Prefer `sqlId` templates; reject any non-`SELECT`/multi-statement/DDL/DML/unauthorized-table SQL via `sqlglot` AST + `mode=ro`; distinguish `caller_unverified` / `group_live` / `field_confirmed`. |
| `api/`, `cli.py` & `web/` | Interfaces | `cli.py` (`fda seed`, `fda replay`, `fda intake`, `fda chat`, `fda serve`), FastAPI server (`/health`, `/api/fixtures`, `/api/intake`, `/api/incidents`, `/api/incidents/{id}`, `/media/{media_id}`, `/api/chat`, `/api/chat/stream` SSE, `/api/conversations/*`, `/api/traces/*`), plus optional same-origin `web/` React SPA. | Sync generators streamed via Starlette threadpool; path traversal blocked on fixture/media IDs. |

---

## 4. Data, Privacy & Security Boundaries

- **Zero Real Incident Data**: All transcripts, fixtures, SQLite seed rows, `SKILL.md` examples, and knowledge docs are 100% synthetic or public-standard abstractions.
- **Zero Secrets in Repository**: Credentials enter strictly through `.env` (gitignored; `.env.example` documents keys only).
- **No Heavy Binaries in Git**: Local models (`models/`), runtime SQLite outputs (`runs/`), and build artifacts (`web/dist/`) stay out of version control.
