# Architecture Specification — Fire Dispatch Agent

> **Status**: Finalized Baseline (v0.1)  
> **Scope**: Unified pure-Python firefighting dispatch & command AI agent, bridging upstream evidence-grounded call intake with downstream multi-source command Q&A via a shared `incident_id` storage hub.

---

## 1. Design Goals & Principles

1. **Single Unified Pure-Python Runtime (`>=3.11`)**: Unify the upstream emergency call intake/admission/reporting pipeline and the downstream command Q&A ReAct agent into one cohesive Python codebase.
2. **Zero External Platform Lock-In**: Eliminate hard dependencies on external workflow platforms, Docker, intranet database/object-storage services, and vendor-specific cloud LLM/ASR SDKs. Any OpenAI-compatible Chat Completions endpoint works in `live` mode.
3. **Deterministic Guardrails Around Non-Deterministic LLMs**:
   - **Evidence grounding**: Every extracted incident claim must map to exact character offsets (`0 <= start < end <= len(text)` and `turn.text[start:end] == quote`) and match the turn's adjudicated speaker role.
   - **Event-sourced state machine**: State changes pass through a 7-operation topological DAG backed by an append-only SQLite event log enforced by `BEFORE UPDATE`/`BEFORE DELETE` triggers.
   - **Anti-hallucination domain red lines**: 23 firefighting slots with explicit polarity preservation, `null != 0` casualty guards, numeric (Arabic + Chinese) cross-checks, and district-in-address containment checks.
   - **Controlled Text-to-SQL**: Deterministic 3-tier routing, on-demand `SKILL.md` section slicing, parameterized `sqlId` templates, and `sqlglot` AST enforcement guaranteeing single-statement read-only SQL.
4. **End-to-End `incident_id` Continuity**: Facts, raw transcript evidence, 3-column reportable views, and rendered initial reports written by the upstream intake pipeline are immediately queryable by the downstream command agent for the active `incident_id`.
5. **Out-of-the-Box Offline Reproducibility**: Ship a fully synthetic SQLite sandbox and deterministic offline replay provider (`FDA_MODE=offline`) so all unit tests, integration tests, and CLI demos run with zero API keys and zero real incident data.

---

## 2. Four-Layer System Skeleton (9 Modules)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Layer 4: Unified Interfaces                                            │
│     • cli.py   — CLI (`fda replay`, `fda intake`, `fda chat`, `serve`)  │
│     • api/     — FastAPI + SSE streaming + optional same-origin SPA     │
│     • web/     — Optional React + TypeScript + Vite + ECharts Web UI    │
├───────────────────────────────────┬─────────────────────────────────────┤
│  Layer 3A: Upstream Intake        │  Layer 3B: Downstream Command       │
│     • intake/     audio/turns,    │     • command/                      │
│                   role guard,     │       - 3-tier deterministic router │
│                   proposal build  │       - SKILL.md section slicer     │
│     • admission/  char-slice chk, │       - sqlId template catalog      │
│                   7-op DAG SM,    │       - sqlglot AST read-only guard │
│                   3-column view   │       - upstream fact/evidence tool │
│     • reporting/  num/district    │       - group-chat & chart fusion   │
│                   T001/T005 draft │       - Pi session-tree compactor   │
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
│     • config.py      — Typed `.env` settings (`offline` / `live` modes) │
│     • json_utils.py  — Canonical JSON, strict parser & StrictValidator  │
│     • llm/           — OpenAI gateway (retry/fallback/stream) & mock    │
│     • knowledge/     — Dual BM25+vector retriever, disk cache & chunks   │
│     • observability/ — Contextvars span tracer, JSONL & optional OTel   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. End-to-End Data Flow (`incident_id` Bridge)

```mermaid
flowchart LR
    subgraph UP["Upstream: Call Intake & Verified Initial Report"]
        A["Call Transcript / Audio<br/>(task_input.json / optional ASR)"] --> B["intake/<br/>Speaker-Role Guard + Proposal Compiler"]
        KB[("knowledge/<br/>SCENE / ALIAS / WRITING / CASE / SOP")] --> B
        B --> C["admission/<br/>Char-Slice Check + 7-Op DAG"]
        C --> DB[("storage/<br/>Unified SQLite Hub<br/>keyed by incident_id")]
        DB --> D["reporting/<br/>Numeric & District Verifier<br/>T001 / T005 + Pending Checks"]
        D --> DB
    end

    subgraph DOWN["Downstream: Multi-Source Command Q&A"]
        Q["Commander Query<br/>(+ optional incident_id)"] --> R["command/router<br/>YAML -> Bigram -> Hybrid KB"]
        KB --> R
        R --> S["command/skill & sql_catalog<br/>Section Slicer + sqlId Templates"]
        S --> AG["command/agent<br/>ReAct Loop + Session-Tree Compactor"]
        AG --> T1["Upstream Read Tools<br/>(3-col view, quotes, pending checks, report)"]
        AG --> T2["AST-Guarded SQL + Group Chat<br/>(sqlId / sqlglot SELECT-only)"]
        DB <--> T1
        DB <--> T2
        AG --> OUT["cli.py / api/<br/>Streaming Thinking + Tables + Charts"]
    end
```

### How Upstream Feeds Downstream
1. When an emergency call is processed, `intake/` + `admission/` assign/bind an `incident_id`, commit append-only events, the projected 3-column view (`current` / `unresolved` / `disputed`), and verbatim turn evidence into `storage/`, and safely upsert a non-destructive initial skeleton row into `incidents` (`status='已接警待到场'`) so brand-new incidents are immediately SQL-queryable without overwriting pre-existing dispatch rows.
2. `reporting/` verifies numeric quantifiers and district containment, renders the `T001` or `T005` initial report plus **《重点待核》(Pending Verification)** items, persists the report snapshot under the same `incident_id`, and enriches placeholder fields (`district`, `category_code`, `category_name`) on upstream-created `incidents` rows.
3. When a commander later asks questions about that active `incident_id` (e.g., *"被困人数核实了吗？报警人原话怎么说？现场最新反馈是什么？周边500米有哪些消火栓和消防站？"*), `command/` fuses three sources on a unified UTC timeline (`get_incident_situation_timeline` + multi-call `get_upstream_incident_context`):
   - **All upstream calls & unclosed views** from `storage/` (`caller_unverified`: facts, exact quotes across every `call_id`, disputed/unresolved items, pending checks, initial reports);
   - **Formal dispatch, field updates & geospatial/resource sandbox tables** (`field_confirmed`) via `sqlId` or AST-validated SQL (with symmetric auto-fusion when reading field-situation tables);
   - **Live unretracted incident group-chat messages** (`group_live`) linked to the same `incident_id`.

---

## 4. Module Boundaries & Responsibilities (`src/fire_dispatch_agent/`)

| Module | Layer | Core Responsibilities | Key Invariants / Contracts |
|---|---|---|---|
| `config.py` | Foundation | Pydantic Settings loader for `.env` (`FDA_MODE`, OpenAI-compatible URL/model/key, retry/JSON fallback, paths, tracing, optional embedding & ASR flags). | Never hardcode keys; hide keys from `repr()`/`safe_dump()`; default `FDA_MODE=offline`. |
| `json_utils.py` | Foundation | Pure Layer 1 canonical JSON serializer (`json_dumps_canonical`, `canonical_hash`), `strict_json_loads` (rejecting duplicate keys / NaN / Inf), and `StrictValidator` (`bool != int`). | Zero upward dependencies; shared cleanly by `llm/` and `admission/`. |
| `llm/` | Foundation | Provider-agnostic `httpx` OpenAI-compatible client (pooled sync/async clients with lifespan teardown, retries, leading-system JSON fallback & self-repair, sync/async SSE streaming & `acomplete_json`/`aembed`), bounded attempt ledger, and offline replay mock. | Every LLM call attempt & schema validation outcome is recorded; offline replay requires zero network; Layer 1 never imports Layer 2/3. |
| `knowledge/` | Foundation | Pure-Python dual-path hybrid retriever (pooled BM25 + batched semantic vector union fusion with BM25 fallback, locked atomic disk embedding cache, schema-metadata-preserving overlap chunking) over sanitized corpora (`SCENE`, `ALIAS`, `WRITING`, `CASE`, `SOP`, `SCHEMA_DICT`). | Deterministic `rule_id` deduplication via `dataset/document/segment/content_hash`; zero score-floor inflation on unrelated queries. |
| `observability/` | Cross-Cutting | Zero-dependency `contextvars` parent-child span tracer (`use_tracer` request isolation, safe async-generator teardown, lazy `Settings` init) covering intake, admission, reporting, RAG, LLM calls & ReAct tools; bounded in-memory tree store, append-only JSONL exporter, and optional OpenTelemetry bridge. | Auto-redacts secret keys and secret values (`Bearer`/`sk-`/URL creds); never breaks business logic or drops spans on generator close. |
| `intake/` | Upstream | `A_v2` `task_input` contract gate (`assert_valid`); optional 16kHz WAV prep, `faster-whisper` ASR & diarization interval alignment (`align_speaker_id`); strict same-cluster speaker-role adjudication (`caller`/`dispatcher`/`unknown`); knowledge-augmented open proposal compiler (`$defs`-compact `ROWS_SCHEMA`). | Cross-cluster citations rejected; mixed clusters downgrade to `unknown`; multi-segment runs enforce append-only prefix consistency. |
| `admission/` | Upstream | `A_v2` `task_input` entry contract validator; 23-slot rule checks (covering both direct slot names and mapped `initial.*` upstream relations); identity hash verification; character-level citation slice verification; 7-op topological DAG execution with ordinal multi-segment `state_version` and incremental event deltas; 3-column reportable view projector. | `0 <= start < end <= len(text)` and `turn.text[start:end] == quote`; `source_kind == turn.role`; only `location_status == "located"` evidence enters committed views/timelines; cycles fail hard. |
| `reporting/` | Upstream | Post-admission extraction of `initial.*` sections across all verified evidence turns (preserving multi-turn `context_required` citations); Arabic + Chinese numeral regex verification; district-in-address containment check; `T001` (general) & `T005` (social/public rescue) Markdown renderer + *Pending Verification* list. | Never emit unverified numbers or out-of-address districts; preserve `null` vs `0` distinction. |
| `storage/` | Shared Hub | Unified SQLite schema, migrations, and typed repository layer connecting upstream and downstream by `incident_id`: append-only `admission_events` & `admission_batches`, `incident_views`, `incident_reports`, `pipeline_checkpoints`, non-destructive upstream-to-`incidents` projection, single-connection dossier & UTC-normalized multi-source timeline builder (`build_incident_timeline`), synthetic command tables (`incidents`, `dispatched_units`, `field_updates`, `fire_stations`, `hydrants`, `key_units`, `fire_stats`), `group_messages`, and conversation history (`conversations` with `active_leaf_id` and append-only `session_entries` tree). | Event table is strictly append-only via SQLite `BEFORE UPDATE`/`BEFORE DELETE` triggers; `session_entries` forbids `UPDATE` via trigger so compacted raw entries stay intact and serve Q&A history directly; upstream projection never clobbers dispatched rows; synthetic seed is idempotent and deterministic. |
| `command/` | Downstream | 3-tier deterministic router (YAML `strong`/`normal`/`exclude`/`minScore` → character bigram matcher `>= 0.45` → local hybrid KB); `SKILL.md` `## ` section slicer; `sqlId` parameterized template catalog (`?` binding); `sqlglot` AST read-only SQL guard; ReAct loop; multi-call upstream evidence/report tool & unified multi-source situation timeline tool (`get_incident_situation_timeline`); symmetric prefetch & auto-fusion across calls, field updates & group chat; structured chart emitter; Pi-inspired `ContextCompactor` (Cumulative Summary + Recent Tail via `first_kept_entry_id`, iterative compaction, tree branching, structural oversized tool-output/args pruning, and atomic tool-call pairing). | Prefer `sqlId` templates over free-hand SQL; reject any non-`SELECT`/multi-statement/DDL/DML/PRAGMA/ATTACH query via `sqlglot` AST; distinguish `caller_unverified` / `group_live` / `field_confirmed`; project LLM context by entry IDs without mutating raw history and preserve `null != 0` during compaction. |
| `api/`, `cli.py` & `web/` | Interfaces | `cli.py` (`fda seed`, `fda replay`, `fda intake` JSON or optional 16kHz `.wav`, `fda chat` with `/compact`/`/tree`/`/branch`, `fda serve`), FastAPI SSE server (`/health`, `/api/fixtures`, `/api/intake`, `/api/incidents`, `/api/incidents/{incident_id}`, `/media/{media_id}`, `/api/chat`, `/api/chat/stream`, `/api/conversations`, `/messages|tree|compact|branch`, `/api/traces`) emitting thinking, progress, token-level text deltas, structured tables, and charts, plus optional `web/` React + TypeScript + Vite SPA served same-origin when `web/dist/` is built. | Both CLI and API share identical service orchestration and run in `offline` or `live` mode; Python runtime never requires Node.js to run. |

---

## 5. Core Domain Guardrails

### 5.1 23 Emergency Slots & Anti-Hallucination Red Lines (`configs/field_definitions.csv`)
- **Event & Location**: `event_type` (never infer confirmed fire from smoke alone), `incident_address` (never substitute `caller_location`), `caller_location`, `reference_location`, `observed_phenomenon` (preserve smoke/fire/odor distinction).
- **Building & Floor**: `building_total_floors` (never copy `incident_floor`), `incident_floor` (negative values allowed for basements; never guess), `person_floor`, `building_structure` (never infer from place name).
- **Persons & Casualties (Strictest Red Lines)**: `trapped_status` (preserve source polarity, no double negation), `trapped_count` (`null != 0`, never average ranges), `inside_count` (distinct from trapped), `evacuated_count` (distinct from rescued), `rescued_count`, `civilian_injured_count`, `civilian_dead_count`, `team_injured_count`, `team_dead_count` (never mix civilian and firefighter counts; never write `0` without source), `injury_description`, `evacuation_status` (never treat an instruction as a completed action).
- **Hazards & Cause**: `hazard_material` (no guessing from venue type), `access_condition` (distinguish current state vs advice), `fire_cause` (never fabricate from common sense).

### 5.2 Admission Engine Operations (7-Op DAG)
Supported operations executed in `depends_on` topological order (cycles rejected immediately):
- `ADD`
- `CORRECT`
- `CONFIRM`
- `RETRACT`
- `UPDATE_EVENT_STATE`
- `LINK_CONFLICT`
- `NO_OP`

### 5.3 Read-Only SQL Enforcement (`command/sql_guard.py`)
Every dynamic SQL statement is parsed with `sqlglot` (SQLite dialect) before execution:
- Exactly **one** statement permitted (no `;`-chained multi-statements).
- Top-level expression must be read-only (`SELECT` or `WITH ... SELECT`).
- Walk full AST to reject any write/DDL/admin/file-access node (`INSERT`, `UPDATE`, `DELETE`, `REPLACE`, `DROP`, `ALTER`, `CREATE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `TRANSACTION`).
- Enforce a domain table allowlist (`DEFAULT_ALLOWED_SQL_TABLES`) so read-only queries cannot read private/internal tables (`conversations`, `session_entries`, `pipeline_checkpoints`, `admission_events`, `admission_batches`, `sqlite_*`).
- Enforce row limit cap and read-only SQLite connection mode (`mode=ro` URI) as defense in depth.

---

## 6. Data, Privacy & Security Boundaries

- **Zero Real Incident Data**: All transcripts, fixtures, SQLite seed rows, `SKILL.md` examples, and knowledge base documents must be 100% synthetic or public-standard abstractions. Never include real emergency recordings, real case IDs, real addresses/phone numbers, or private intranet table dumps.
- **Zero Secrets in Repository**: Credentials are supplied strictly via environment variables (`.env` is gitignored; `.env.example` documents keys only).
- **No Heavy Binaries in Git**: Local ASR/diarization `.onnx` models, runtime SQLite outputs (`runs/`), and temporary logs stay out of version control.
