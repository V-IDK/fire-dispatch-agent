# 🔥 Fire Dispatch Agent

**End-to-end firefighting dispatch & command AI agent: evidence-grounded voice intake, event-sourced admission, anti-hallucination initial reporting, and multi-source Text-to-SQL command Q&A.**

**端到端消防接处警与指挥大模型智能体**：覆盖从 **119/911 报警接入 → 字符级证据溯源与事件溯源准入 → 防幻觉《警情初报》生成 → 实时指挥多源取数与研判问答** 的完整闭环。

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Architecture: Pure Python](https://img.shields.io/badge/stack-Pure%20Python%20%7C%20Zero%20Dify-orange.svg)](#architecture--系统架构)

---

## Quickstart / 30 秒零密钥开箱体验

No API keys, Docker, Dify, MySQL, or MongoDB required. Default mode is `FDA_MODE=offline` with a deterministic replay provider and synthetic SQLite sandbox (fictional city **"明湖市"**).

```bash
# 1. Install editable package with FastAPI + dev extras (Python >= 3.11)
pip install -e ".[api,dev]"

# 2. Run the full end-to-end offline replay demo:
#    seeds SQLite sandbox -> processes synthetic 119 call -> outputs T001 report
#    -> queries upstream quotes, nearby 500m hydrants/stations, and 3-year trend charts
fda replay

# 3. Process a single call transcript JSON (T001 residential or T005 waterlogging)
fda intake data/fixtures/call_fire_residential.json
fda intake data/fixtures/call_social_waterlogging.json

# 4. Ask the downstream Command Q&A agent (one-shot or interactive REPL)
fda chat "这起警情现在被困人数核实了吗？报警人原话怎么说的？" --incident-id INC_SYN_2026_0001
fda chat "近三年明湖市火灾警情总体趋势如何？" --json
fda chat --incident-id INC_SYN_2026_0001

# 5. Start the unified FastAPI + SSE server (automatically serves web/dist if built)
fda serve --host 127.0.0.1 --port 8000

# 5b. (Optional) Build or develop the React + TypeScript Web UI (Node >= 20)
cd web && npm install && npm run build   # production SPA served at http://127.0.0.1:8000
# or for hot-reload development alongside `fda serve`:
# cd web && npm run dev                  # Vite dev server at http://127.0.0.1:5173

# 6. Run the full offline test suite & linter
pytest -v
ruff check src tests
```

### Live LLM Mode / 接入真实大模型

Copy `.env.example` to `.env` and switch `FDA_MODE=live` with **any OpenAI-compatible Chat Completions API** (OpenAI, DashScope/Qwen, DeepSeek, GLM, vLLM, Ollama):

```bash
cp .env.example .env
# Edit .env:
#   FDA_MODE=live
#   FDA_LLM_BASE_URL=https://api.openai.com/v1
#   FDA_LLM_API_KEY=your-key-here
#   FDA_LLM_MODEL=gpt-4o-mini
```

---

## Sample Verified Output (`fda replay`) / 实测输出示例

Running `fda replay` produces a verified `T001` initial report with strict anti-hallucination markers (`疑似火情`, `2 人（待核）`, `未取得明确人数` instead of fabricated `0`) and immediately bridges the same `incident_id` (`INC_SYN_2026_0001`) into downstream command Q&A:

```markdown
# 东城区疑似火情初报底稿

**警情ID**　INC_SYN_2026_0001
**通话**　CALL_SYN_2026_0001
**来源**　接警转写与准入结果

| 项目 | 接报记录 |
|---|---|
| 行政区 | 东城区 |
| 警情类型 | 疑似火情（初判） |
| 报告模板 | T001 |
| 详细地址 | 来电人称「明湖市东城区梧桐路88号青松小区3栋4楼楼道一直在冒浓烟」 |
| 被困人数 | 2 人（待核） |
| 受伤人数 | 未取得明确人数 |
| 出动力量 | 接警员称「已调派东城特勤消防救援站2车12人前往处置」 |

## 重点待核
- 核实被困人数的未决信息。
- 核实人员在场情况的未决信息。
- 核实到场情况的未决信息。
- 核实现场人员伤亡情况（通话未提及，严禁默认无伤亡）。
```

Downstream Command Q&A immediately fuses upstream verbatim quotes, formal field updates, and unretracted group-chat messages (excluding withdrawn messages):

```text
Q: 这起警情现在被困人数核实了吗？报警人原话怎么说的？
   [route=yaml_scenario scenario=incident-command-inquiry tables=1 charts=0 upstream_bridge=True group_msgs=3]
A: 【上游报警人原话】「现在14点05分，明湖市东城区梧桐路88号青松小区3栋4楼楼道一直在冒浓烟，赶紧来吧！」 / 「刚才看错了，是5楼，不是4楼。」 / 「好像有2个人被困在楼道里，听不太清楚。」。
【上游重点待核】核实被困人数的未决信息。 核实人员在场情况的未决信息。 核实到场情况的未决信息。
【现场正式反馈（2026-12-20 14:15:00）】核实被困人数：待核实（未确认具体数字），已疏散 14 人。
【群消息最新动态（已过滤撤回消息）】陈锐(内攻搜救班长)上传媒体《5楼电缆井热成像测温.jpg》；陈锐(内攻搜救班长)：最新进展：502室找到2名被浓烟阻隔的老人，意识清醒无外伤，正佩戴逃生面罩沿防烟楼梯护送下楼！
```

---

## Why This Project Exists / 为什么做这个项目？

Most open-source emergency/911 AI prototypes stop at *"Whisper transcript → single LLM prompt → summary page"*. In real firefighting dispatch and incident command, free-form LLM summarization is unsafe:

- Inferring `"0 trapped"` when the caller never mentioned trapped persons can cost lives.
- Confusing `"smoke observed"` with `"confirmed active fire"` distorts dispatch force sizing.
- Letting a ReAct agent freely hand-write complex multi-table SQL causes hallucinated joins, slow latency, and schema drift.

**Fire Dispatch Agent** unifies two battle-tested engineering patterns into a single, dependency-light, **zero-Dify pure-Python** architecture:

1. **Upstream — Deterministic Evidence-Grounded Intake & Reporting（上游：高严谨接警准入与初报引擎）**
   - **Character-level citation verification**: Every extracted fact must pass `0 <= start < end <= len(text)` and exact slice equality `turn.text[start:end] == quote` with matching speaker role.
   - **7-operation topological admission engine**: Executes `ADD`, `CORRECT`, `CONFIRM`, `RETRACT`, `UPDATE_EVENT_STATE`, `LINK_CONFLICT`, and `NO_OP` in DAG order with cycle detection.
   - **Append-only SQLite event sourcing**: Enforced by SQLite `BEFORE UPDATE`/`BEFORE DELETE` triggers, recording incremental admission event deltas and projecting a 3-column reportable view (`current` / `unresolved` / `disputed`).
   - **23 emergency domain slots with anti-hallucination red lines**: Explicit polarity preservation, `null != 0` casualty guards, numeric (Arabic + Chinese) & district-in-address cross-checks, and structured `T001` / `T005` report rendering with *Items Requiring Verification (重点待核)*.

2. **Downstream — Multi-Source Command Q&A ReAct Agent（中下游：指挥研判与多源取数智能体）**
   - **3-tier deterministic routing**: High-priority YAML scenario scoring (`strong` / `normal` / `exclude` / `minScore`) → character bigram canonical-question matching (`>= 0.45`) → local hybrid knowledge base fallback.
   - **On-demand `SKILL.md` section slicing**: Dynamically injects only the relevant operational playbook sections instead of bloating the context window.
   - **`sqlId` parameterized template catalog + AST SQL guard**: Executes curated query templates by `sqlId` with safe `?` parameter binding and validates every dynamic SQL query via `sqlglot` AST parsing + read-only SQLite URI (`mode=ro`) to enforce strict single-statement read-only queries.
   - **Multi-source fusion & streaming visualization**: Fuses upstream verified intake state, structured incident/resource SQL tables, live unretracted command group-chat context, and structured `bar`/`line`/`pie` chart payloads over SSE.

3. **Zero-Dify & Out-of-the-Box Sandbox（彻底去 Dify 化，开箱即跑）**
   - Works with **any OpenAI-compatible API** **and** ships with a deterministic **Offline Replay Mode** + synthetic SQLite sandbox—no Docker, Dify, MySQL, MongoDB, or private intranet required.

---

## Architecture / 系统架构

```mermaid
flowchart LR
    subgraph UP["Upstream: Call Intake & Verification"]
        A["Call Audio / Transcript<br/>(Optional ASR + Diarization)"] --> B["Speaker Role Adjudicator<br/>(Strict Same-Cluster Guard)"]
        B --> C["Local Hybrid RAG<br/>(SCENE / ALIAS / WRITING / CASE)"]
        C --> D["Open Proposal Extractor<br/>& Compiler"]
        D --> E["Deterministic Admission Engine<br/>(Char-Slice Check + 7-Op DAG)"]
        E --> F[("storage/ Unified SQLite Hub<br/>(Event Ledger + Views + Reports<br/>+ Synthetic Sandbox + Group Chat)")]
        F --> G["Verified Report Renderer<br/>(T001 / T005 + Pending Checks)"]
        G --> F
    end

    subgraph DOWN["Downstream: Command Q&A ReAct Agent"]
        Q["Commander Query<br/>(+ optional incident_id)"] --> R["3-Tier Deterministic Router<br/>(YAML -> Bigram -> Hybrid KB)"]
        R --> S["Section-Sliced SKILL Loader<br/>& sqlId Template Catalog"]
        S --> T["ReAct Agent + Session-Tree Compactor"]
        T --> U["Upstream Fact/Evidence Tool<br/>+ AST-Guarded SQL + Group Chat"]
        F <--> U
        U --> V["Streaming SSE Response<br/>(Thinking + Tables + Charts)"]
    end
```

### HTTP & SSE API Endpoints (`fda serve`)

| Method & Path | Description |
|---|---|
| `GET /health` | Health status, active mode (`offline` / `live`), model, capabilities, and `web_ui_built` |
| `GET /api/fixtures` | List synthetic 119 call fixtures (`GET /api/fixtures/{name}` returns full `task_input`) |
| `POST /api/intake` | Run full upstream intake (`task_input` → role guard → RAG → admission → `T001`/`T005` report + 3-col `view`) |
| `GET /api/incidents` | List sandbox & upstream incidents with multi-source summary counts |
| `GET /api/incidents/{incident_id}` | Combined dossier: upstream 3-col view + initial report + sandbox incident + units + field updates + group chat |
| `GET /media/{media_id}` | Offline-safe synthetic SVG preview card for sandbox group-chat media attachments |
| `POST /api/chat/stream` | Async SSE stream emitting `thinking`, `progress`, token-level `answer` deltas, `complete` (with `trace_id`, `result_sets`, `charts`, `group_messages`, `upstream_context`), and `error` |
| `POST /api/chat` | Synchronous JSON command Q&A endpoint (returns `trace_id`) |
| `GET /api/conversations` | List persisted command conversations (filterable by `user_id`) |
| `GET /api/conversations/{id}/messages` | Retrieve active-branch message history (supports optional `?leaf_id=`) including structured tables and charts |
| `GET /api/conversations/{id}/tree` | Inspect full append-only session tree (roots, leaves, compaction nodes & projected LLM context) |
| `POST /api/conversations/{id}/compact` | Manually compact conversation branch into a cumulative summary checkpoint (`first_kept_entry_id`) |
| `POST /api/conversations/{id}/branch` | Switch `active_leaf_id` to rewind or fork conversation branches without losing raw history |
| `DELETE /api/conversations/{id}` | Delete a conversation, its session tree, and its messages (compat: `POST /api/conversations/delete`) |
| `GET /api/traces` | List recent in-memory execution traces (filterable by `incident_id` and `limit`) |
| `GET /api/traces/{trace_id}` | Inspect the full nested parent-child span tree and token/latency summary for a trace |

For detailed module boundaries, engineering specifications, and progress tracking, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/roadmap.md](docs/roadmap.md).

---

## Project Layout / 目录结构

```text
fire-dispatch-agent/
├── AGENTS.md                # Repository rules, privacy red lines & session progress protocol
├── CLAUDE.md                # Pointer to AGENTS.md for Claude-compatible tooling
├── configs/                 # 23-slot field definitions, routing scenario YAMLs, SKILL playbooks
├── data/
│   ├── fixtures/            # Synthetic call transcripts & offline replay fixtures
│   ├── knowledge/           # Sanitized local RAG corpus (SOPs, aliases, report rules, cases)
│   └── sandbox/             # Synthetic SQLite seed scripts for command Q&A demo
├── docs/
│   ├── ARCHITECTURE.md      # Unified 4-layer / 9-module architecture & guardrails
│   └── roadmap.md           # Phased implementation checklist & live progress tracker
├── schemas/
│   └── A_v2/                # Entry contract JSON Schema (`bundle.schema.json`) for `task_input` validation
├── src/fire_dispatch_agent/
│   ├── config.py            # Typed .env settings (offline / live, retries, caching & tracing)
│   ├── json_utils.py        # Canonical JSON, strict parser & Draft 2020-12 StrictValidator
│   ├── llm/                 # OpenAI gateway (pooling, retries, JSON fallback, SSE stream), ledger & mock
│   ├── knowledge/           # Pure-Python dual BM25+vector retriever, disk embedding cache & chunking
│   ├── observability/       # Cross-cutting contextvars span tracer, JSONL export/hydration & optional OTel bridge
│   ├── storage/             # Unified SQLite hub keyed by incident_id (ledger + sandbox + group chat + session tree)
│   ├── intake/              # Audio prep/ASR alignment, speaker-role adjudicator, proposal compiler & pipeline
│   ├── admission/           # A_v2 contract gate, char-slice verifier, 23-slot red lines, 7-op DAG engine
│   ├── reporting/           # Numeric/district verifier & T001/T005 Markdown report renderer
│   ├── command/             # 3-tier router, SKILL slicer, sqlId catalog, AST SQL guard, ReAct agent & compactor
│   ├── api/                 # FastAPI + async SSE streaming, session-tree & trace inspection server
│   └── cli.py               # Unified CLI (`fda seed`, `fda replay`, `fda intake`, `fda chat`, `fda serve`)
└── tests/                   # 151 offline invariant, API/SSE, compaction, tracer, CLI, router, SQL-safety & benchmark tests
```

---

## Roadmap / 开发路线

Detailed checklist and current status live in [docs/roadmap.md](docs/roadmap.md).

- [x] **Phase 0**: Repository scaffold, security `.gitignore`, unified 4-layer architecture & governance docs
- [x] **Phase 1 — Core Contracts, Shared Event Ledger & Admission Engine**: `config.py`, `A_v2` JSON Schemas, 23-slot anti-hallucination rules, `storage/` append-only ledger, character-level citation verifier, and 7-op topological admission engine
- [x] **Phase 2 — Zero-Dify Upstream Intake & Verified Initial Reporting**: OpenAI-compatible LLM gateway + offline replay mock, local hybrid retriever, speaker-role adjudicator, proposal compiler, and `T001`/`T005` report renderer
- [x] **Phase 3 — Command Q&A ReAct Agent, Synthetic Sandbox & Upstream Fusion**: Synthetic firefighting SQLite + group-chat sandbox, 3-tier deterministic router, section-sliced `SKILL.md` loader, `sqlId` template catalog, `sqlglot` AST read-only SQL guard, upstream evidence/report tool, and chart emitter
- [x] **Phase 4 — Unified CLI, FastAPI SSE Server & Regression Benchmark**: End-to-end `fda` CLI, streaming `/api/chat/stream` & `/api/intake` endpoints, and automated offline regression suite

---

## License

This project is licensed under the [MIT License](LICENSE).
