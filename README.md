# 🔥 Fire Dispatch Agent

**End-to-end firefighting dispatch & command AI agent: evidence-grounded voice intake, event-sourced admission, anti-hallucination initial reporting, and multi-source Text-to-SQL command Q&A.**

**端到端消防接处警与指挥大模型智能体**：覆盖从 **119/911 报警接入 → 证据溯源与事件溯源准入 → 防幻觉《警情初报》生成 → 实时指挥多源取数与研判问答** 的完整闭环。

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Architecture: Pure Python](https://img.shields.io/badge/stack-Pure%20Python%20%7C%20Zero%20Dify-orange.svg)](#architecture--系统架构)

---

## Quickstart / 快速上手

Works with **any OpenAI-compatible Chat Completions API** (OpenAI, GLM/Zhipu, DeepSeek, DashScope/Qwen, vLLM, Ollama) and ships with a synthetic SQLite sandbox (fictional city **"明湖市"**) — no Docker, Dify, MySQL, or MongoDB required.

```bash
# 1. Install editable package with FastAPI + dev extras (Python >= 3.11)
pip install -e ".[api,dev]"

# 2. Configure your OpenAI-compatible LLM endpoint in .env
cp .env.example .env
# Edit .env:
#   FDA_LLM_BASE_URL=https://api.openai.com/v1
#   FDA_LLM_API_KEY=your-key-here
#   FDA_LLM_MODEL=gpt-4o-mini

# 3. Run the full end-to-end live demo (seeds sandbox -> intake -> T001 report -> coupled Q&A)
fda replay

# 4. Process a single call transcript JSON (T001 residential or T005 waterlogging)
fda intake data/fixtures/call_fire_residential.json
fda intake data/fixtures/call_social_waterlogging.json

# 5. Ask the downstream Command Q&A agent (one-shot or interactive REPL)
fda chat "这起警情现在被困人数核实了吗？报警人原话怎么说的？" --incident-id INC_SYN_2026_0001
fda chat "近三年明湖市火灾警情总体趋势如何？" --json
fda chat --incident-id INC_SYN_2026_0001

# 6. Start the unified FastAPI + SSE server (automatically serves web/dist if built)
fda serve --host 127.0.0.1 --port 8000

# 6b. (Optional) Build the React + TypeScript Web UI (Node >= 20)
cd web && npm install && npm run build

# 7. Run deterministic core unit tests, live E2E tests & linter
pytest -v
ruff check src tests
```

---

## Architecture / 系统架构

```mermaid
flowchart LR
    subgraph UP["Upstream: Call Intake & Verification"]
        A["Call Audio / Transcript<br/>(task_input.json / optional ASR)"] --> B["Speaker Role Adjudicator<br/>(Strict Same-Cluster Guard)"]
        B --> C["Local Hybrid RAG<br/>(BM25 + Optional Vector)"]
        C --> D["Open Proposal Extractor<br/>& Single-Pass Compiler"]
        D --> E["7-Op Topological DAG Engine<br/>(23-Slot Anti-Hallucination)"]
        E --> F[("storage/ Unified SQLite Hub<br/>(Event Ledger + Views + Reports<br/>+ Synthetic Sandbox + Group Chat)")]
        F --> G["Verified Report Renderer<br/>(T001 / T005 + Pending Checks)"]
        G --> F
    end

    subgraph DOWN["Downstream: Command Q&A ReAct Agent"]
        Q["Commander Query<br/>(+ optional incident_id)"] --> R["3-Tier Deterministic Router<br/>(YAML -> Bigram -> Hybrid KB)"]
        R --> S["Section-Sliced SKILL Loader<br/>& sqlId Template Catalog"]
        S --> T["ReAct Agent + Session-Tree Compactor"]
        T --> U["Upstream Context + Multi-Source Timeline<br/>+ AST-Guarded SQL + Group Chat + Charts"]
        F <--> U
        U --> V["Streaming SSE Response<br/>(Thinking + Tables + Charts)"]
    end
```

### Core Engineering Invariants (Single-Boundary Guardrails)

- **Upstream Anti-Hallucination**: Same-cluster speaker-role guard, 23-slot domain red lines (`null != 0`, smoke ≠ confirmed fire, no double negation, civilian/team casualty separation), 7-operation topological DAG (`ADD`, `CORRECT`, `CONFIRM`, `RETRACT`, `UPDATE_EVENT_STATE`, `LINK_CONFLICT`, `NO_OP`), append-only SQLite event triggers, and Arabic+Chinese numeral & district-in-address report verification.
- **Downstream Controlled Text-to-SQL & Multi-Source Fusion**: 3-tier deterministic router (YAML → bigram `>= 0.45` → hybrid KB), on-demand `SKILL.md` section slicing, parameterized `sqlId` templates, `sqlglot` AST single-statement read-only SQL + domain table allowlist + `mode=ro` SQLite, unified multi-source timeline (`caller_unverified` / `group_live` / `field_confirmed`), structured charts (`bar`/`line`/`pie`), and append-only session-tree compaction/branching.

### HTTP & SSE API Endpoints (`fda serve`)

| Method & Path | Description |
|---|---|
| `GET /health` | Health status, model, capabilities, and `web_ui_built` |
| `GET /api/fixtures` | List synthetic 119 call fixtures (`GET /api/fixtures/{name}` returns full `task_input`) |
| `POST /api/intake` | Run full upstream intake (`task_input` → role guard → RAG → admission → `T001`/`T005` report + 3-col `view`) |
| `GET /api/incidents` | List sandbox & upstream incidents with multi-source summary counts |
| `GET /api/incidents/{incident_id}` | Combined dossier: upstream view + initial report + sandbox incident + units + field updates + group chat + timeline |
| `GET /media/{media_id}` | Synthetic SVG preview card for sandbox group-chat media attachments |
| `POST /api/chat/stream` | SSE stream emitting `thinking`, `progress`, token-level `answer` deltas, `complete`, and `error` |
| `POST /api/chat` | Synchronous JSON command Q&A endpoint |
| `GET /api/conversations` | List persisted command conversations |
| `GET /api/conversations/{id}/messages` | Active-branch (or `?leaf_id=`) message history with tables & charts |
| `GET /api/conversations/{id}/tree` | Full append-only session tree (roots, leaves, compactions & projected context) |
| `POST /api/conversations/{id}/compact` | Manually compact conversation branch into a cumulative summary node |
| `POST /api/conversations/{id}/branch` | Switch `active_leaf_id` to rewind or fork conversation branches |
| `DELETE /api/conversations/{id}` | Delete a conversation and its session tree |
| `GET /api/traces` | List recent execution traces (`GET /api/traces/{trace_id}` returns full nested span tree) |

For detailed module boundaries and roadmap history, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/roadmap.md](docs/roadmap.md).

---

## License

This project is licensed under the [MIT License](LICENSE).
