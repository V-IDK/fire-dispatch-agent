# 🔥 Fire Dispatch Agent

**End-to-end firefighting dispatch & command AI agent: evidence-grounded voice intake, event-sourced admission, anti-hallucination initial reporting, and multi-source Text-to-SQL command Q&A.**

**端到端消防接处警与指挥大模型智能体**：覆盖从 **119/911 报警接入 → 字符级证据溯源与事件溯源准入 → 防幻觉《警情初报》生成 → 实时指挥多源取数与研判问答** 的完整闭环。

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Architecture: Pure Python](https://img.shields.io/badge/stack-Pure%20Python%20%7C%20Zero%20Dify-orange.svg)](#architecture)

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
   - **Append-only SQLite event sourcing**: Replays the full event log after every commit to verify state integrity and projects a 3-column reportable view (`current` / `unresolved` / `disputed`).
   - **23 emergency domain slots with anti-hallucination red lines**: Explicit polarity preservation, `null != 0` casualty guards, numeric & district cross-checks, and structured `T001` / `T005` report rendering with *Items Requiring Verification (重点待核)*.

2. **Downstream — Multi-Source Command Q&A ReAct Agent（中下游：指挥研判与多源取数智能体）**
   - **3-tier deterministic routing**: High-priority YAML scenario scoring (`strong` / `normal` / `exclude`) → character bigram canonical-question matching → local hybrid knowledge base fallback.
   - **On-demand `SKILL.md` section slicing**: Dynamically injects only the relevant operational playbook sections instead of bloating the context window.
   - **`sqlId` parameterized template catalog + AST SQL guard**: Executes curated query templates by `sqlId` (preventing SQL hallucination and cutting latency) and validates dynamic SQL via `sqlglot` AST parsing to enforce strict read-only single-statement queries.
   - **Multi-source fusion & streaming visualization**: Fuses structured incident tables, surrounding resource radius queries, live command group-chat context, and structured chart payloads over SSE.

3. **Zero-Dify & Out-of-the-Box Sandbox（彻底去 Dify 化，开箱即跑）**
   - Works with **any OpenAI-compatible API** (OpenAI, DashScope/Qwen, DeepSeek, GLM, vLLM, Ollama) **and** ships with a deterministic **Offline Replay Mode** + synthetic SQLite sandbox—no Docker, Dify, or private intranet required.

---

## Architecture / 系统架构

```mermaid
flowchart LR
    subgraph UP["Upstream: Call Intake & Verification"]
        A["Call Audio / Transcript<br/>(Optional ASR + Diarization)"] --> B["Speaker Role Adjudicator<br/>(Strict Same-Cluster Guard)"]
        B --> C["Local Hybrid RAG<br/>(SCENE / ALIAS / WRITING / CASE)"]
        C --> D["Open Proposal Extractor<br/>& Compiler"]
        D --> E["Deterministic Admission Engine<br/>(Char-Slice Check + 7-Op DAG)"]
        E --> F[("SQLite Event-Sourced<br/>Incident Ledger")]
        F --> G["Verified Report Renderer<br/>(T001 / T005 + Pending Checks)"]
    end

    subgraph DOWN["Downstream: Command Q&A ReAct Agent"]
        Q["Commander Query<br/>(Text / Voice)"] --> R["3-Tier Deterministic Router<br/>(YAML -> Bigram -> Hybrid KB)"]
        R --> S["Section-Sliced SKILL Loader<br/>& sqlId Template Catalog"]
        S --> T["ReAct Agent + Message-Trim Hook"]
        T --> U["AST-Guarded Read-Only SQL<br/>+ Group Chat Fusion"]
        F --> U
        SB[("Synthetic Multi-Source<br/>Command Sandbox DB")] --> U
        U --> V["Streaming SSE Response<br/>(Thinking + Tables + Charts)"]
    end
```

For detailed module boundaries and design decisions, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Project Layout / 目录结构

```text
fire-dispatch-agent/
├── configs/                 # 23-slot field definitions, routing scenario YAMLs, SKILL playbooks
├── data/
│   ├── fixtures/            # Synthetic call transcripts & offline replay fixtures
│   ├── knowledge/           # Sanitized local RAG corpus (SOPs, aliases, report rules, cases)
│   └── sandbox/             # Synthetic SQLite seed scripts for command Q&A demo
├── docs/
│   └── ARCHITECTURE.md      # Unified architecture & engineering specifications
├── schemas/
│   └── A_v2/                # Strict JSON Schema contracts for intake, admission & reporting
├── src/fire_dispatch_agent/
│   ├── llm/                 # OpenAI-compatible gateway, structured output, call ledger, offline mock
│   ├── knowledge/           # Pure-Python local hybrid retriever (BM25 + optional embeddings)
│   ├── intake/              # Audio prep, optional ASR/diarization, speaker-role & proposal compiler
│   ├── admission/           # Character-level evidence verifier, 7-op DAG engine, SQLite event store
│   ├── reporting/           # Numeric/district verifier & T001/T005 Markdown report renderer
│   ├── command/             # 3-tier router, SKILL slicer, sqlId catalog, AST SQL guard, ReAct agent
│   ├── api/                 # FastAPI + SSE streaming server
│   └── cli.py               # Unified CLI (`fda intake`, `fda chat`, `fda serve`, `fda replay`)
└── tests/                   # Offline invariant, replay, router & SQL-safety test suite
```

---

## Roadmap / 开发路线

- [x] **Phase 0**: Repository scaffold, security `.gitignore`, unified architecture design
- [ ] **Phase 1 — Core Contracts & Admission Engine**: Port & clean `A_v2` JSON Schemas, 23-slot anti-hallucination rules, character-level citation verifier, 7-op topological admission engine, and SQLite event-sourced ledger with offline tests
- [ ] **Phase 2 — Zero-Dify Intake & Report Pipeline**: Unified OpenAI-compatible LLM gateway + offline replay mock, local hybrid retriever, speaker-role adjudicator, proposal compiler, and `T001`/`T005` report renderer
- [ ] **Phase 3 — Command Q&A ReAct Agent & Synthetic Sandbox**: Synthetic firefighting SQLite + group-chat sandbox, 3-tier deterministic router, section-sliced `SKILL.md` loader, `sqlId` template catalog, `sqlglot` AST read-only SQL guard, and chart emitter
- [ ] **Phase 4 — Unified CLI, FastAPI SSE Server & Evaluation Suite**: End-to-end `fda` CLI, streaming `/api/chat/stream` & `/api/intake` endpoints, and automated regression benchmark

---

## License

This project is licensed under the [MIT License](LICENSE).
