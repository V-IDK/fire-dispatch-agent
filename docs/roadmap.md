# Project Roadmap & Progress Tracker

> **How this file is maintained**: Every development session reads **Current Status** first, executes one scoped task with tests, then checks off completed items and updates **Current Status** in the same commit/PR.

---

## Current Status

| Field | Value |
|---|---|
| **Active Phase** | Completed v0.1 Baseline + Post-v0.1 Hardening & Simplification (Phases 0–4 + Timeline/Compaction/Audit/Cleanup Verified) |
| **Completed Phases** | Phase 0, Phase 1, Phase 2, Phase 3, Phase 4 |
| **Next Recommended Task** | Future Backlog — Optional speaker diarization plugin (`sherpa-onnx`) or map/GIS layer on the React Command Console |
| **Last Updated** | 2026-12-27 |

---

## Phase 0 — Repository Scaffold & Governance Baseline
- [x] `P0.1` Initialize pure-Python `src/` layout, `pyproject.toml`, `.gitignore`, `.env.example`, `LICENSE`, and smoke test
- [x] `P0.2` Finalize unified 4-layer / 9-module architecture in [docs/ARCHITECTURE.md](ARCHITECTURE.md) (with `storage/` hub bridging upstream & downstream via `incident_id`)
- [x] `P0.3` Establish executable [docs/roadmap.md](roadmap.md) and root agent rules ([AGENTS.md](../AGENTS.md) / [CLAUDE.md](../CLAUDE.md))
- [x] `P0.4` Align [README.md](../README.md) and `storage/` package placeholder with finalized architecture
- [x] `P0.5` Commit finalized governance docs and push baseline to GitHub `main`

**Phase 0 Exit Criteria**: `pytest` passes smoke tests; `README.md`, `docs/ARCHITECTURE.md`, `docs/roadmap.md`, and `AGENTS.md` are fully consistent and pushed to `main`.

---

## Phase 1 — Core Contracts, Shared Event Ledger & Admission Engine
*Goal: Deliver the deterministic, zero-LLM heart of the upstream pipeline with airtight offline tests.*

- [x] `P1.1` Implement `config.py` (`FDA_MODE=offline|live`, typed paths & LLM settings) and add config unit tests
- [x] `P1.2` Port & sanitize `schemas/A_v2/` JSON Schema contracts and implement `admission/contracts.py` validator
- [x] `P1.3` Port & sanitize 23-slot domain definitions (`configs/field_definitions.csv`) and slot red-line validator (`null != 0`, polarity, civilian/team separation)
- [x] `P1.4` Implement `storage/` SQLite connection helper and append-only admission schema (`admission_events`, `admission_batches`, `incident_views`, `incident_reports`)
- [x] `P1.5` Implement `admission/evidence.py` (identity hash check + strict character-level slice verification `turn.text[start:end] == quote` & `source_kind == turn.role`)
- [x] `P1.6` Implement `admission/engine.py` (7-op topological DAG with cycle detection: `ADD`, `CORRECT`, `CONFIRM`, `RETRACT`, `UPDATE_EVENT_STATE`, `LINK_CONFLICT`, `NO_OP`)
- [x] `P1.7` Implement 3-column reportable view projector (`current` / `unresolved` / `disputed`) *(post-commit replay hash self-check later retired during post-v0.1 simplification; append-only SQLite triggers preserved)*
- [x] `P1.8` Add comprehensive offline unit tests covering valid admission, bad slices, cross-role citations, cyclic DAGs, replay integrity, and 23-slot red lines

**Phase 1 Exit Criteria**: `pytest` passes all Phase 1 tests completely offline with zero LLM calls; append-only replay integrity and citation invariants are verified.

---

## Phase 2 — Zero-Dify Upstream Intake & Verified Initial Reporting
*Goal: Complete the full upstream chain (`task_input` → role guard → local RAG → proposal → admission → `T001`/`T005` report) with zero Dify dependency.*

- [x] `P2.1` Implement `llm/` OpenAI-compatible HTTP client (`httpx`), structured JSON Schema output helper, call attempt ledger, and deterministic offline replay provider
- [x] `P2.2` Create sanitized local knowledge corpus (`data/knowledge/` covering `SCENE`, `ALIAS`, `WRITING`, `CASE`, `SOP`) and implement `knowledge/` pure-Python hybrid retriever (BM25/lexical + optional embeddings + `content_hash` `rule_id` dedup)
- [x] `P2.3` Implement `intake/speaker_roles.py` (strict same-cluster role adjudication, cross-cluster block, mixed-cluster downgrade to `unknown`, hash recomputation)
- [x] `P2.4` Implement `intake/proposal.py` & `intake/pipeline.py` (knowledge-augmented open proposal compilation, turn-evidence materialization, multi-segment append-only prefix check, and optional 16kHz WAV prep interface)
- [x] `P2.5` Implement `reporting/verifier.py` (Arabic + Chinese numeral regex cross-check, district-in-address containment check) and `reporting/renderer.py` (`T001` & `T005` Markdown + *Pending Verification* list, persisted to `storage/`)
- [x] `P2.6` Create synthetic 119 call fixtures (`data/fixtures/`) + offline replay scripts and add end-to-end upstream pipeline tests

**Phase 2 Exit Criteria**: A synthetic 119 call transcript runs end-to-end in `FDA_MODE=offline`, commits to `storage/`, and outputs a verified `T001`/`T005` report with exact citations and *Pending Verification* items.

---

## Phase 3 — Command Q&A ReAct Agent, Synthetic Sandbox & Upstream Fusion
*Goal: Deliver the downstream multi-source command Q&A agent seamlessly bridged to upstream incident state via `incident_id`.*

- [x] `P3.1` Extend `storage/` with deterministic synthetic firefighting sandbox schema & seed script (`incidents`, `dispatched_units`, `fire_stations`, `hydrants`, `key_units`, `fire_stats`, `group_messages`, `conversations`)
- [x] `P3.2` Create sanitized routing configs (`configs/scenarios/*.yaml`) and section-structured `configs/skills/command-guide/SKILL.md` (with `sqlId` tagged templates)
- [x] `P3.3` Implement `command/router.py` (3-tier deterministic router: YAML `strong`/`normal`/`exclude`/`minScore` → character bigram canonical matcher `>= 0.45` → local hybrid KB fallback)
- [x] `P3.4` Implement `command/skill_loader.py` (`## ` section slicing & caching) and `command/sql_catalog.py` (`sqlId` parameterized template lookup & safe parameter binding)
- [x] `P3.5` Implement `command/sql_guard.py` (`sqlglot` AST single-statement read-only validator + read-only SQLite URI execution + row-limit cap) with adversarial SQL-injection test suite
- [x] `P3.6` Implement `command/tools.py`:
  - Upstream incident read tools (3-column reportable view, verbatim transcript evidence, *Pending Verification* items, rendered initial report by `incident_id`)
  - `sqlId` / guarded SQL execution + automatic group-chat fusion
  - Structured chart emitter (bar / line / pie)
- [x] `P3.7` Implement `command/memory.py` (message sanitization/trimming; `MessageTrimHook` later retired in favor of `ContextCompactor`) and `command/agent.py` (ReAct loop with step limit & offline replay support)
- [x] `P3.8` Add end-to-end cross-pipeline integration test: upstream intake creates `incident_id` → downstream command Q&A queries both upstream verified facts/quotes and sandbox resources/group chat

**Phase 3 Exit Criteria**: `pytest` verifies 3-tier routing, `sqlglot` AST blocking all unsafe SQL, upstream-to-downstream `incident_id` fusion, group-chat auto-fusion, chart payloads, and message trimming in `offline` mode.

---

## Phase 4 — Unified CLI, FastAPI SSE Server & Regression Benchmark
*Goal: Provide polished user interfaces, streaming SSE responses, and reproducible quality gates.*

- [x] `P4.1` Wire unified `cli.py` commands (`fda seed`, `fda replay`, `fda intake`, `fda chat`, `fda serve`) with clean plain & JSON output
- [x] `P4.2` Implement `api/` FastAPI server (`/health`, `/api/intake`, `/api/incidents/{incident_id}`, `/api/chat`, `/api/chat/stream` SSE streaming thinking/text/tables/charts, `/api/conversations`)
- [x] `P4.3` Add API integration tests (including SSE event stream parsing), CLI tests, and an automated offline regression benchmark suite
- [x] `P4.4` Polish [README.md](../README.md) with Quickstart, architecture walkthrough, offline demo commands, and verified sample outputs

**Phase 4 Exit Criteria**: A fresh user can install the package, run `fda replay` and `fda serve` in `offline` mode without any API key, and pass the full `pytest` + `ruff` suite.

---

## Future Backlog & Post-v0.1 Enhancements
- [x] Cross-cutting span tracing (`observability/`) across intake, admission, RAG, LLM, and ReAct tool calls (with JSONL persistence/hydration, `/api/traces` inspection, and optional OpenTelemetry bridge)
- [x] Unified multi-source situation timeline (`caller_unverified` / `group_live` / `field_confirmed`) and non-destructive upstream-to-`incidents` projection
- [x] Pi-inspired append-only session tree compaction (`session_entries` + `active_leaf_id`), tool-output pruning, and branch-aware `/api/conversations/{id}/messages|tree|compact|branch` endpoints
- [x] Full-repo P0/P1/P2 audit hardening (`initial.*` → 23-slot red lines, located-only evidence filtering, SQL domain-table allowlist, `A_v2` intake contract gate, multi-segment `state_version` progression, dynamic SQL time windows, and live streaming tool-prelude isolation)
- [x] Full-repo simplification & legacy-layer retirement (scoped `A_v2` schema/contracts to `task_input` entry gate, removed internal code-to-code re-validation & post-commit replay self-check, retired legacy `chat_messages` table, `extraction_proposal.2` codec & `MessageTrimHook`, consolidated LLM/storage/command/API/CLI duplication)
- [x] Live-mode API compatibility & real-API E2E verification/hardening (non-strict `json_schema` system prompt hints, DeepSeek/thinking in-turn `reasoning_content` preservation, OpenAI reasoning `max_completion_tokens`/`temperature` auto-adaptation, cross-origin embedding key isolation, embedding dead-endpoint circuit breaker + fail-fast connect, HTTP 200 error & stream 4xx body handling, inline `<think>` parsing, parallel tool-call index guard, extraction integer-slot & causal-cue repair diagnostics, advisory `missing_*` producer issues, deduplicated multi-source situation prefetch preserving all verbatim quotes, resilient tool dispatch, `BEGIN IMMEDIATE` SQLite concurrency, and FastAPI 502/504 mapping)
- [x] React 19 + TypeScript + Vite Web UI (`web/`) served same-origin by FastAPI (`web/dist`), with 3-workspace layout (Command Console with POST-SSE streaming, ECharts, sortable CSV tables, Pi session-tree branching/compaction & multi-source Dossier; Intake Workbench with Unicode codepoint `[start:end]` transcript highlighting, 3-column admission view & `T001`/`T005` report; Trace Inspector waterfall) + FastAPI `/api/incidents`, `/api/fixtures`, `/media/{media_id}` & SPA static hosting
- Optional local speaker diarization runtime plugin (e.g. `sherpa-onnx`) feeding `align_speaker_id` / `transcribe_audio_to_task_input`
