# Project Roadmap & Progress Tracker

> **How this file is maintained**: Every development session reads **Current Status** first, executes one scoped task with tests, then checks off completed items and updates **Current Status** in the same commit/PR.

---

## Current Status

| Field | Value |
|---|---|
| **Active Phase** | Completed v0.2 Streamlined Live-First Architecture (Full-Repo Consolidation & Live E2E Verified) |
| **Completed Phases** | Phase 0, Phase 1, Phase 2, Phase 3, Phase 4, v0.2 Consolidation |
| **Next Recommended Task** | Future Backlog — Optional speaker diarization plugin (`sherpa-onnx`) or map/GIS layer on the React Command Console |
| **Last Updated** | 2026-12-28 |

---

## Completed Milestones (Phases 0–4)
- [x] **Phase 0**: Pure-Python `src/` scaffold, `pyproject.toml`, `.gitignore`, `.env.example`, governance docs ([ARCHITECTURE.md](ARCHITECTURE.md), [AGENTS.md](../AGENTS.md))
- [x] **Phase 1**: Typed `config.py`, A_v2 `task_input` entry contract gate, 23-slot domain red-line validator, append-only SQLite ledger (`admission_events` triggers), 7-op topological DAG engine & 3-column reportable view projector
- [x] **Phase 2**: Provider-agnostic `openai` SDK OpenAI-compatible LLM gateway, dual-path BM25+vector hybrid retriever, strict same-cluster speaker-role adjudicator, single-pass `extract_rows.1` proposal compiler, multi-segment prefix guard, and verified `T001`/`T005` report renderer
- [x] **Phase 3**: Synthetic firefighting sandbox (`incidents`, `dispatched_units`, `field_updates`, `fire_stations`, `hydrants`, `key_units`, `fire_stats`, `group_messages`), 3-tier deterministic router, `SKILL.md` section slicer, `sqlId` parameterized template catalog, `sqlglot` AST read-only SQL guard + table allowlist, multi-source timeline fusion, chart emitter, and Pi-inspired append-only session-tree compactor
- [x] **Phase 4**: Unified `fda` CLI (`seed`, `replay`, `intake`, `chat`, `serve`), FastAPI + SSE server, cross-cutting `contextvars` span tracer (`/api/traces`), and React 19 + TypeScript + Vite + ECharts Web UI (`web/`)

## v0.2 Full-Repo Consolidation & Live-First Simplification
- [x] Removed parallel fake-offline runtime (`llm/replay.py`, `_run_offline_react`, `FDA_MODE=offline` branches, `build_deterministic_compaction_summary`) in favor of a single clean live-first OpenAI-compatible runtime
- [x] Eliminated sync/async mirror duplication across `llm/gateway.py`, `command/agent.py`, `command/memory.py`, `observability/tracer.py`, and `api/app.py` (FastAPI SSE streams sync generators cleanly via Starlette threadpool)
- [x] Removed dead/redundant layers (`llm/ledger.py`, `OpenTelemetryBridge`, `admission/evidence.py`, internal code-to-code re-validation, unused helper methods) while preserving all 4 external/LLM boundary guardrails (SQL AST guard, 23-slot & numeral/district verification, path-traversal checks, SQLite append-only triggers)
- [x] Replaced hand-rolled `httpx` retry/SSE/connection-pool boilerplate in `llm/gateway.py` with the official `openai` Python SDK (`base_url` configurable for any OpenAI-compatible provider)
- [x] Replaced bloated offline-mock test suite with lean deterministic core invariant unit tests + real live-API end-to-end verification (`tests/test_live_e2e.py`)

## Future Backlog
- Optional local speaker diarization runtime plugin (e.g. `sherpa-onnx`) feeding `align_speaker_id` / `transcribe_audio_to_task_input`
- Optional GIS / map visualization layer in the React Command Console (`web/`)
