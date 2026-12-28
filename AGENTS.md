# AGENTS.md — Repository Rules & Collaboration Protocol

This repository (**Fire Dispatch Agent**) is an open-source, pure-Python end-to-end firefighting dispatch & command AI agent. Every AI agent and contributor working in this repository **must** follow the rules below.

---

## 1. Authoritative Documents (Read First)

Before planning or editing code in any session, read:
1. [`docs/roadmap.md`](docs/roadmap.md) — Current phase, completed checkboxes, and next recommended task.
2. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 4-layer architecture, `incident_id` bridge, data contracts, and boundary guardrails.

---

## 2. Session Workflow & Progress Tracking Protocol

1. **Scope one task at a time**: Pick the active/requested task from `docs/roadmap.md` instead of silently implementing future phases.
2. **Verify before finishing**: Run `ruff check src tests`, deterministic core `pytest`, and (when `.env` has a live LLM key) live E2E verification after edits. Do not claim a task is complete with failing or unrun tests.
3. **Always update `docs/roadmap.md`**: Whenever a roadmap item is completed and verified, check off its box (`- [x]`), update the **Current Status** table, and include that update in the same commit/PR.
4. **Keep `docs/ARCHITECTURE.md` truthful**: If a design change alters module boundaries, schemas, or contracts, update `docs/ARCHITECTURE.md` in the same change.

---

## 3. Non-Negotiable Security, Privacy & Open-Source Red Lines

- **Zero real incident data**: Never commit or copy real 119/911 audio, real transcripts, real incident IDs, real addresses/phone numbers, real fire station records, or intranet database dumps. All fixtures, seeds, and knowledge docs must be 100% synthetic or public-standard abstractions.
- **Zero hardcoded secrets or intranet endpoints**: Never commit API keys, passwords, local key files, `.env`, or private IP addresses. All runtime credentials enter strictly through environment variables documented in `.env.example`.
- **Zero platform lock-in**: Do not reintroduce hard dependencies on external workflow platforms, Docker, intranet database/object-storage services, or vendor-locked cloud SDKs.
- **No large binary artifacts**: Do not commit `.onnx` models, `.wav`/audio blobs, or generated SQLite databases under `runs/`.

---

## 4. Core Engineering Invariants (Validate Once at External/LLM Boundaries)

### Single-Boundary Validation & Test Strategy
- **Trust internal code-to-code calls**: Validate external user input (`task_input`, HTTP paths/IDs) once at entry, and validate LLM outputs once at output boundaries (schema, speaker-role clusters, 23-slot anti-hallucination rules, report numerals/district, read-only SQL AST). Do not duplicate redundant re-validation between internal Python stages.
- **Two-tier test suite**: Keep fast, lean deterministic unit tests for non-LLM invariants (SQL AST guard, 23-slot red lines, 7-op DAG, 3-tier router, SQLite append-only triggers, session tree), and verify full end-to-end flows against a real OpenAI-compatible live LLM API (`tests/test_live_e2e.py`).

### Upstream Intake, Admission & Reporting
- **23-slot anti-hallucination rules**: Never coerce `null` to `0` for casualties/trapped counts, never infer confirmed fire solely from smoke, never double-negate polarity, never mix civilian and firefighter counts, and never treat an instruction as a completed action.
- **Append-only event sourcing**: Never `UPDATE` or `DELETE` historical rows in `admission_events` (enforced by SQLite `BEFORE UPDATE`/`BEFORE DELETE` triggers).
- **Report verification**: Preserve Arabic + Chinese numeral verification and district-in-address containment checks on LLM output.

### Downstream Command Q&A & SQL Safety
- **Deterministic routing first**: Preserve YAML scenario scoring → character bigram matching → local hybrid KB fallback.
- **Template-first SQL (`sqlId`)**: Prefer parameterized `sqlId` templates over free-hand LLM SQL.
- **AST-enforced read-only SQL**: Every dynamic SQL query must be parsed with `sqlglot` and verified to be a single read-only `SELECT` / `WITH ... SELECT` statement against allowed domain tables before touching SQLite (`mode=ro`).
- **Shared `incident_id` continuity**: Downstream tools for an active `incident_id` must read upstream verified facts, verbatim quotes, *Pending Verification* items, and initial reports from `storage/`.

---

## 5. Code & Git Conventions

- **Python**: `>=3.11`, `src/` package layout (`src/fire_dispatch_agent/`), full type annotations on public functions and models.
- **Formatting & Linting**: Follow `pyproject.toml` (`ruff`, `line-length = 100`, rules `E, F, I, UP, B`).
- **Commits**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
- **Testing**: Keep deterministic unit tests focused under `tests/` and real-API end-to-end checks in `tests/test_live_e2e.py`.
