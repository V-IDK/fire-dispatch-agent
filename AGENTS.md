# AGENTS.md — Repository Rules & Collaboration Protocol

This repository (**Fire Dispatch Agent**) is an open-source, pure-Python end-to-end firefighting dispatch & command AI agent. Every AI agent and contributor working in this repository **must** follow the rules below.

---

## 1. Authoritative Documents (Read First)

Before planning or editing code in any session, read:
1. [`docs/roadmap.md`](docs/roadmap.md) — Current phase, completed checkboxes, and next recommended task.
2. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — 4-layer / 9-module architecture, `incident_id` bridge, data contracts, and guardrails.

---

## 2. Session Workflow & Progress Tracking Protocol

1. **Scope one task at a time**: Pick the active/requested task from `docs/roadmap.md` instead of silently implementing future phases.
2. **Verify before finishing**: Run `pytest` (and `ruff check .` if installed) after edits. Do not claim a task is complete with failing or unrun tests.
3. **Always update `docs/roadmap.md`**: Whenever a roadmap item is completed and verified, check off its box (`- [x]`), update the **Current Status** table (`Active Phase`, `Next Recommended Task`, `Last Updated`), and include that update in the same commit/PR.
4. **Keep `docs/ARCHITECTURE.md` truthful**: If a design change alters module boundaries, schemas, or contracts, update `docs/ARCHITECTURE.md` in the same change.

---

## 3. Non-Negotiable Security, Privacy & Open-Source Red Lines

- **Zero real incident data**: Never commit or copy real 119/911 audio, real transcripts, real incident IDs, real addresses/phone numbers, real fire station records, or intranet database dumps. All fixtures, seeds, and knowledge docs must be 100% synthetic or public-standard abstractions.
- **Zero hardcoded secrets or intranet endpoints**: Never commit API keys, passwords, local key files, `.env`, or private IP addresses. All runtime credentials enter strictly through environment variables documented in `.env.example`.
- **Zero platform lock-in**: Do not reintroduce hard dependencies on external workflow platforms, Docker, intranet database/object-storage services, or vendor-locked cloud SDKs.
- **No large binary artifacts**: Do not commit `.onnx` models, `.wav`/audio blobs, or generated SQLite databases under `runs/`.

---

## 4. Core Engineering Invariants (Do Not Weaken)

### Offline-First Testability
- Every test in `tests/` must pass under `FDA_MODE=offline` with **zero** network access and **zero** real LLM API keys.
- Any new LLM-powered stage must support deterministic offline replay via `llm/`.

### Upstream Intake, Admission & Reporting
- **Character-level citation verification**: Every evidence item must pass `0 <= start < end <= len(text)`, `turn.text[start:end] == quote`, and `source_kind == turn.role`.
- **23-slot anti-hallucination rules**: Never coerce `null` to `0` for casualties/trapped counts, never infer confirmed fire solely from smoke, never double-negate polarity, never mix civilian and firefighter counts, and never treat an instruction as a completed action.
- **Append-only event sourcing**: Never `UPDATE` or `DELETE` historical rows in `admission_events` (enforced by SQLite `BEFORE UPDATE`/`BEFORE DELETE` triggers).
- **Report verification**: Preserve Arabic + Chinese numeral verification and district-in-address containment checks.

### Downstream Command Q&A & SQL Safety
- **Deterministic routing first**: Preserve YAML scenario scoring → character bigram matching → local hybrid KB fallback.
- **Template-first SQL (`sqlId`)**: Prefer parameterized `sqlId` templates over free-hand LLM SQL.
- **AST-enforced read-only SQL**: Every dynamic SQL query must be parsed with `sqlglot` and verified to be a single read-only `SELECT` / `WITH ... SELECT` statement before touching SQLite. Never rely on naive `startswith("select")` checks.
- **Shared `incident_id` continuity**: Downstream tools for an active `incident_id` must read upstream verified facts, verbatim quotes, *Pending Verification* items, and initial reports from `storage/`.

---

## 5. Code & Git Conventions

- **Python**: `>=3.11`, `src/` package layout (`src/fire_dispatch_agent/`), full type annotations on public functions and models.
- **Formatting & Linting**: Follow `pyproject.toml` (`ruff`, `line-length = 100`, rules `E, F, I, UP, B`).
- **Commits**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
- **Testing**: Mirror module structure under `tests/` (e.g., `tests/test_admission.py`, `tests/test_sql_guard.py`).
