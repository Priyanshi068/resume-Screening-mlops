# Harness Engineering Guide (`HARNESS.md`)

This repository follows **Harness Engineering** principles so that human developers and AI coding agents work against a single, verifiable, always-current source of truth.

## 1. Core Harness Loop (Anti-Staleness Lifecycle)
Every change in this repository follows one closed loop:

```mermaid
flowchart LR
    Prompt["1. User Prompt (docs/PROMPTS.md)"] --> Spec["2. Spec & Scope (docs/SPEC.md)"]
    Spec --> Decisions["3. ADRs (docs/DECISIONS.md)"]
    Decisions --> Plan["4. Plan & TODO (docs/PLAN.md, docs/TODO.md)"]
    Plan --> Code["5. Code & Tests (src/, api/, app/, tests/)"]
    Code --> Verify["6. Automated Harness Gate (scripts/verify_harness.py + pytest)"]
    Verify -->|Update docs if changed| Plan
```

## 2. Document Responsibilities (Single Source of Truth)
| File | Owner / Role | When It Must Be Updated |
| :--- | :--- | :--- |
| `AGENTS.md` | Top-level agent & engineer contract | Whenever repo commands, invariants, or `docs/` index change |
| `docs/PROMPTS.md` | Verbatim user prompt & clarification history | Whenever the user gives new scope or requirements |
| `docs/SPEC.md` | Functional, ML, MLOps, and UI acceptance criteria | Whenever product features or requirements change |
| `docs/DECISIONS.md` | Architecture Decision Records (ADRs) | Whenever a tech choice, formula, or trade-off changes |
| `docs/ARCHITECTURE.md` | Folder map, data flow, and FastAPI endpoint table | Whenever modules, files, or API endpoints change |
| `docs/PLAN.md` | Phased roadmap & verification gates | Whenever a phase starts, completes, or changes scope |
| `docs/TODO.md` | Granular live task checklist | Immediately after completing or adding any task |
| `docs/RUNBOOK.md` | Local, MLflow, Docker, and troubleshooting commands | Whenever runtime commands or dependencies change |
| `docs/DEPLOYMENT_CLOUDFLARE.md` | Domain (GoDaddy/BigRock) + Cloudflare DNS guide | Whenever hosting or DNS topology changes |

## 3. Automated Anti-Staleness Guardrails
Documentation is enforced by code—not memory—via `scripts/verify_harness.py` and `tests/test_harness_docs.py`:
1. **Doc Index Parity**: Every `.md` file inside `docs/` must be listed in `AGENTS.md`.
2. **Module Parity**: Every core module listed in `docs/ARCHITECTURE.md` must exist on disk.
3. **API Contract Parity**: Every FastAPI endpoint listed in `docs/ARCHITECTURE.md` (`/health`, `/sample`, `/analyze`, `/rank`, `/metrics`) must be registered on `api.main.app`.

Run the harness check anytime:
```powershell
python -m scripts.verify_harness
pytest -v
```
