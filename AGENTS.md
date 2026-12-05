# AGENTS.md — Repository Harness & Engineering Guide

This repository implements the **Resume Screening and Job Matching System** using **Harness Engineering** principles: living documentation that never goes stale, deterministic tests, modular Python components, and reproducible MLOps pipelines.

## Single Source of Truth (`docs/`)
Always read and keep these documents synchronized with the codebase:
- `docs/HARNESS.md` — Harness Engineering lifecycle, doc ownership, and anti-staleness guardrails.
- `docs/PROMPTS.md` — Verbatim user prompt history and requirement clarifications.
- `docs/SPEC.md` — Original user prompt requirements, scope, and acceptance criteria.
- `docs/DECISIONS.md` — Architecture Decision Records (ADRs) explaining every major technical choice and trade-off.
- `docs/ARCHITECTURE.md` — System architecture, folder map, ML pipeline, and API contract.
- `docs/PLAN.md` — Phased implementation plan with verification gates.
- `docs/TODO.md` — Live task checklist; must reflect the exact current state of the repo.
- `docs/RUNBOOK.md` — Local, MLflow, Kaggle dataset, Docker, and troubleshooting runbook.
- `docs/DEPLOYMENT_CLOUDFLARE.md` — GoDaddy/BigRock domain + Cloudflare DNS + Docker deployment guide.

## Repository Invariants (Harness Rules)
1. **No Stale Docs**: Whenever files, endpoints, or features are added/changed, update `docs/ARCHITECTURE.md`, `docs/PLAN.md`, and `docs/TODO.md` in the same step. Run `pytest tests/test_harness_docs.py` to enforce doc-to-code alignment.
2. **Beginner-Friendly, Clean Python**: Keep functions small, well-documented, and easy for a 3rd-year CSE student to read and explain.
3. **No Paid APIs or Hardcoded Secrets**: All NLP/ML runs locally using Scikit-learn, NLTK, and PyPDF2. Never commit API keys or tokens.
4. **Reproducible MLOps**: Every training run logs parameters, metrics, and artifacts to MLflow (`mlruns/`) and saves inference artifacts to `models/`.
5. **Verify Before Declaring Done**: Run `pytest` and live smoke checks (`FastAPI /health`, `Streamlit` startup, Docker build if daemon is active) after final edits.

## Standard Commands
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Train ML model + log to MLflow
python -m src.ml.train

# Start FastAPI backend
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Start Streamlit UI
streamlit run app/streamlit_app.py

# Run full test suite (including harness docs check)
pytest -v
```
