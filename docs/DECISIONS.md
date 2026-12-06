# Architecture Decision Records (`DECISIONS.md`)

This file records every key architectural and tooling decision so future contributors understand **why** choices were made.

---

## ADR-001: Python-First Stack (Streamlit + FastAPI) vs. MERN + Cloudflare Workers
- **Date:** 2026-12-04
- **Status:** Accepted
- **Context:** The prompt's Sections 5 & 8 specify `Python, Pandas, NumPy, Scikit-learn, NLTK, PyPDF2, Streamlit, FastAPI, MLflow, Joblib, Docker`. A later note asked about `MERN` and `Cloudflare free stack`. Environment inspection showed Python 3.14.7, Git, and Docker are installed, while Node.js is **not** installed. Furthermore, Cloudflare Workers/Pages free tier does not natively execute heavy Python ML libraries (`scikit-learn`, `pandas`, `nltk`, `mlflow`).
- **Decision:** Use **Streamlit (UI) + FastAPI (Backend API) + Python ML/MLflow + Docker**.
- **Consequences:**
  - 100% alignment with all MLOps assignment requirements in Sections 3–8.
  - Zero Node.js/MongoDB setup friction; beginner-friendly single-language codebase.
  - The FastAPI backend exposes clean REST JSON endpoints, so if a React/MERN frontend is ever added later on Cloudflare Pages, it can consume the exact same `/analyze` and `/rank` endpoints without rewriting ML logic.

## ADR-002: Kaggle Dataset Compatibility + Built-In Starter Dataset
- **Date:** 2026-12-04
- **Status:** Accepted
- **Context:** No Kaggle CSV file was present in the initial workspace (`idea.txt` was empty), and Kaggle downloads require user credentials.
- **Decision:** Provide a realistic, multi-category starter dataset (`data/raw/resumes_sample.csv`) following the exact Kaggle `UpdatedResumeDataSet.csv` schema (`Category`, `Resume`), and auto-detect any user-dropped Kaggle CSV in `data/raw/`.
- **Consequences:** Everything trains, evaluates, and runs out-of-the-box without external credentials, while seamlessly upgrading when the user drops the full Kaggle CSV into `data/raw/`.

## ADR-003: Hybrid Matching Score (TF-IDF Cosine + Skill Overlap)
- **Date:** 2026-12-04
- **Status:** Accepted
- **Context:** Pure TF-IDF cosine similarity can under-score short resumes or miss synonymous skills (e.g., `sklearn` vs `scikit-learn`), while pure keyword matching misses broader domain context.
- **Decision:** Compute a weighted hybrid score:
  - `60%` Scikit-learn **TF-IDF + Cosine Similarity** (using preprocessed text).
  - `40%` **Normalized Skill Overlap Ratio** (using curated skill taxonomy + alias mapping), defaulting smoothly to 100% TF-IDF if the JD specifies zero recognized taxonomy skills.
- **Consequences:** Intuitive, explainable matching percentages alongside clear Matched Skills and Missing Skills lists.

## ADR-004: FastAPI + Standalone Streamlit Resilience
- **Date:** 2026-12-04
- **Status:** Accepted
- **Context:** Users may run both FastAPI (`:8000`) and Streamlit (`:8501`) via Docker Compose, or launch Streamlit directly during demos.
- **Decision:** Streamlit calls FastAPI when `API_URL` is reachable, and automatically falls back to calling the local `src/` pipeline directly if FastAPI isn't running separately (clearly indicating the active mode in the UI).
- **Consequences:** Both decoupled microservice testing (FastAPI) and simple 1-command Streamlit demos work reliably.

## ADR-005: Automated Doc-to-Code Harness Verification
- **Date:** 2026-12-04
- **Status:** Accepted
- **Context:** Documentation often becomes stale after rapid edits.
- **Decision:** Maintain `tests/test_harness_docs.py` to assert that key files, docs, and requirements referenced in `docs/ARCHITECTURE.md` and `AGENTS.md` exist in the repository.
- **Consequences:** `pytest` fails fast if documentation drifts from actual files.

## ADR-006: Evidence-Backed Scoring, Adjacent Credit, Stuffing Penalty & Dual-Model Logging
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** Standard ATS TF-IDF pipelines can be gamed by repeating keywords in headers without project evidence and ignore transferable skills (e.g., `TensorFlow` vs `PyTorch`, `XGBoost` vs `Scikit-learn`, `PostgreSQL` vs `MySQL`).
- **Decision:** Introduce `hybrid_evidence_v2` alongside `baseline_tfidf_v1`:
  - Proven skills in `Projects`/`Experience` receive full (`1.0`) weight; listed-only skills receive `0.5` weight.
  - Adjacent/transferable skills receive `0.5` partial credit plus an onboarding ramp-up tier (`Low`/`Medium`/`High`).
  - Keyword-stuffing detection flags repeated unproven skill tokens and applies a `-15%` score penalty.
  - Both `baseline_tfidf_v1` and `hybrid_evidence_v2`, plus out-of-taxonomy JD Skill Drift flags, are logged per prediction to `logs/predictions.jsonl`.
- **Consequences:** Trainers and recruiters can directly observe ranking quality gains over pure TF-IDF and catch JD skill drift early.

## ADR-007: Configurable LLM Screening (Gemini / OpenAI) with Zero-Crash Fallback Mode
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** Trainers requested real LLM semantic scoring, fit summaries, evidence/adjacency reasoning, 2 interview questions, and resume improvement tips without breaking offline/free-tier reliability.
- **Decision:** Add `src/llm/analyzer.py` configurable via `.env` (`GEMINI_API_KEY` via `google-genai`, or `OPENAI_API_KEY` / `OPENAI_BASE_URL`), producing `llm_semantic_v3`. On missing key, timeout, or rate limit (`429`), automatically fall back to deterministic `hybrid_evidence_v2` (`Fallback Mode`) and log `llm_model_name`, `prompt_version`, `llm_latency_ms`, and `llm_status` to both `logs/predictions.jsonl` and MLflow (`resume-screening-llmops`).
- **Consequences:** Works identically with zero paid keys out-of-the-box and upgrades immediately to live LLM reasoning once `.env` is populated.

## ADR-008: Vercel Python Serverless Compatibility (Slim Runtime Deps + `/tmp` + Web UI at `/`)
- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** Deploying to Vercel failed with `ModuleNotFoundError: No module named 'dotenv'` because `pyproject.toml` lacked `[project].dependencies`, `requirements.txt` included heavy local-only packages (`mlflow`, `streamlit`, `pandas`, `pyarrow`, `matplotlib`) exceeding Vercel's serverless bundle budget, `logger.py` wrote to read-only `/var/task/logs`, and `/` had no handler.
- **Decision:** Keep `requirements.txt` and `pyproject.toml` `[project].dependencies` slim for `api/main.py` (moving `streamlit`, `mlflow`, `pandas`, `pytest`, `fpdf2` to `requirements-local.txt`), make `dotenv` optional and `mlflow` lazy-imported, route `LOGS_DIR` to `/tmp/resume_screening/logs` when `VERCEL` is set, add `vercel.json` + `.vercelignore`, and serve a responsive Blue & White Web UI at `GET /`.
- **Consequences:** `api/main.py` deploys cleanly on Vercel within bundle limits while preserving full local Streamlit + MLflow functionality.
