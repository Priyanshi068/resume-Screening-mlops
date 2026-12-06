# Live Project Checklist (`TODO.md`)

> Rule: Update this file immediately as each item is completed or changed.

## Phase 1 — Harness Docs & Environment
- [x] Create `AGENTS.md` and `docs/` (`HARNESS.md`, `PROMPTS.md`, `SPEC.md`, `DECISIONS.md`, `ARCHITECTURE.md`, `PLAN.md`, `TODO.md`, `RUNBOOK.md`, `DEPLOYMENT_CLOUDFLARE.md`)
- [x] Create `scripts/verify_harness.py` anti-staleness verifier
- [x] Create `.gitignore`, `.dockerignore`, `pyproject.toml`, and `requirements.txt`
- [x] Create Python virtual environment (`.venv`) and verify package compatibility on Python 3.14.7

## Phase 2 — Dataset, PDF Extraction & NLP Skills
- [x] Create starter Kaggle-schema dataset `data/raw/resumes_sample.csv` and sample test PDFs in `data/samples/`
- [x] Implement `src/config.py` and `src/pdf/extractor.py` (PyPDF2)
- [x] Implement `src/nlp/preprocess.py` (cleaning, stopwords, lemmatization with safe offline fallback)
- [x] Implement `src/nlp/skills.py` (taxonomy, alias matching, matched & missing skills)
- [x] Write & pass `tests/test_pdf_nlp.py`

## Phase 3 — ML Matching, Classifier & MLflow
- [x] Implement `src/ml/dataset.py` (auto-detect Kaggle CSV or starter dataset)
- [x] Implement `src/ml/matcher.py` (TF-IDF + Cosine Similarity + Hybrid Skill Score)
- [x] Implement `src/ml/train.py` (train/test split, LogisticRegression classifier, metrics, Joblib save, MLflow SQLite logging)
- [x] Run `python -m src.ml.train` and verify `models/` + `mlruns/`
- [x] Write & pass `tests/test_ml_pipeline.py`

## Phase 4 — FastAPI Backend & Monitoring
- [x] Implement `src/monitoring/logger.py` (JSONL prediction logging & summary stats)
- [x] Implement `api/schemas.py` and `api/main.py` (`/health`, `/sample`, `/analyze`, `/rank`, `/metrics`)
- [x] Write & pass `tests/test_api.py`

## Phase 5 — Streamlit Professional Blue & White UI
- [x] Implement `.streamlit/config.toml` and `app/streamlit_app.py` with Home Page, Single Resume Screening, Candidate Ranking Dashboard, Sample Testing, and MLOps Monitoring tab
- [x] Smoke-test live FastAPI + Streamlit startup

## Phase 6 — Docker, Git, Docs & Final Verification
- [x] Create `Dockerfile`, `docker-compose.yml`, and `README.md`
- [x] Implement & pass `tests/test_harness_docs.py`
- [x] Run full `pytest -v` after final edits
- [x] Initialize Git repository and stage all files (run `git commit` after setting local `user.name` / `user.email`)

## Phase 7 — 10-PDF Batch Ranking, Unique ATS Features & Dual-Model Monitoring
- [x] Expand `scripts/generate_samples.py` to auto-generate 10 diverse sample PDFs (`ensure_10_sample_pdfs`)
- [x] Implement Evidence-Backed Skill Check, Adjacent/Transferable Skill Match (`Low/Medium/High` ramp-up), Keyword-Stuffing Detector, and JD Skill Drift Detector in `src/nlp/skills.py`
- [x] Implement `baseline_tfidf_v1` vs `hybrid_evidence_v2` scoring & `top_interview_question` in `src/ml/matcher.py`
- [x] Add resilient `POST /rank-batch` (max 10 PDFs, non-crashing corrupt/empty PDF handling) in `api/main.py`
- [x] Log `baseline_tfidf_v1`, `hybrid_evidence_v2`, and Skill Drift events in `src/monitoring/logger.py`
- [x] Update Streamlit `Candidate Ranking` (10-PDF leaderboard + CSV) and `MLOps & Monitoring` (`v1` vs `v2` + Drift alert) while preserving Blue & White theme
- [x] Update tests, run `scripts.verify_harness`, `pytest -v`, and restart live servers

## Phase 8 — Configurable LLM & LLMOps Integration
- [x] Create `.env.example`, install `google-genai` + `python-dotenv`, and load `.env` in `src/config.py`
- [x] Implement `src/llm/analyzer.py` (Gemini + OpenAI-compatible + automatic `Fallback Mode`)
- [x] Integrate `llm_semantic_v3`, Fit Summary, Evidence/Adjacent reasoning, 2 interview questions, and Resume Improvement Suggestions in `src/ml/matcher.py` and `api/main.py`
- [x] Log `llm_model_name`, `prompt_version`, `llm_latency_ms`, `llm_status` to `logs/predictions.jsonl` and MLflow (`resume-screening-llmops`)
- [x] Update Streamlit UI (`LLM Active` vs `Fallback Mode` badge, LLM reasoning panels, `baseline_tfidf_v1` vs `llm_semantic_v3` comparison chart/table)
- [x] Add `tests/test_llm_integration.py`, update `scripts/verify_harness.py`, run full `pytest -v`, and restart live servers

## Phase 9 — Context-Aware AI Help & Support Chatbot
- [x] Implement `src/llm/chatbot.py` (project knowledge + latest screening context + Gemini + rule-based FAQ fallback)
- [x] Add `POST /chat` endpoint and `logs/chat_logs.jsonl` telemetry (`latency_ms`, `chat_status`)
- [x] Add `"💬 AI Help & Support"` tab (4 quick starter buttons, `st.chat_message`, `st.chat_input`), sidebar Quick AI Helper, and chatbot telemetry panel in Streamlit
- [x] Sync Harness docs, run `scripts.verify_harness` + `pytest -v`, and verify live Gemini `/analyze` + `/chat` + Streamlit UI

## Phase 10 — Vercel Python Serverless Deployment Fix
- [x] Split slim API runtime deps (`requirements.txt` + `pyproject.toml` `[project].dependencies`) from `requirements-local.txt` (`streamlit`, `mlflow`, `pandas`, `pytest`, `fpdf2`)
- [x] Make `dotenv` import optional and route `LOGS_DIR`/`MLRUNS_DIR` to `/tmp/resume_screening` when `VERCEL` env is set (`src/config.py`, `src/monitoring/logger.py`)
- [x] Add `vercel.json`, `.vercelignore`, and Blue & White interactive Web UI at `GET /` (`api/web_ui.py`) + `GET /favicon.ico`
- [x] Sync Harness docs, verify `VERCEL=1` cold-start import + `pytest -v`, and commit + push to GitHub (`origin/main`)
