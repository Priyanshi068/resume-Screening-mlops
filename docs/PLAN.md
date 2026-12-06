# Phased Implementation Plan (`PLAN.md`)

| Phase | Scope | Key Deliverables | Verification Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Harness Docs & Repo Setup | `AGENTS.md`, `docs/*`, `.gitignore`, `requirements.txt`, Python `.venv` | Packages install cleanly; `docs/` structure created | Done |
| **Phase 2** | Dataset, PDF & NLP Skills | `src/pdf/extractor.py`, `src/nlp/preprocess.py`, `src/nlp/skills.py`, `data/raw/resumes_sample.csv`, sample PDFs | `pytest tests/test_pdf_nlp.py` passes | Done |
| **Phase 3** | ML Matching, Classifier & MLflow | `src/ml/dataset.py`, `src/ml/matcher.py`, `src/ml/train.py`, `models/`, `mlruns/` | Training succeeds, MLflow run & Joblib files exist, `pytest tests/test_ml_pipeline.py` passes | Done |
| **Phase 4** | FastAPI & Monitoring | `api/main.py`, `api/schemas.py`, `src/monitoring/logger.py` | `pytest tests/test_api.py` passes | Done |
| **Phase 5** | Blue & White Streamlit UI | `app/streamlit_app.py` (Home, Analyze, Rank Dashboard, Sample Test, Monitoring) | Streamlit app renders cleanly and processes sample + PDF uploads | Done |
| **Phase 6** | Docker, Git & Docs Sync | `Dockerfile`, `docker-compose.yml`, `README.md`, Git commit, `tests/test_harness_docs.py` | Full `pytest -v` passes, Git initialized, `docs/TODO.md` 100% synced | Done |
| **Phase 7** | 10-PDF Batch, Evidence & Drift Upgrade | `POST /rank-batch`, 10 sample PDFs, Evidence/Adjacent/Stuffing scoring, `v1` vs `v2` logging, Skill Drift alerts | `scripts.verify_harness`, `pytest -v`, and live FastAPI + Streamlit servers verified | Done |
| **Phase 8** | Configurable LLM & LLMOps | `src/llm/analyzer.py`, `.env.example`, `llm_semantic_v3`, Fit Summary, 2 Interview Questions, Resume Tips, MLflow LLMOps tracking | `pytest -v` passes (active + fallback + rate-limit tests) and live UI/API verified | Done |
| **Phase 9** | AI Help & Support Chatbot | `src/llm/chatbot.py`, `POST /chat`, Streamlit `"💬 AI Help & Support"` + sidebar helper, 4 quick starter buttons, `logs/chat_logs.jsonl` | `scripts.verify_harness`, `pytest -v`, and live Gemini `/analyze` + `/chat` verified | Done |
| **Phase 10** | Vercel Deployment Fix & Web UI | `vercel.json`, `.vercelignore`, slim `requirements.txt` + `pyproject.toml`, `requirements-local.txt`, `/tmp` serverless logging, `api/web_ui.py` at `GET /` | `scripts.verify_harness`, `pytest -v`, and `VERCEL=1` import check pass | Done |
