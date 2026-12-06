# User Prompt & Requirements Log (`PROMPTS.md`)

This document preserves the user's original prompt and key instructions so requirements remain traceable and never drift.

---

## Prompt 1 — Initial Project Brief (2026-12-04)
- **Project Name**: Resume Screening and Job Matching System
- **User Context**: 3rd-year CSE student, beginner in MLOps; UI must look professional while Python code stays clean, simple, and easy to understand.
- **Website Features**:
  - Professional Home Page (Blue & White theme, clean dashboard, easy navigation, responsive).
  - Resume PDF upload option & Job Description input option.
  - Analyze Resume button.
  - Extract skills from resume, compare with job requirements, show Matched Skills & Missing Skills, and generate Matching Percentage.
  - Candidate ranking & result dashboard.
  - Sample resume and job description testing option.
- **Machine Learning**:
  - Python, Kaggle Resume Dataset compatibility, NLP preprocessing, skill extraction, Scikit-learn TF-IDF + Cosine Similarity, and basic resume classification.
- **MLOps**:
  - Model training & evaluation, MLflow experiment tracking, Joblib model persistence, FastAPI deployment, basic logging & monitoring, Git & GitHub integration, Docker containerization.
- **Constraints & Engineering Style**:
  - Complete working website (not frontend-only), beginner-friendly code, Hinglish explanations, proper folder structure, `requirements.txt`, `README.md`, installation & run commands, no paid APIs, test every feature.
  - Harness Engineering approach: keep prompt, decisions, architecture, plan, and TODOs in `docs/` so documentation never goes stale.
  - Future domain/deployment note: GoDaddy or BigRock domain + Cloudflare DNS (documented in `docs/DEPLOYMENT_CLOUDFLARE.md`).

## Prompt 2 — Execution Approval (2026-12-04)
- User replied `"ok"` to proceed end-to-end with the recommended Python MLOps stack (`Streamlit + FastAPI + Scikit-learn + MLflow + Docker`) and Harness Docs.

## Prompt 3 — Harness Docs Confirmation (2026-12-04)
- User requested `"okay Harness Docs create them"` — expanded `docs/` with `HARNESS.md`, `PROMPTS.md`, `RUNBOOK.md`, and automated anti-staleness verification (`scripts/verify_harness.py`).

## Prompt 4 — Batch Ranking, ATS Differentiation & Dual-Model MLOps Upgrade (2026-12-05)
- Added 10-PDF upload & auto-generated 10 diverse sample PDFs with `"Load 10 Sample Resumes"` demo button and `POST /rank-batch` resilient FastAPI endpoint.
- Added Evidence-Backed Skill Check, Adjacent/Transferable Skill Match (`Low/Medium/High` onboarding ramp-up), Keyword-Stuffing Detector, and Top Interview Question leaderboard column.
- Added dual-model logging (`baseline_tfidf_v1` vs `hybrid_evidence_v2`) and incoming JD `Skill Drift Detected` alerts in `logs/predictions.jsonl` and the `MLOps & Monitoring` tab.

## Prompt 5 — Configurable LLM + LLMOps Upgrade (2026-12-05)
- Added configurable Gemini (`google-genai`) and OpenAI-compatible LLM integration via `.env` / `.env.example` with automatic `Fallback Mode` (`hybrid_evidence_v2`) when keys are absent or rate-limited.
- Added semantic match score (`llm_semantic_v3`), 2–3 line Candidate Fit Summary, Evidence & Adjacent Skills reasoning, 2 targeted interview questions, and Resume Improvement Suggestions across Single & 10-PDF Batch flows.
- Added LLMOps logging (`llm_model_name`, `prompt_version`, `llm_latency_ms`, `llm_status`) to `logs/predictions.jsonl`, MLflow `resume-screening-llmops` tracking, and `baseline_tfidf_v1` vs `llm_semantic_v3` comparison charts/tables in `MLOps & Monitoring`.

## Prompt 6 — AI Help & Support Chatbot + MCP Status Check (2026-12-06)
- Added `"💬 AI Help & Support"` page (`st.chat_message` + `st.chat_input` + 4 quick starter buttons) and a sidebar Quick AI Helper widget matching the Blue & White UI theme.
- Added context-aware FastAPI `POST /chat` endpoint (`src/llm/chatbot.py`) powered by Gemini (`gemini-2.5-flash` / `3.5-flash-lite` retry) with rule-based FAQ fallback, plus chat latency & status logging in `logs/chat_logs.jsonl` and `MLOps & Monitoring`.
