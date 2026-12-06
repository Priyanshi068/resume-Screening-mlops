# System Architecture (`ARCHITECTURE.md`)

## High-Level Flow

```mermaid
flowchart LR
    User["Recruiter / Student Browser"] --> UI["Streamlit Blue & White UI (app/streamlit_app.py)"]
    UI -->|HTTP JSON / Fallback| API["FastAPI Service (api/main.py)"]
    API --> PDF["PDF Extractor (src/pdf/extractor.py)"]
    API --> NLP["NLP & Skill Extractor (src/nlp/)"]
    API --> ML["TF-IDF Matcher & Classifier (src/ml/)"]
    API --> MON["Prediction Logger & Monitor (src/monitoring/logger.py)"]
    TRAIN["Training Pipeline (src/ml/train.py)"] --> DATA["Dataset (data/raw/)"]
    TRAIN --> MLFLOW["MLflow Tracking (mlruns/)"]
    TRAIN --> MODELS["Joblib Artifacts (models/)"]
    ML --> MODELS
```

## Directory Layout
```text
Resume screening/
├── AGENTS.md                        # Harness engineering rules & commands
├── README.md                        # Beginner-friendly setup & Hinglish guide
├── pyproject.toml                   # Project metadata, Vercel Python deps & pytest config
├── requirements.txt                 # Slim runtime deps (Vercel FastAPI compatible)
├── requirements-local.txt           # Local MLOps UI & training deps (Streamlit, MLflow, Pandas)
├── vercel.json                      # Vercel FastAPI routing configuration
├── .vercelignore                    # Excludes heavy local/test artifacts from Vercel bundle
├── Dockerfile                       # Container image for FastAPI + Streamlit
├── docker-compose.yml               # Multi-service orchestration (api + ui)
├── .streamlit/config.toml           # Blue & White UI theme configuration
├── .gitignore
├── .dockerignore
├── scripts/
│   ├── generate_samples.py          # Sample PDF & JD generator
│   └── verify_harness.py            # Anti-staleness doc-to-code verifier
├── docs/
│   ├── HARNESS.md                   # Harness Engineering loop & guardrails
│   ├── PROMPTS.md                   # Verbatim user prompt log
│   ├── SPEC.md                      # Requirements & acceptance criteria
│   ├── DECISIONS.md                 # Architecture Decision Records (ADRs)
│   ├── ARCHITECTURE.md              # This file (single source of truth)
│   ├── PLAN.md                      # Phased build & test plan
│   ├── TODO.md                      # Live task tracker
│   ├── RUNBOOK.md                   # Operations & troubleshooting guide
│   └── DEPLOYMENT_CLOUDFLARE.md     # GoDaddy/BigRock + Cloudflare DNS guide
├── data/
│   ├── raw/                         # resumes_sample.csv (+ optional Kaggle CSV)
│   └── samples/                     # Sample PDFs / JDs for 1-click testing
├── models/                          # Saved Joblib classifier, vectorizer & metrics
├── logs/                            # Structured JSONL prediction & app logs
├── src/
│   ├── __init__.py
│   ├── config.py                    # Central paths & model settings
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── analyzer.py              # Gemini / OpenAI-compatible LLM + Fallback Mode
│   │   └── chatbot.py               # Context-aware AI Help & Support chatbot + FAQ fallback
│   ├── pdf/
│   │   ├── __init__.py
│   │   └── extractor.py             # PyPDF2 PDF text extraction
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── preprocess.py            # Cleaning, stopwords, lemmatization
│   │   └── skills.py                # Skill taxonomy, aliases & extraction
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── dataset.py               # Kaggle/sample CSV loader
│   │   ├── matcher.py               # TF-IDF cosine + skill hybrid matcher
│   │   └── train.py                 # Train classifier, evaluate, log to MLflow
│   └── monitoring/
│       ├── __init__.py
│       └── logger.py                # JSONL prediction logger & summary metrics
├── api/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic request/response models
│   ├── web_ui.py                    # Blue & White HTML UI served at GET / (Vercel-ready)
│   └── main.py                      # FastAPI endpoints
├── app/
│   └── streamlit_app.py             # Blue & White responsive Streamlit UI
└── tests/
│   ├── test_harness_docs.py         # Prevents stale docs
│   ├── test_pdf_nlp.py              # PDF + NLP + skill extraction tests
│   ├── test_ml_pipeline.py          # Training, Joblib & matcher tests
│   ├── test_llm_integration.py      # Gemini/OpenAI LLM & fallback tests
│   └── test_api.py                  # FastAPI TestClient endpoint tests
```

## FastAPI Endpoints (`api/main.py`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Blue & White Web UI (Vercel-compatible HTML frontend calling the REST API) |
| `GET` | `/health` | Service health, classifier readiness, and LLM Active/Fallback status |
| `GET` | `/sample` | Returns sample resume text & sample JD for demo testing |
| `POST` | `/analyze` | Analyze single resume (PDF or text) with Hybrid + LLM insights |
| `POST` | `/rank` | Rank multiple uploaded PDFs/texts against a JD |
| `POST` | `/rank-batch` | Resiliently rank up to 10 PDFs with evidence, adjacency, LLM reasoning & drift checks |
| `POST` | `/chat` | Context-aware AI Help & Support chatbot backed by Gemini with FAQ fallback |
| `GET` | `/metrics` | Training metrics + live MLOps/LLMOps (`v1` vs `v2` vs `v3`), chat & drift summary |
