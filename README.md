# 🎯 Resume Screening and Job Matching System (MLOps Project)

Ek beginner-friendly, complete end-to-end **Resume Screening & Job Matching Web Application** jo resumes (PDF/Text) aur Job Descriptions ko analyze karke **Matching Score %**, **Matched & Missing Skills**, **Predicted Role Category**, aur **Candidate Ranking Dashboard** generate karti hai — saath mein **MLflow**, **Joblib**, **FastAPI**, **Logging/Monitoring**, aur **Docker** ke saath.

---

## ✨ Key Features
- **Professional Blue & White Website (Streamlit)**: Home page, Single Resume Analyzer, Multi-Resume Candidate Ranking Dashboard, 1-Click Sample Testing, and MLOps Monitoring tab.
- **PDF Parsing (PyPDF2)**: Upload single or multiple PDF resumes directly.
- **NLP Preprocessing & Skill Extraction (NLTK + Regex Taxonomy)**: Text cleaning, stopword removal, lemmatization, and alias-aware skill matching (`sklearn` → `Scikit-learn`, `k8s` → `Kubernetes`, etc.).
- **Hybrid ML Matching Score**: Combines **Scikit-learn TF-IDF + Cosine Similarity (60%)** with **Skill Match Ratio (40%)**, plus a **LogisticRegression** resume category classifier.
- **MLOps Pipeline**:
  - **MLflow** experiment tracking (`mlruns/`).
  - **Joblib** saved artifacts (`models/`).
  - **FastAPI** REST backend (`/health`, `/sample`, `/analyze`, `/rank`, `/metrics`).
  - **Monitoring & Logs** (`logs/predictions.jsonl` + `logs/app.log`).
  - **Docker & Docker Compose** ready.
- **Living Harness Docs (`docs/`)**: `SPEC.md`, `DECISIONS.md`, `ARCHITECTURE.md`, `PLAN.md`, `TODO.md`, and automated doc-sync tests (`tests/test_harness_docs.py`).

---

## 📁 Project Structure
```text
Resume screening/
├── AGENTS.md                   # Harness rules & standard commands
├── README.md                   # Setup & Hinglish project guide
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container build file
├── docker-compose.yml          # FastAPI + Streamlit multi-container setup
├── docs/                       # Living documentation (never stale)
├── data/
│   ├── raw/resumes_sample.csv  # Starter Kaggle-schema dataset (or drop Kaggle CSV here)
│   └── samples/                # Sample PDFs & sample_jd.txt
├── src/
│   ├── pdf/extractor.py        # PyPDF2 text extraction
│   ├── nlp/preprocess.py       # NLTK text preprocessing
│   ├── nlp/skills.py           # Skill taxonomy & comparison
│   ├── ml/dataset.py           # Dataset loader (Kaggle + sample)
│   ├── ml/matcher.py           # TF-IDF Cosine + Hybrid matcher
│   ├── ml/train.py             # Training + MLflow + Joblib
│   └── monitoring/logger.py    # JSONL monitoring & summary metrics
├── api/main.py                 # FastAPI REST API
├── app/streamlit_app.py        # Blue & White Streamlit UI
└── tests/                      # Automated Pytest suite
```

---

## 🚀 Installation & Execution Commands (Windows PowerShell)

### 1. Virtual Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Sample PDFs & Train ML Model (MLflow + Joblib)
```powershell
python -m scripts.generate_samples
python -m src.ml.train
```
*(Optional: Agar aap full Kaggle Resume Dataset use karna chahte hain, toh `UpdatedResumeDataSet.csv` ya `Resume.csv` ko `data/raw/` folder mein rakhein aur `python -m src.ml.train` dubara run karein.)*

### 3. Run FastAPI Backend (Terminal 1)
```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
API Docs: `http://localhost:8000/docs`

### 4. Run Streamlit Website (Terminal 2)
```powershell
streamlit run app/streamlit_app.py
```
Website URL: `http://localhost:8501`

### 5. View MLflow Experiment UI (Optional)
```powershell
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

### 6. Run Automated Tests
```powershell
pytest -v
```

### 7. Run with Docker Compose
```powershell
docker compose up --build
```
- FastAPI: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`
