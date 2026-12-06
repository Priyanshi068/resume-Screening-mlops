# Operations & Troubleshooting Runbook (`RUNBOOK.md`)

## 1. Quick Local Run (Windows PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1

# Install slim runtime + local UI/MLflow deps
pip install -r requirements.txt -r requirements-local.txt

# Generate sample PDFs & sample JD (already generated in data/samples/)
python -m scripts.generate_samples

# Train classifier + log to MLflow + save Joblib models
python -m src.ml.train

# Terminal 1 — Start FastAPI backend
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Start Streamlit UI
streamlit run app/streamlit_app.py
```

## 2. Optional Tools
- **MLflow UI**:
  ```powershell
  mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
  ```
- **Full Test Suite & Harness Verification**:
  ```powershell
  python -m scripts.verify_harness
  pytest -v
  ```

## 3. Enabling Optional Live LLM (Gemini or OpenAI-Compatible)
Copy `.env.example` to `.env` and add either a `GEMINI_API_KEY` or `OPENAI_API_KEY`:
```powershell
Copy-Item .env.example .env
```
If no key is set (or if rate-limited), the app automatically runs in **Fallback Mode** (`hybrid_evidence_v2`) without crashing.

## 4. Using the Full Kaggle Resume Dataset
1. Download Kaggle's `UpdatedResumeDataSet.csv` or `Resume.csv`.
2. Copy the CSV into `data/raw/`.
3. Run `python -m src.ml.train` — `src/ml/dataset.py` automatically prefers Kaggle CSVs over `resumes_sample.csv`.

## 4. Docker Compose Execution
Ensure **Docker Desktop** is running first, then:
```powershell
docker compose up --build
```
- FastAPI Docs: `http://localhost:8000/docs`
- Streamlit App: `http://localhost:8501`

## 5. Vercel Deployment (FastAPI + Web UI at `/`)
1. Vercel auto-detects `api/main.py` (FastAPI) without path-stripping `rewrites`, and `requirements.txt` / `pyproject.toml` include only slim runtime packages (`python-dotenv`, `fastapi`, `scikit-learn`, `PyPDF2`, `nltk`, `google-genai`).
2. Add `GEMINI_API_KEY` in **Vercel Project Settings → Environment Variables** (optional — works in Fallback Mode without it).
3. Push to GitHub (`git push origin main`) or run `vercel --prod`.

## 6. Common Troubleshooting
- **MLflow FileStore error (`mlflow >= 3.x`)**: Solved by using `sqlite:///mlruns/mlflow.db` in `src/ml/train.py`.
- **`pytest` import error (`No module named 'src'`)**: Solved by `pythonpath = ["."]` in `pyproject.toml`.
- **Scanned image PDFs**: `PyPDF2` reads text-based PDFs; scanned image PDFs raise a clear `ValueError` asking for a text-based PDF.
