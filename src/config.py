"""Central configuration paths, environment loading, and serverless-safe constants."""

from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent
if load_dotenv is not None and (BASE_DIR / ".env").exists():
    load_dotenv(BASE_DIR / ".env", override=False)

IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
WRITABLE_BASE_DIR = Path("/tmp/resume_screening") if IS_VERCEL else BASE_DIR

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = WRITABLE_BASE_DIR / "logs"
MLRUNS_DIR = WRITABLE_BASE_DIR / "mlruns"

DEFAULT_SAMPLE_DATASET = DATA_RAW_DIR / "resumes_sample.csv"
CLASSIFIER_PATH = MODELS_DIR / "resume_classifier.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.json"
PREDICTION_LOG_PATH = LOGS_DIR / "predictions.jsonl"
CHAT_LOG_PATH = LOGS_DIR / "chat_logs.jsonl"

TFIDF_WEIGHT = 0.60
SKILL_WEIGHT = 0.40

API_URL = os.getenv("RESUME_API_URL", "http://localhost:8000")
MLFLOW_EXPERIMENT_NAME = "resume-screening-mlops"
MLFLOW_LLM_EXPERIMENT_NAME = "resume-screening-llmops"
PROMPT_VERSION = "resume-screener-llm-v3.0"
CHAT_PROMPT_VERSION = "resume-screener-chat-v1.0"


def ensure_directories() -> None:
    """Create writable runtime directories if they do not exist."""
    for folder in (LOGS_DIR, MLRUNS_DIR):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    if not IS_VERCEL:
        for folder in (DATA_RAW_DIR, DATA_SAMPLES_DIR, MODELS_DIR):
            folder.mkdir(parents=True, exist_ok=True)
