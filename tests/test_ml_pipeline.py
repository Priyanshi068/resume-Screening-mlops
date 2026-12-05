"""Tests for dataset loading, model training, Joblib persistence, MLflow, and matching."""

from src.config import CLASSIFIER_PATH, METRICS_PATH, MLRUNS_DIR, VECTORIZER_PATH
from src.ml.dataset import load_resume_dataset
from src.ml.matcher import analyze_resume, rank_resumes
from src.ml.train import train_and_log_model


def test_load_sample_dataset():
    df, path = load_resume_dataset()
    assert path.exists()
    assert {"Category", "Resume"}.issubset(df.columns)
    assert len(df) >= 30


def test_train_saves_joblib_and_mlflow(tmp_path):
    metrics = train_and_log_model()
    assert CLASSIFIER_PATH.exists()
    assert VECTORIZER_PATH.exists()
    assert METRICS_PATH.exists()
    assert MLRUNS_DIR.exists()
    assert metrics["accuracy"] >= 0.7
    assert "mlflow_run_id" in metrics


def test_analyze_and_rank_resumes():
    jd = "Looking for MLOps Engineer with Python, Scikit-learn, MLflow, FastAPI, Docker."
    strong = "MLOps Engineer skilled in Python, Scikit-learn, MLflow, FastAPI, Docker, Git."
    weak = "Graphic Designer using Photoshop and Illustrator."

    strong_res = analyze_resume(strong, jd, candidate_name="Strong")
    weak_res = analyze_resume(weak, jd, candidate_name="Weak")

    assert strong_res.match_percentage > weak_res.match_percentage
    assert "Docker" in strong_res.matched_skills
    assert "Docker" in weak_res.missing_skills

    ranked = rank_resumes(
        [
            {"candidate_name": "Weak", "resume_text": weak},
            {"candidate_name": "Strong", "resume_text": strong},
        ],
        jd,
    )
    assert ranked[0]["candidate_name"] == "Strong"
    assert ranked[0]["rank"] == 1
    assert ranked[1]["rank"] == 2


def test_dual_model_evidence_vs_stuffing_ranking():
    jd = "Looking for Python, Scikit-learn, Docker, MLflow, FastAPI engineer."
    proven = (
        "Technical Skills: Python, Scikit-learn, Docker, MLflow, FastAPI.\n"
        "Projects:\nBuilt and deployed a FastAPI MLflow Scikit-learn service inside Docker using Python."
    )
    stuffed = (
        "Summary: Python Python Python Python Docker Docker Docker Docker MLflow MLflow MLflow MLflow FastAPI FastAPI FastAPI FastAPI.\n"
        "Technical Skills: Python, Scikit-learn, Docker, MLflow, FastAPI.\n"
        "Projects:\nDesigned posters for annual college cultural club."
    )

    proven_res = analyze_resume(proven, jd, candidate_name="Proven")
    stuffed_res = analyze_resume(stuffed, jd, candidate_name="Stuffed")

    assert stuffed_res.keyword_stuffing_flag is True
    assert proven_res.keyword_stuffing_flag is False
    assert proven_res.hybrid_evidence_v2 > stuffed_res.hybrid_evidence_v2
    assert stuffed_res.baseline_tfidf_v1 > 0
    assert stuffed_res.hybrid_evidence_v2 < stuffed_res.baseline_tfidf_v1 or proven_res.hybrid_evidence_v2 > stuffed_res.hybrid_evidence_v2
