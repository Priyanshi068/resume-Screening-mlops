"""Train the Resume Category Classifier, log experiments to MLflow, and save via Joblib."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.config import (
    CLASSIFIER_PATH,
    METRICS_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLRUNS_DIR,
    VECTORIZER_PATH,
    ensure_directories,
)
from src.ml.dataset import load_resume_dataset
from src.nlp.preprocess import preprocess_text


def train_and_log_model(
    dataset_path: Path | None = None,
    test_size: float = 0.25,
    max_features: int = 3000,
    c_value: float = 2.0,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train TF-IDF + LogisticRegression model, log to MLflow, and save Joblib artifacts."""
    ensure_directories()

    df, resolved_path = load_resume_dataset(dataset_path)
    df["processed_resume"] = df["Resume"].apply(preprocess_text)
    df = df[df["processed_resume"].str.len() > 0].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_resume"],
        df["Category"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["Category"],
    )

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifier = LogisticRegression(C=c_value, max_iter=1000, random_state=random_state)
    classifier.fit(X_train_vec, y_train)

    y_pred = classifier.predict(X_test_vec)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "num_samples": int(len(df)),
        "num_train": int(len(X_train)),
        "num_test": int(len(X_test)),
        "num_categories": int(df["Category"].nunique()),
    }

    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(classifier, CLASSIFIER_PATH)

    metadata = {
        **metrics,
        "dataset_path": str(resolved_path.name),
        "categories": sorted(df["Category"].unique().tolist()),
        "model_type": "LogisticRegression + TfidfVectorizer",
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Track experiment locally using SQLite backend inside mlruns/ (MLflow 3.x standard)
    mlflow_db = MLRUNS_DIR / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            MLFLOW_EXPERIMENT_NAME,
            artifact_location=MLRUNS_DIR.as_uri(),
        )
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="tfidf-logreg-classifier") as run:
        mlflow.log_params(
            {
                "dataset": resolved_path.name,
                "test_size": test_size,
                "max_features": max_features,
                "ngram_range": "(1, 2)",
                "classifier": "LogisticRegression",
                "C": c_value,
            }
        )
        mlflow.log_metrics(
            {
                "accuracy": metrics["accuracy"],
                "precision_weighted": metrics["precision_weighted"],
                "recall_weighted": metrics["recall_weighted"],
                "f1_weighted": metrics["f1_weighted"],
            }
        )
        mlflow.sklearn.log_model(classifier, name="resume_classifier")
        mlflow.log_artifact(str(VECTORIZER_PATH))
        mlflow.log_artifact(str(METRICS_PATH))
        metadata["mlflow_run_id"] = run.info.run_id

    METRICS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    results = train_and_log_model()
    print(json.dumps(results, indent=2))
