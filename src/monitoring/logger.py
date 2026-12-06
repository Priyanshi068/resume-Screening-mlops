"""Structured JSONL logging, LLMOps metrics, and MLflow experiment tracking."""

import json
import logging
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.config import (
    CHAT_LOG_PATH,
    CHAT_PROMPT_VERSION,
    IS_VERCEL,
    LOGS_DIR,
    MLFLOW_LLM_EXPERIMENT_NAME,
    MLRUNS_DIR,
    PREDICTION_LOG_PATH,
    PROMPT_VERSION,
)

app_logger = logging.getLogger("resume_screening")
if not app_logger.handlers:
    app_logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        app_logger.addHandler(file_handler)
    except OSError:
        pass

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    app_logger.addHandler(stream_handler)


def log_prediction(
    result: Dict[str, Any],
    latency_ms: float,
    source: str = "api",
    log_path: Path = PREDICTION_LOG_PATH,
) -> None:
    """Append one screening prediction record (v1, v2, v3, LLMOps & drift) to JSONL."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "candidate_name": result.get("candidate_name", "Candidate"),
        "match_percentage": result.get("match_percentage", 0.0),
        "baseline_tfidf_v1": result.get("baseline_tfidf_v1", result.get("tfidf_similarity", 0.0)),
        "hybrid_evidence_v2": result.get("hybrid_evidence_v2", result.get("match_percentage", 0.0)),
        "llm_semantic_v3": result.get("llm_semantic_v3", result.get("hybrid_evidence_v2", 0.0)),
        "score_delta": result.get("score_delta", 0.0),
        "tfidf_similarity": result.get("tfidf_similarity", 0.0),
        "skill_match_percentage": result.get("skill_match_percentage", 0.0),
        "evidence_score": result.get("evidence_score", 0.0),
        "adjacent_skill_score": result.get("adjacent_skill_score", 0.0),
        "keyword_stuffing_flag": bool(result.get("keyword_stuffing_flag", False)),
        "predicted_category": result.get("predicted_category", "Unknown"),
        "matched_skills_count": len(result.get("matched_skills", [])),
        "missing_skills_count": len(result.get("missing_skills", [])),
        "llm_model_name": result.get("llm_model_name", "hybrid_evidence_v2"),
        "prompt_version": result.get("prompt_version", PROMPT_VERSION),
        "llm_latency_ms": round(float(result.get("llm_latency_ms", 0.0)), 2),
        "llm_status": result.get("llm_status", "fallback"),
        "llm_mode": result.get("llm_mode", "Fallback Mode"),
        "skill_drift_detected": bool(result.get("skill_drift_detected", False)),
        "unrecognized_jd_skills": result.get("unrecognized_jd_skills", []),
        "latency_ms": round(float(latency_ms), 2),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    app_logger.info(
        "Screened '%s' | v1=%.2f%% | v2=%.2f%% | v3=%.2f%% | llm=%s (%s) | drift=%s",
        record["candidate_name"],
        record["baseline_tfidf_v1"],
        record["hybrid_evidence_v2"],
        record["llm_semantic_v3"],
        record["llm_status"],
        record["llm_model_name"],
        record["skill_drift_detected"],
    )


def track_llm_run_in_mlflow(
    results: List[Dict[str, Any]],
    source: str = "api",
) -> str | None:
    """Log aggregate LLMOps metrics, model name, and prompt version to MLflow SQLite."""
    if not results or IS_VERCEL:
        return None
    if os.getenv("ENABLE_MLFLOW_LLM_TRACKING", "true").strip().lower() == "false":
        return None

    try:
        import mlflow

        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        mlflow_db = MLRUNS_DIR / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
        if mlflow.get_experiment_by_name(MLFLOW_LLM_EXPERIMENT_NAME) is None:
            mlflow.create_experiment(
                MLFLOW_LLM_EXPERIMENT_NAME,
                artifact_location=MLRUNS_DIR.as_uri(),
            )
        mlflow.set_experiment(MLFLOW_LLM_EXPERIMENT_NAME)

        count = len(results)
        avg_v1 = round(sum(r.get("baseline_tfidf_v1", 0.0) for r in results) / count, 2)
        avg_v2 = round(sum(r.get("hybrid_evidence_v2", 0.0) for r in results) / count, 2)
        avg_v3 = round(sum(r.get("llm_semantic_v3", avg_v2) for r in results) / count, 2)
        avg_llm_lat = round(sum(r.get("llm_latency_ms", 0.0) for r in results) / count, 2)
        success_cnt = sum(1 for r in results if r.get("llm_status") == "success")
        fallback_cnt = count - success_cnt

        first = results[0]
        with mlflow.start_run(run_name=f"llmops-{source}") as run:
            mlflow.log_params(
                {
                    "source": source,
                    "llm_model_name": first.get("llm_model_name", "hybrid_evidence_v2"),
                    "prompt_version": first.get("prompt_version", PROMPT_VERSION),
                    "llm_status": first.get("llm_status", "fallback"),
                    "batch_size": count,
                }
            )
            mlflow.log_metrics(
                {
                    "avg_baseline_tfidf_v1": avg_v1,
                    "avg_hybrid_evidence_v2": avg_v2,
                    "avg_llm_semantic_v3": avg_v3,
                    "avg_llm_latency_ms": avg_llm_lat,
                    "llm_success_count": float(success_cnt),
                    "llm_fallback_count": float(fallback_cnt),
                }
            )
            return run.info.run_id
    except Exception as exc:
        app_logger.warning("MLflow LLMOps tracking skipped: %s", exc)
        return None


def get_monitoring_summary(
    log_path: Path = PREDICTION_LOG_PATH,
    recent_limit: int = 15,
) -> Dict[str, Any]:
    """Compute live monitoring aggregates across v1, v2, v3, LLMOps, and skill drift."""
    empty_summary = {
        "total_predictions": 0,
        "avg_match_percentage": 0.0,
        "avg_baseline_tfidf_v1": 0.0,
        "avg_hybrid_evidence_v2": 0.0,
        "avg_llm_semantic_v3": 0.0,
        "avg_latency_ms": 0.0,
        "avg_llm_latency_ms": 0.0,
        "llm_success_count": 0,
        "llm_fallback_count": 0,
        "llm_model_counts": {},
        "stuffing_flagged_count": 0,
        "drift_events_count": 0,
        "drift_skills_seen": {},
        "category_counts": {},
        "recent_predictions": [],
        "chat_monitoring": get_chat_monitoring_summary(recent_limit=recent_limit),
    }
    if not log_path.exists():
        return empty_summary

    records: List[Dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return empty_summary

    total = len(records)
    avg_match = round(sum(r.get("match_percentage", 0.0) for r in records) / total, 2)
    avg_v1 = round(
        sum(r.get("baseline_tfidf_v1", r.get("tfidf_similarity", 0.0)) for r in records) / total,
        2,
    )
    avg_v2 = round(
        sum(r.get("hybrid_evidence_v2", r.get("match_percentage", 0.0)) for r in records) / total,
        2,
    )
    avg_v3 = round(
        sum(r.get("llm_semantic_v3", r.get("hybrid_evidence_v2", 0.0)) for r in records) / total,
        2,
    )
    avg_latency = round(sum(r.get("latency_ms", 0.0) for r in records) / total, 2)
    avg_llm_latency = round(sum(r.get("llm_latency_ms", 0.0) for r in records) / total, 2)

    llm_success = sum(1 for r in records if r.get("llm_status") == "success")
    llm_fallback = total - llm_success
    llm_model_counts = dict(Counter(r.get("llm_model_name", "hybrid_evidence_v2") for r in records))
    stuffing_count = sum(1 for r in records if r.get("keyword_stuffing_flag"))
    drift_count = sum(1 for r in records if r.get("skill_drift_detected"))

    drift_counter: Counter[str] = Counter()
    for r in records:
        for skill in r.get("unrecognized_jd_skills", []):
            drift_counter[skill] += 1

    category_counts = dict(Counter(r.get("predicted_category", "Unknown") for r in records))

    return {
        "total_predictions": total,
        "avg_match_percentage": avg_match,
        "avg_baseline_tfidf_v1": avg_v1,
        "avg_hybrid_evidence_v2": avg_v2,
        "avg_llm_semantic_v3": avg_v3,
        "avg_latency_ms": avg_latency,
        "avg_llm_latency_ms": avg_llm_latency,
        "llm_success_count": llm_success,
        "llm_fallback_count": llm_fallback,
        "llm_model_counts": llm_model_counts,
        "stuffing_flagged_count": stuffing_count,
        "drift_events_count": drift_count,
        "drift_skills_seen": dict(drift_counter.most_common()),
        "category_counts": category_counts,
        "recent_predictions": list(reversed(records[-recent_limit:])),
        "chat_monitoring": get_chat_monitoring_summary(recent_limit=recent_limit),
    }


def log_chat_interaction(
    chat_result: Dict[str, Any],
    user_message: str,
    source: str = "api:/chat",
    log_path: Path = CHAT_LOG_PATH,
) -> None:
    """Append one AI Help & Support chatbot interaction record to JSONL."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "chat_status": chat_result.get("chat_status", "Fallback"),
        "llm_model_name": chat_result.get("llm_model_name", "rule_based_faq"),
        "prompt_version": chat_result.get("prompt_version", CHAT_PROMPT_VERSION),
        "latency_ms": round(float(chat_result.get("latency_ms", 0.0)), 2),
        "context_used": bool(chat_result.get("context_used", False)),
        "message_preview": user_message[:80],
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    app_logger.info(
        "Chat %s (%s) | latency=%.2fms | context=%s",
        record["chat_status"],
        record["llm_model_name"],
        record["latency_ms"],
        record["context_used"],
    )


def get_chat_monitoring_summary(
    log_path: Path = CHAT_LOG_PATH,
    recent_limit: int = 15,
) -> Dict[str, Any]:
    """Compute chatbot latency and Gemini vs Fallback status aggregates."""
    empty = {
        "total_chats": 0,
        "gemini_chats_count": 0,
        "fallback_chats_count": 0,
        "avg_chat_latency_ms": 0.0,
        "recent_chats": [],
    }
    if not log_path.exists():
        return empty

    records: List[Dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not records:
        return empty

    total = len(records)
    gemini_cnt = sum(1 for r in records if r.get("chat_status") in ("Gemini", "OpenAI"))
    fallback_cnt = total - gemini_cnt
    avg_lat = round(sum(r.get("latency_ms", 0.0) for r in records) / total, 2)
    return {
        "total_chats": total,
        "gemini_chats_count": gemini_cnt,
        "fallback_chats_count": fallback_cnt,
        "avg_chat_latency_ms": avg_lat,
        "recent_chats": list(reversed(records[-recent_limit:])),
    }
