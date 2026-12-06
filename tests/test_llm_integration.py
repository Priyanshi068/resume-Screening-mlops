"""Tests for configurable Gemini/OpenAI LLM screening, fallback resilience, and LLMOps tracking."""

import json

from src.llm.chatbot import answer_help_query
from src.ml.matcher import analyze_resume
from src.monitoring.logger import (
    get_chat_monitoring_summary,
    get_monitoring_summary,
    log_chat_interaction,
    log_prediction,
    track_llm_run_in_mlflow,
)


def test_llm_graceful_fallback_without_api_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "auto")

    resume = (
        "Technical Skills:\nPython, TensorFlow, Docker\n"
        "Projects:\nBuilt a TensorFlow model deployed in Docker with Python."
    )
    jd = "Need Python, PyTorch, Docker, FastAPI engineer."
    result = analyze_resume(resume, jd, candidate_name="Fallback Tester")

    assert result.llm_status == "fallback"
    assert result.llm_mode == "Fallback Mode"
    assert result.llm_model_name == "hybrid_evidence_v2"
    assert result.llm_semantic_v3 == result.hybrid_evidence_v2
    assert len(result.interview_questions) == 2
    assert len(result.resume_improvement_suggestions) >= 1
    assert "Fallback Tester" in result.candidate_fit_summary


def test_llm_active_gemini_success_and_rate_limit_fallback(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    mock_json = json.dumps(
        {
            "semantic_match_score": 88.5,
            "candidate_fit_summary": "Strong Python and Docker builder with transferable deep learning skills.",
            "evidence_reasoning": "Python and Docker are backed by production deployment projects.",
            "adjacent_skills_reasoning": "TensorFlow project experience transfers smoothly to PyTorch.",
            "interview_questions": [
                "How would you port your TensorFlow training loop to PyTorch?",
                "How do you structure FastAPI input validation for ML models?",
            ],
            "resume_improvement_suggestions": [
                "Add FastAPI endpoint benchmarks to your project bullets."
            ],
        }
    )

    monkeypatch.setattr("src.llm.analyzer._call_gemini", lambda prompt, key, model: (mock_json, model))

    resume = "Technical Skills: Python, TensorFlow, Docker.\nProjects:\nDeployed TensorFlow in Docker."
    jd = "Need Python, PyTorch, Docker, FastAPI."
    ok_res = analyze_resume(resume, jd, candidate_name="Gemini Tester")

    assert ok_res.llm_status == "success"
    assert ok_res.llm_mode == "LLM Active"
    assert ok_res.llm_model_name == "gemini:gemini-3.5-flash-lite"
    assert ok_res.llm_semantic_v3 == 88.5
    assert len(ok_res.interview_questions) == 2

    # Simulate rate limit (429) -> must fall back without crashing
    def _raise_rate_limit(*args, **kwargs):
        raise RuntimeError("429 Resource Exhausted")

    monkeypatch.setattr("src.llm.analyzer._call_gemini", _raise_rate_limit)
    fb_res = analyze_resume(resume, jd, candidate_name="RateLimit Tester")

    assert fb_res.llm_status == "fallback"
    assert fb_res.llm_mode == "Fallback Mode"
    assert fb_res.llm_semantic_v3 == fb_res.hybrid_evidence_v2


def test_llmops_logging_and_mlflow_tracking(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    log_file = tmp_path / "predictions.jsonl"
    res = analyze_resume(
        "Technical Skills: Python, FastAPI.\nProjects: Built FastAPI service.",
        "Need Python, FastAPI, Docker.",
        candidate_name="MLOps Logger",
    ).to_dict()

    log_prediction(res, latency_ms=12.5, source="pytest", log_path=log_file)
    summary = get_monitoring_summary(log_path=log_file)

    assert summary["total_predictions"] == 1
    assert summary["llm_fallback_count"] == 1
    assert summary["avg_llm_semantic_v3"] == res["llm_semantic_v3"]
    assert summary["recent_predictions"][0]["prompt_version"] == res["prompt_version"]

    run_id = track_llm_run_in_mlflow([res], source="pytest_llmops")
    assert run_id is not None


def test_chatbot_gemini_and_context_aware_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    ctx = {
        "candidate_name": "Aarav",
        "match_percentage": 72.5,
        "evidence_score": 80.0,
        "proven_skills": ["Python", "Docker"],
        "listed_only_skills": ["MLflow"],
        "missing_skills": ["PyTorch"],
        "resume_improvement_suggestions": ["Add an MLflow tracking project bullet."],
    }

    fb_reply = answer_help_query("How can I improve my resume match score?", screening_context=ctx)
    assert fb_reply["chat_status"] == "Fallback"
    assert fb_reply["context_used"] is True
    assert "Aarav" in fb_reply["reply"]
    assert "PyTorch" in fb_reply["reply"]

    chat_log = tmp_path / "chat_logs.jsonl"
    log_chat_interaction(fb_reply, user_message="How can I improve?", log_path=chat_log)
    chat_mon = get_chat_monitoring_summary(log_path=chat_log)
    assert chat_mon["total_chats"] == 1
    assert chat_mon["fallback_chats_count"] == 1

    # Mock Gemini success
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key")
    monkeypatch.setattr(
        "src.llm.chatbot._call_gemini",
        lambda prompt, key, model, response_mime_type=None: ("Evidence scoring checks Projects vs Skills.", model),
    )
    ok_reply = answer_help_query("How does Evidence-Backed Scoring work?", screening_context=ctx)
    assert ok_reply["chat_status"] == "Gemini"
    assert "Evidence scoring" in ok_reply["reply"]
