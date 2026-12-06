"""FastAPI REST API for Resume Screening, Batch Ranking, LLM Reasoning, and LLMOps."""
import os
import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
import json
import time
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from api.schemas import (
    AnalyzeResponse,
    ChatRequest,
    ChatResponse,
    FailedFileEntry,
    HealthResponse,
    MetricsResponse,
    RankBatchResponse,
    RankResponse,
)
from api.web_ui import WEB_UI_HTML
from src.config import CLASSIFIER_PATH, DATA_SAMPLES_DIR, METRICS_PATH, VECTORIZER_PATH
from src.llm.analyzer import get_llm_status_summary
from src.llm.chatbot import answer_help_query
from src.ml.matcher import analyze_resume, rank_resumes
from src.monitoring.logger import (
    app_logger,
    get_monitoring_summary,
    log_chat_interaction,
    log_prediction,
    track_llm_run_in_mlflow,
)
from src.nlp.skills import detect_skill_drift
from src.pdf.extractor import extract_text_from_pdf

MAX_BATCH_RESUMES = 10

app = FastAPI(
    title="Resume Screening & Job Matching API",
    description="Beginner-friendly MLOps & LLMOps REST API using TF-IDF, Evidence Scoring, Gemini/OpenAI LLM, and MLflow.",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root_home() -> HTMLResponse:
    """Serve the lightweight Blue-and-White Web UI (ideal for Vercel deployments)."""
    return HTMLResponse(content=WEB_UI_HTML)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    """Avoid 404 log noise on favicon requests."""
    return Response(status_code=204)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health, classifier readiness, and LLM Active/Fallback status."""
    ready = CLASSIFIER_PATH.exists() and VECTORIZER_PATH.exists()
    llm_state = get_llm_status_summary()
    return HealthResponse(
        status="ok",
        model_ready=ready,
        service="resume-screening-api",
        llm_mode=llm_state["llm_mode"],
        llm_model_name=llm_state["model_name"],
        prompt_version=llm_state["prompt_version"],
    )


@app.get("/sample")
def get_sample_data() -> dict:
    """Return a ready-to-test sample resume text and sample job description."""
    sample_pdf = DATA_SAMPLES_DIR / "sample_mlops_resume.pdf"
    sample_jd_path = DATA_SAMPLES_DIR / "sample_jd.txt"

    if sample_pdf.exists():
        resume_text = extract_text_from_pdf(sample_pdf)
    else:
        resume_text = (
            "Aarav Sharma - B.Tech CSE 3rd Year.\n"
            "Technical Skills: Python, Scikit-learn, Pandas, NumPy, NLP, TF-IDF, PyPDF2, "
            "FastAPI, Streamlit, MLflow, Joblib, Docker, Git, SQL.\n"
            "Projects:\n"
            "- Built an Automated Resume Screening API with FastAPI, Docker, MLflow, and Scikit-learn."
        )

    if sample_jd_path.exists():
        jd_text = sample_jd_path.read_text(encoding="utf-8")
    else:
        jd_text = (
            "Looking for a Junior MLOps & Python ML Engineer skilled in Python, Scikit-learn, "
            "NLP, TF-IDF, PyPDF2, FastAPI, Streamlit, MLflow, Joblib, Docker, Git, and SQL."
        )

    return {
        "candidate_name": "Aarav Sharma (Sample MLOps Resume)",
        "resume_text": resume_text,
        "job_description": jd_text,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_endpoint(
    job_description: str = Form(...),
    candidate_name: str = Form("Candidate"),
    resume_text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> AnalyzeResponse:
    """Analyze a single resume (PDF or text) with hybrid evidence + configurable LLM."""
    start = time.perf_counter()

    extracted_text = (resume_text or "").strip()
    resolved_name = candidate_name.strip() or "Candidate"

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        try:
            extracted_text = extract_text_from_pdf(raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if resolved_name == "Candidate" and file.filename:
            resolved_name = file.filename.rsplit(".", 1)[0]

    if not extracted_text:
        raise HTTPException(
            status_code=400,
            detail="Provide either a PDF 'file' or non-empty 'resume_text'.",
        )

    try:
        result = analyze_resume(extracted_text, job_description, candidate_name=resolved_name).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - start) * 1000.0
    log_prediction(result, latency_ms=latency_ms, source="fastapi:/analyze")
    track_llm_run_in_mlflow([result], source="fastapi_analyze")
    return AnalyzeResponse(**result)


@app.post("/rank", response_model=RankResponse)
async def rank_endpoint(
    job_description: str = Form(...),
    files: List[UploadFile] = File(...),
) -> RankResponse:
    """Upload multiple PDF resumes and return them ranked by matching percentage."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF resume.")

    start = time.perf_counter()
    parsed_resumes = []
    for uploaded in files:
        raw_bytes = await uploaded.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail=f"File '{uploaded.filename}' is empty.")
        try:
            text = extract_text_from_pdf(raw_bytes)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"Error in '{uploaded.filename}': {exc}"
            ) from exc
        name = (uploaded.filename or "Candidate").rsplit(".", 1)[0]
        parsed_resumes.append({"candidate_name": name, "resume_text": text})

    try:
        ranked = rank_resumes(parsed_resumes, job_description)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - start) * 1000.0
    for item in ranked:
        log_prediction(item, latency_ms=latency_ms / len(ranked), source="fastapi:/rank")
    track_llm_run_in_mlflow(ranked, source="fastapi_rank")

    app_logger.info("Ranked %d resumes in %.2fms", len(ranked), latency_ms)
    return RankResponse(total_candidates=len(ranked), ranked_candidates=ranked)


@app.post("/rank-batch", response_model=RankBatchResponse)
async def rank_batch_endpoint(
    job_description: str = Form(...),
    files: List[UploadFile] = File(...),
) -> RankBatchResponse:
    """Process up to 10 PDF resumes in one resilient batch with LLM/Fallback insights."""
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one PDF resume.")
    if len(files) > MAX_BATCH_RESUMES:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_BATCH_RESUMES} PDF resumes allowed per batch.",
        )
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    start = time.perf_counter()
    parsed_resumes = []
    failed_files: List[FailedFileEntry] = []

    for uploaded in files:
        filename = uploaded.filename or "unknown.pdf"
        try:
            raw_bytes = await uploaded.read()
            if not raw_bytes:
                raise ValueError("Uploaded PDF file is empty.")
            text = extract_text_from_pdf(raw_bytes)
            name = filename.rsplit(".", 1)[0]
            parsed_resumes.append({"candidate_name": name, "resume_text": text})
        except Exception as exc:
            app_logger.warning("Skipped corrupt/empty PDF '%s': %s", filename, exc)
            failed_files.append(FailedFileEntry(filename=filename, error=str(exc)))

    ranked = rank_resumes(parsed_resumes, job_description) if parsed_resumes else []
    drift = detect_skill_drift(job_description)
    llm_state = get_llm_status_summary()

    latency_ms = (time.perf_counter() - start) * 1000.0
    per_item_latency = latency_ms / max(1, len(ranked))
    for item in ranked:
        log_prediction(item, latency_ms=per_item_latency, source="fastapi:/rank-batch")
    if ranked:
        track_llm_run_in_mlflow(ranked, source="fastapi_rank_batch")

    active_mode = ranked[0]["llm_mode"] if ranked else llm_state["llm_mode"]
    active_model = ranked[0]["llm_model_name"] if ranked else llm_state["model_name"]

    app_logger.info(
        "Batch ranked %d/%d resumes (%d failed) | mode=%s in %.2fms",
        len(ranked),
        len(files),
        len(failed_files),
        active_mode,
        latency_ms,
    )
    return RankBatchResponse(
        total_uploaded=len(files),
        processed_count=len(ranked),
        failed_count=len(failed_files),
        llm_mode=active_mode,
        llm_model_name=active_model,
        prompt_version=llm_state["prompt_version"],
        skill_drift_detected=bool(drift["skill_drift_detected"]),
        unrecognized_jd_skills=list(drift["unrecognized_jd_skills"]),
        ranked_candidates=ranked,
        failed_files=failed_files,
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics_endpoint() -> MetricsResponse:
    """Return latest model training evaluation metrics and live MLOps/LLMOps stats."""
    training_metrics = {}
    if METRICS_PATH.exists():
        training_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    return MetricsResponse(
        training_metrics=training_metrics,
        monitoring=get_monitoring_summary(),
    )


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    """Context-aware AI Help & Support chatbot backed by Gemini with FAQ fallback."""
    try:
        history = [turn.model_dump() for turn in payload.history]
        result = answer_help_query(
            message=payload.message,
            history=history,
            screening_context=payload.screening_context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_chat_interaction(result, user_message=payload.message, source="fastapi:/chat")
    return ChatResponse(**result)
