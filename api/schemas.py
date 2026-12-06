"""Pydantic response schemas for FastAPI endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class AnalyzeResponse(BaseModel):
    candidate_name: str
    match_percentage: float
    baseline_tfidf_v1: float
    hybrid_evidence_v2: float
    llm_semantic_v3: float
    score_delta: float
    tfidf_similarity: float
    skill_match_percentage: float
    evidence_score: float
    adjacent_skill_score: float
    onboarding_ramp_up: str
    keyword_stuffing_flag: bool
    stuffing_reason: str
    matched_skills: List[str]
    missing_skills: List[str]
    proven_skills: List[str]
    listed_only_skills: List[str]
    transferable_skills: List[str]
    resume_skills: List[str]
    jd_skills: List[str]
    predicted_category: str
    category_confidence: float
    top_interview_question: str
    interview_questions: List[str]
    candidate_fit_summary: str
    evidence_reasoning: str
    adjacent_skills_reasoning: str
    resume_improvement_suggestions: List[str]
    llm_status: str
    llm_mode: str
    llm_model_name: str
    prompt_version: str
    llm_latency_ms: float
    skill_drift_detected: bool
    unrecognized_jd_skills: List[str]


class RankedCandidate(AnalyzeResponse):
    rank: int


class RankResponse(BaseModel):
    total_candidates: int
    ranked_candidates: List[RankedCandidate]


class FailedFileEntry(BaseModel):
    filename: str
    error: str


class RankBatchResponse(BaseModel):
    total_uploaded: int
    processed_count: int
    failed_count: int
    llm_mode: str
    llm_model_name: str
    prompt_version: str
    skill_drift_detected: bool
    unrecognized_jd_skills: List[str]
    ranked_candidates: List[RankedCandidate]
    failed_files: List[FailedFileEntry]


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    service: str
    llm_mode: str
    llm_model_name: str
    prompt_version: str


class MetricsResponse(BaseModel):
    training_metrics: Dict[str, Any]
    monitoring: Dict[str, Any]


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatTurn] = []
    screening_context: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    reply: str
    chat_status: str
    llm_model_name: str
    prompt_version: str
    latency_ms: float
    context_used: bool
    fallback_reason: str = ""
