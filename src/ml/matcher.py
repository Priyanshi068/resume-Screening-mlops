"""Resume-to-Job-Description matching, evidence scoring, LLM semantic evaluation, and ranking."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import CLASSIFIER_PATH, SKILL_WEIGHT, TFIDF_WEIGHT, VECTORIZER_PATH
from src.llm.analyzer import evaluate_resume_with_llm, get_llm_runtime_config
from src.nlp.preprocess import preprocess_text
from src.nlp.skills import compare_skills


@dataclass
class MatchResult:
    """Structured screening output for one resume against a job description."""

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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_name": self.candidate_name,
            "match_percentage": self.match_percentage,
            "baseline_tfidf_v1": self.baseline_tfidf_v1,
            "hybrid_evidence_v2": self.hybrid_evidence_v2,
            "llm_semantic_v3": self.llm_semantic_v3,
            "score_delta": self.score_delta,
            "tfidf_similarity": self.tfidf_similarity,
            "skill_match_percentage": self.skill_match_percentage,
            "evidence_score": self.evidence_score,
            "adjacent_skill_score": self.adjacent_skill_score,
            "onboarding_ramp_up": self.onboarding_ramp_up,
            "keyword_stuffing_flag": self.keyword_stuffing_flag,
            "stuffing_reason": self.stuffing_reason,
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "proven_skills": self.proven_skills,
            "listed_only_skills": self.listed_only_skills,
            "transferable_skills": self.transferable_skills,
            "resume_skills": self.resume_skills,
            "jd_skills": self.jd_skills,
            "predicted_category": self.predicted_category,
            "category_confidence": self.category_confidence,
            "top_interview_question": self.top_interview_question,
            "interview_questions": self.interview_questions,
            "candidate_fit_summary": self.candidate_fit_summary,
            "evidence_reasoning": self.evidence_reasoning,
            "adjacent_skills_reasoning": self.adjacent_skills_reasoning,
            "resume_improvement_suggestions": self.resume_improvement_suggestions,
            "llm_status": self.llm_status,
            "llm_mode": self.llm_mode,
            "llm_model_name": self.llm_model_name,
            "prompt_version": self.prompt_version,
            "llm_latency_ms": self.llm_latency_ms,
            "skill_drift_detected": self.skill_drift_detected,
            "unrecognized_jd_skills": self.unrecognized_jd_skills,
        }


def _load_classifier_artifacts():
    """Load saved Joblib classifier and vectorizer if trained."""
    if CLASSIFIER_PATH.exists() and VECTORIZER_PATH.exists():
        classifier = joblib.load(CLASSIFIER_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return classifier, vectorizer
    return None, None


def predict_resume_category(resume_text: str) -> tuple[str, float]:
    """Predict the closest job role category for a resume using the saved classifier."""
    classifier, vectorizer = _load_classifier_artifacts()
    if classifier is None or vectorizer is None:
        return "Unclassified (Train model first)", 0.0

    processed = preprocess_text(resume_text)
    if not processed:
        return "Insufficient Text", 0.0

    features = vectorizer.transform([processed])
    predicted = str(classifier.predict(features)[0])

    confidence = 0.0
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(features)[0]
        confidence = round(float(max(probs) * 100.0), 2)
    return predicted, confidence


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """Compute Cosine Similarity (0.0 to 1.0) between preprocessed resume and JD."""
    proc_resume = preprocess_text(resume_text)
    proc_jd = preprocess_text(jd_text)
    if not proc_resume or not proc_jd:
        return 0.0

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([proc_resume, proc_jd])
    score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    return max(0.0, min(1.0, score))


def analyze_resume(
    resume_text: str,
    jd_text: str,
    candidate_name: str = "Candidate",
    use_llm: bool = True,
) -> MatchResult:
    """Analyze a resume across baseline_tfidf_v1, hybrid_evidence_v2, and llm_semantic_v3."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description cannot be empty.")

    tfidf_score = compute_tfidf_similarity(resume_text, jd_text)
    skill_info = compare_skills(resume_text, jd_text)
    skill_ratio: Optional[float] = skill_info["skill_match_ratio"]
    jd_skills: List[str] = skill_info["jd_skills"]
    evidence_score: float = skill_info["evidence_score"]
    transferable_skills: List[str] = skill_info["transferable_skills"]
    stuffing_flag: bool = skill_info["keyword_stuffing_flag"]

    baseline_v1 = round(tfidf_score * 100.0, 2)

    if skill_ratio is None:
        hybrid_raw = tfidf_score
        skill_pct = 0.0
    else:
        transferable_credit = 0.5 * len(transferable_skills) / max(1, len(jd_skills))
        effective_skill_ratio = min(1.0, (evidence_score / 100.0) + transferable_credit)
        hybrid_raw = (TFIDF_WEIGHT * tfidf_score) + (SKILL_WEIGHT * effective_skill_ratio)
        skill_pct = round(skill_ratio * 100.0, 2)

    if stuffing_flag:
        hybrid_raw = max(0.0, hybrid_raw - 0.15)

    hybrid_v2 = round(min(1.0, hybrid_raw) * 100.0, 2)
    predicted_category, confidence = predict_resume_category(resume_text)

    heuristic_context = {
        "hybrid_evidence_v2": hybrid_v2,
        "proven_skills": skill_info["proven_skills"],
        "listed_only_skills": skill_info["listed_only_skills"],
        "missing_skills": skill_info["missing_skills"],
        "transferable_skills": transferable_skills,
        "onboarding_ramp_up": skill_info["onboarding_ramp_up"],
        "keyword_stuffing_flag": stuffing_flag,
    }

    if use_llm:
        llm_out = evaluate_resume_with_llm(
            resume_text=resume_text,
            jd_text=jd_text,
            heuristic_context=heuristic_context,
            candidate_name=candidate_name,
        )
    else:
        from src.llm.analyzer import _build_fallback_analysis

        llm_out = _build_fallback_analysis(candidate_name, heuristic_context, "LLM disabled")

    llm_v3 = float(llm_out["llm_semantic_v3"])
    overall_match = (
        round((0.4 * hybrid_v2) + (0.6 * llm_v3), 2)
        if llm_out["llm_status"] == "success"
        else hybrid_v2
    )
    if stuffing_flag and llm_out["llm_status"] == "success":
        overall_match = round(max(0.0, overall_match - 10.0), 2)

    questions = llm_out["interview_questions"]

    return MatchResult(
        candidate_name=candidate_name,
        match_percentage=overall_match,
        baseline_tfidf_v1=baseline_v1,
        hybrid_evidence_v2=hybrid_v2,
        llm_semantic_v3=llm_v3,
        score_delta=round(overall_match - baseline_v1, 2),
        tfidf_similarity=baseline_v1,
        skill_match_percentage=skill_pct,
        evidence_score=evidence_score,
        adjacent_skill_score=skill_info["adjacent_skill_score"],
        onboarding_ramp_up=skill_info["onboarding_ramp_up"],
        keyword_stuffing_flag=stuffing_flag,
        stuffing_reason=skill_info["stuffing_reason"],
        matched_skills=skill_info["matched_skills"],
        missing_skills=skill_info["missing_skills"],
        proven_skills=skill_info["proven_skills"],
        listed_only_skills=skill_info["listed_only_skills"],
        transferable_skills=transferable_skills,
        resume_skills=skill_info["resume_skills"],
        jd_skills=jd_skills,
        predicted_category=predicted_category,
        category_confidence=confidence,
        top_interview_question=questions[0],
        interview_questions=questions,
        candidate_fit_summary=llm_out["candidate_fit_summary"],
        evidence_reasoning=llm_out["evidence_reasoning"],
        adjacent_skills_reasoning=llm_out["adjacent_skills_reasoning"],
        resume_improvement_suggestions=llm_out["resume_improvement_suggestions"],
        llm_status=llm_out["llm_status"],
        llm_mode=llm_out["llm_mode"],
        llm_model_name=llm_out["llm_model_name"],
        prompt_version=llm_out["prompt_version"],
        llm_latency_ms=llm_out["llm_latency_ms"],
        skill_drift_detected=skill_info["skill_drift_detected"],
        unrecognized_jd_skills=skill_info["unrecognized_jd_skills"],
    )


def rank_resumes(
    resumes: List[Dict[str, str]],
    jd_text: str,
    use_llm: bool = True,
) -> List[Dict[str, Any]]:
    """Score and rank multiple candidates concurrently when LLM is active."""
    if not resumes:
        return []

    def _score_one(item: Dict[str, str]) -> Dict[str, Any]:
        return analyze_resume(
            item.get("resume_text", ""),
            jd_text,
            candidate_name=item.get("candidate_name", "Candidate"),
            use_llm=use_llm,
        ).to_dict()

    cfg = get_llm_runtime_config()
    if use_llm and cfg["provider"] != "fallback" and len(resumes) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(resumes))) as pool:
            results = list(pool.map(_score_one, resumes))
    else:
        results = [_score_one(item) for item in resumes]

    results.sort(
        key=lambda r: (
            r["match_percentage"],
            r["evidence_score"],
            len(r["matched_skills"]),
        ),
        reverse=True,
    )
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank
    return results
