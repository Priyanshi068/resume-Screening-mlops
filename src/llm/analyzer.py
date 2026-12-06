"""Configurable Gemini / OpenAI-compatible LLM screening with automatic Fallback Mode."""

import json
import os
import re
import time
from typing import Any, Dict, List

import requests

from src.config import PROMPT_VERSION
from src.monitoring.logger import app_logger


def get_llm_runtime_config() -> Dict[str, Any]:
    """Read active LLM provider settings from environment variables dynamically."""
    provider_pref = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    openai_base_url = (
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        or "https://api.openai.com/v1"
    )
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "12"))

    if provider_pref == "gemini" and gemini_key:
        return {
            "provider": "gemini",
            "api_key": gemini_key,
            "model_name": gemini_model,
            "base_url": "",
            "timeout": timeout,
        }
    if provider_pref == "openai" and openai_key:
        return {
            "provider": "openai",
            "api_key": openai_key,
            "model_name": openai_model,
            "base_url": openai_base_url,
            "timeout": timeout,
        }
    if provider_pref == "auto":
        if gemini_key:
            return {
                "provider": "gemini",
                "api_key": gemini_key,
                "model_name": gemini_model,
                "base_url": "",
                "timeout": timeout,
            }
        if openai_key:
            return {
                "provider": "openai",
                "api_key": openai_key,
                "model_name": openai_model,
                "base_url": openai_base_url,
                "timeout": timeout,
            }

    return {
        "provider": "fallback",
        "api_key": "",
        "model_name": "hybrid_evidence_v2",
        "base_url": "",
        "timeout": timeout,
    }


def get_llm_status_summary() -> Dict[str, str]:
    """Return UI-safe LLM connection state without exposing secrets."""
    cfg = get_llm_runtime_config()
    if cfg["provider"] in ("gemini", "openai"):
        return {
            "llm_mode": "LLM Active",
            "provider": cfg["provider"],
            "model_name": cfg["model_name"],
            "prompt_version": PROMPT_VERSION,
        }
    return {
        "llm_mode": "Fallback Mode",
        "provider": "local-heuristic",
        "model_name": "hybrid_evidence_v2",
        "prompt_version": PROMPT_VERSION,
    }


def build_structured_prompt(
    resume_text: str,
    jd_text: str,
    heuristic_context: Dict[str, Any],
) -> str:
    """Build a compact JSON-output prompt for semantic screening and reasoning."""
    return (
        f"You are an expert technical recruiter and MLOps hiring evaluator (Prompt {PROMPT_VERSION}).\n"
        "Analyze the candidate resume against the Job Description and return ONLY valid JSON with these exact keys:\n"
        '{\n'
        '  "semantic_match_score": <number 0 to 100>,\n'
        '  "candidate_fit_summary": "<2-3 sentence summary of candidate fit>",\n'
        '  "evidence_reasoning": "<1-2 sentences verifying whether matched skills are backed by projects/experience vs listed only>",\n'
        '  "adjacent_skills_reasoning": "<1-2 sentences explaining transferable/adjacent skills such as PyTorch<->TensorFlow or MySQL<->PostgreSQL>",\n'
        '  "interview_questions": ["<targeted question 1 on weak/unproven skill>", "<targeted question 2 on weak/unproven skill>"],\n'
        '  "resume_improvement_suggestions": ["<actionable suggestion 1>", "<actionable suggestion 2>"]\n'
        '}\n\n'
        f"Pre-extracted signals:\n"
        f"- Proven in Projects: {heuristic_context.get('proven_skills', [])}\n"
        f"- Listed Only (Unproven): {heuristic_context.get('listed_only_skills', [])}\n"
        f"- Missing JD Skills: {heuristic_context.get('missing_skills', [])}\n"
        f"- Transferable Skills: {heuristic_context.get('transferable_skills', [])}\n"
        f"- Keyword Stuffing Flag: {heuristic_context.get('keyword_stuffing_flag', False)}\n\n"
        f"Job Description:\n{jd_text[:2500]}\n\n"
        f"Candidate Resume:\n{resume_text[:3500]}\n"
    )


def _call_gemini(
    prompt: str,
    api_key: str,
    model_name: str,
    response_mime_type: str | None = "application/json",
) -> tuple[str, str]:
    """Invoke Google Gemini via google-genai SDK, retrying on deprecated model 404."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    candidates = [model_name]
    if model_name != "gemini-3.5-flash-lite":
        candidates.append("gemini-3.5-flash-lite")

    config_kwargs: Dict[str, Any] = {"temperature": 0.2}
    if response_mime_type:
        config_kwargs["response_mime_type"] = response_mime_type

    last_exc: Exception | None = None
    for candidate_model in candidates:
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            return (response.text or ""), candidate_model
        except Exception as exc:
            last_exc = exc
            if "404" in str(exc) or "NOT_FOUND" in str(exc):
                continue
            raise
    raise last_exc if last_exc is not None else RuntimeError("Gemini call failed")


def _call_openai_compatible(
    prompt: str,
    api_key: str,
    model_name: str,
    base_url: str,
    timeout: float,
    json_mode: bool = True,
) -> str:
    """Invoke an OpenAI-compatible chat completions endpoint."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model_name,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": "Return valid JSON only." if json_mode else "You are a helpful AI assistant.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _parse_llm_json(raw_text: str) -> Dict[str, Any]:
    """Parse strict JSON from an LLM response, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON is not an object.")

    score = float(parsed["semantic_match_score"])
    score = round(max(0.0, min(100.0, score)), 2)

    questions = [str(q).strip() for q in parsed.get("interview_questions", []) if str(q).strip()]
    suggestions = [
        str(s).strip() for s in parsed.get("resume_improvement_suggestions", []) if str(s).strip()
    ]
    if len(questions) < 2:
        raise ValueError("LLM response returned fewer than 2 interview questions.")

    return {
        "llm_semantic_v3": score,
        "candidate_fit_summary": str(parsed.get("candidate_fit_summary", "")).strip(),
        "evidence_reasoning": str(parsed.get("evidence_reasoning", "")).strip(),
        "adjacent_skills_reasoning": str(parsed.get("adjacent_skills_reasoning", "")).strip(),
        "interview_questions": questions[:2],
        "resume_improvement_suggestions": suggestions[:3] or [
            "Quantify project impact and align missing JD skills with hands-on examples."
        ],
    }


def _build_fallback_analysis(
    candidate_name: str,
    heuristic_context: Dict[str, Any],
    fallback_reason: str,
) -> Dict[str, Any]:
    """Build deterministic fallback analysis matching hybrid_evidence_v2 when LLM is unavailable."""
    v2_score = float(heuristic_context.get("hybrid_evidence_v2", 0.0))
    proven = heuristic_context.get("proven_skills", [])
    listed_only = heuristic_context.get("listed_only_skills", [])
    missing = heuristic_context.get("missing_skills", [])
    transferable = heuristic_context.get("transferable_skills", [])
    ramp_up = heuristic_context.get("onboarding_ramp_up", "Medium")
    stuffing = bool(heuristic_context.get("keyword_stuffing_flag", False))

    fit_summary = (
        f"{candidate_name} achieves a {v2_score}% hybrid evidence match with {len(proven)} project-proven "
        f"skills and {ramp_up} estimated onboarding ramp-up. "
        + (
            "Keyword repetition without project backing lowered the score."
            if stuffing
            else f"Key gaps to probe include {', '.join(missing[:3]) or 'advanced production depth'}."
        )
    )

    if proven or listed_only:
        evidence_reasoning = (
            f"Verified {len(proven)} skills inside Projects/Experience ({', '.join(proven[:4]) or 'none'}); "
            f"{len(listed_only)} skills appear only in Skills headers ({', '.join(listed_only[:4]) or 'none'})."
        )
    else:
        evidence_reasoning = "No matching JD skills were verified inside Projects or Experience sections."

    if transferable:
        adjacent_reasoning = (
            f"Transferable background detected for {', '.join(transferable[:3])}, reducing onboarding ramp-up to {ramp_up}."
        )
    else:
        adjacent_reasoning = (
            f"No adjacent skill bridges were needed or detected; onboarding ramp-up is rated {ramp_up}."
        )

    questions: List[str] = []
    if listed_only:
        questions.append(
            f"You listed {listed_only[0]} without project details—describe a real bug or production task you solved with it."
        )
    if missing:
        questions.append(
            f"This role requires {missing[0]}; how does your current stack prepare you to learn {missing[0]} quickly?"
        )
    if len(questions) < 2 and transferable:
        questions.append(
            f"You have transferable exposure ({transferable[0]}); what key differences would you watch for in production?"
        )
    if len(questions) < 2 and proven:
        questions.append(
            f"Walk through the architecture, trade-offs, and measurable impact of your {proven[0]} project."
        )
    while len(questions) < 2:
        questions.append(
            "Explain one technical project from your resume end-to-end, including testing and deployment choices."
        )

    suggestions: List[str] = []
    if listed_only:
        suggestions.append(
            f"Add concrete project bullets demonstrating {', '.join(listed_only[:3])} instead of listing them only in Skills."
        )
    if missing:
        suggestions.append(
            f"Build or highlight a small hands-on project covering missing JD skills: {', '.join(missing[:3])}."
        )
    if stuffing:
        suggestions.append(
            "Remove repeated keyword blocks in your summary and replace them with measurable engineering outcomes."
        )
    if not suggestions:
        suggestions.append(
            "Include quantitative metrics (latency, accuracy, dataset size) in your project bullets to strengthen recruiter confidence."
        )

    return {
        "llm_semantic_v3": v2_score,
        "candidate_fit_summary": fit_summary,
        "evidence_reasoning": evidence_reasoning,
        "adjacent_skills_reasoning": adjacent_reasoning,
        "interview_questions": questions[:2],
        "resume_improvement_suggestions": suggestions[:3],
        "llm_status": "fallback",
        "llm_mode": "Fallback Mode",
        "llm_model_name": "hybrid_evidence_v2",
        "prompt_version": PROMPT_VERSION,
        "llm_latency_ms": 0.0,
        "llm_fallback_reason": fallback_reason,
    }


def evaluate_resume_with_llm(
    resume_text: str,
    jd_text: str,
    heuristic_context: Dict[str, Any],
    candidate_name: str = "Candidate",
) -> Dict[str, Any]:
    """Run configurable LLM evaluation and fall back safely to hybrid_evidence_v2 on errors."""
    cfg = get_llm_runtime_config()
    if cfg["provider"] == "fallback":
        return _build_fallback_analysis(
            candidate_name=candidate_name,
            heuristic_context=heuristic_context,
            fallback_reason="No GEMINI_API_KEY or OPENAI_API_KEY configured",
        )

    prompt = build_structured_prompt(resume_text, jd_text, heuristic_context)
    start = time.perf_counter()
    try:
        used_model = cfg["model_name"]
        if cfg["provider"] == "gemini":
            raw_output, used_model = _call_gemini(prompt, cfg["api_key"], cfg["model_name"])
        else:
            raw_output = _call_openai_compatible(
                prompt,
                cfg["api_key"],
                cfg["model_name"],
                cfg["base_url"],
                cfg["timeout"],
            )
        parsed = _parse_llm_json(raw_output)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            **parsed,
            "llm_status": "success",
            "llm_mode": "LLM Active",
            "llm_model_name": f"{cfg['provider']}:{used_model}",
            "prompt_version": PROMPT_VERSION,
            "llm_latency_ms": latency_ms,
            "llm_fallback_reason": "",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        app_logger.warning(
            "LLM call failed (%s:%s), using Fallback Mode: %s",
            cfg["provider"],
            cfg["model_name"],
            exc,
        )
        fallback = _build_fallback_analysis(
            candidate_name=candidate_name,
            heuristic_context=heuristic_context,
            fallback_reason=str(exc),
        )
        fallback["llm_latency_ms"] = latency_ms
        return fallback
