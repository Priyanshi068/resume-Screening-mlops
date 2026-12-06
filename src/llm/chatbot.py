"""Context-aware AI Help & Support Chatbot with Gemini and rule-based FAQ fallback."""

import time
from typing import Any, Dict, List, Optional

from src.config import CHAT_PROMPT_VERSION
from src.llm.analyzer import _call_gemini, _call_openai_compatible, get_llm_runtime_config
from src.monitoring.logger import app_logger

PROJECT_KNOWLEDGE = """
Resume Screening & Job Matching System Knowledge Base:
1. Evidence-Backed Scoring: Skills proven inside Projects or Experience sections receive full weight (1.0), whereas skills only listed in a Skills header receive half weight (0.5).
2. Adjacent / Transferable Skill Match: Related skills (PyTorch <-> TensorFlow, Scikit-learn <-> XGBoost, MySQL <-> PostgreSQL, FastAPI <-> Flask/Django, AWS <-> GCP/Azure, Docker <-> Kubernetes) receive 0.5 partial credit and compute an Onboarding Ramp-Up tier (Low, Medium, High).
3. Keyword-Stuffing Detector: Flags resumes that repeat skill keywords many times without project evidence and applies a -15% penalty in hybrid_evidence_v2.
4. 10-Resume Batch Ranking: In the 'Candidate Ranking' tab (or FastAPI POST /rank-batch), upload up to 10 PDFs or click 'Load 10 Sample Resumes & Sample JD'. Corrupt or empty PDFs are skipped safely without crashing; results appear in a downloadable CSV leaderboard with Top Interview Questions.
5. MLOps, LLMOps & Skill Drift:
   - Compares baseline_tfidf_v1 (pure TF-IDF cosine) vs hybrid_evidence_v2 vs llm_semantic_v3.
   - Logs all screening runs to logs/predictions.jsonl and MLflow (sqlite:///mlruns/mlflow.db).
   - Flags 'Skill Drift Detected' whenever incoming Job Descriptions contain emerging skills outside the core taxonomy (e.g., LangChain, Kubeflow, Airflow, Spark, RAG).
""".strip()


def _format_screening_context(screening_context: Optional[Dict[str, Any]]) -> str:
    """Summarize the user's latest single or batch screening result for prompt injection."""
    if not screening_context:
        return "No active resume screening or batch ranking result is attached yet."

    if "ranked_candidates" in screening_context:
        candidates = screening_context.get("ranked_candidates", [])
        top_lines = [
            f"#{c.get('rank')} {c.get('candidate_name')} (Match: {c.get('match_percentage')}%, "
            f"Evidence: {c.get('evidence_score')}%, Ramp-Up: {c.get('onboarding_ramp_up')}, "
            f"Missing: {', '.join(c.get('missing_skills', [])[:4]) or 'None'})"
            for c in candidates[:5]
        ]
        drift = screening_context.get("unrecognized_jd_skills", [])
        return (
            f"Latest 10-Resume Batch Ranking ({screening_context.get('processed_count', len(candidates))} processed):\n"
            + "\n".join(top_lines)
            + (f"\nDetected JD Skill Drift: {', '.join(drift)}" if drift else "")
        )

    return (
        f"Latest Single Resume Analysis for '{screening_context.get('candidate_name', 'Candidate')}':\n"
        f"- Overall Match: {screening_context.get('match_percentage')}% "
        f"(v1={screening_context.get('baseline_tfidf_v1')}%, v2={screening_context.get('hybrid_evidence_v2')}%, "
        f"v3={screening_context.get('llm_semantic_v3')}%)\n"
        f"- Evidence Score: {screening_context.get('evidence_score')}%, "
        f"Adjacent Score: {screening_context.get('adjacent_skill_score')}%, "
        f"Ramp-Up: {screening_context.get('onboarding_ramp_up')}\n"
        f"- Proven Skills: {', '.join(screening_context.get('proven_skills', [])) or 'None'}\n"
        f"- Listed-Only Skills: {', '.join(screening_context.get('listed_only_skills', [])) or 'None'}\n"
        f"- Missing Skills: {', '.join(screening_context.get('missing_skills', [])) or 'None'}\n"
        f"- Keyword-Stuffing Flag: {screening_context.get('keyword_stuffing_flag')}\n"
        f"- Resume Improvement Tips: {'; '.join(screening_context.get('resume_improvement_suggestions', []))}"
    )


def _rule_based_faq_fallback(
    message: str,
    screening_context: Optional[Dict[str, Any]],
) -> str:
    """Provide accurate, context-aware answers when Gemini/OpenAI is unavailable."""
    q = message.lower()

    if "evidence" in q or "weight" in q or "listed" in q or "stuff" in q:
        answer = (
            "**How Evidence-Backed Scoring & Anti-Stuffing Work:**\n"
            "- Skills verified inside your **Projects** or **Experience** sections get **full credit (1.0x)**.\n"
            "- Skills that only appear in a **Skills** header without project context get **half credit (0.5x)**.\n"
            "- If keywords are repeated excessively without project backing, the **Keyword-Stuffing Detector** flags the resume and applies a **-15% score penalty** in `hybrid_evidence_v2`."
        )
        if screening_context and "evidence_score" in screening_context:
            answer += (
                f"\n\n**In your latest result ({screening_context.get('candidate_name')}):** "
                f"Evidence Score is **{screening_context.get('evidence_score')}%** "
                f"(Proven: {', '.join(screening_context.get('proven_skills', [])[:5]) or 'None'}; "
                f"Listed-only: {', '.join(screening_context.get('listed_only_skills', [])[:5]) or 'None'})."
            )
        return answer

    if "10" in q or "batch" in q or "rank" in q or "upload" in q:
        answer = (
            "**How to Rank 10 Resumes at Once:**\n"
            "1. Open the **🏆 Candidate Ranking** tab in the sidebar.\n"
            "2. Either upload **1 to 10 PDFs** together or click **🧪 Load 10 Sample Resumes & Sample JD**.\n"
            "3. Click **📊 Rank Candidates** — FastAPI `POST /rank-batch` safely skips any corrupt/empty PDF without crashing, "
            "ranks candidates in a clean leaderboard table, and lets you export the results as CSV."
        )
        if screening_context and "ranked_candidates" in screening_context:
            top = screening_context["ranked_candidates"][:3]
            summary = "; ".join(f"#{c['rank']} {c['candidate_name']} ({c['match_percentage']}%)" for c in top)
            answer += f"\n\n**Your latest batch top 3:** {summary}."
        return answer

    if "mlops" in q or "drift" in q or "mlflow" in q or "v1" in q or "v3" in q:
        answer = (
            "**MLOps, LLMOps & Skill Drift in This Project:**\n"
            "- **Model Comparison**: Every screening logs `baseline_tfidf_v1` (pure TF-IDF), `hybrid_evidence_v2` (evidence + adjacency - stuffing), and `llm_semantic_v3` in `logs/predictions.jsonl` and MLflow (`sqlite:///mlruns/mlflow.db`).\n"
            "- **Skill Drift Detection**: When an incoming Job Description mentions emerging tools outside our core `SKILL_ALIASES` taxonomy (like `LangChain`, `Kubeflow`, `Airflow`, `Spark`, or `RAG`), the app raises a **Skill Drift Detected** alert so trainers know when to update the skill taxonomy and retrain."
        )
        if screening_context and screening_context.get("unrecognized_jd_skills"):
            answer += (
                f"\n\n**Drift observed in your latest JD:** {', '.join(screening_context['unrecognized_jd_skills'])}."
            )
        return answer

    if "improve" in q or "score" in q or "missing" in q or "tip" in q or "resume" in q:
        if screening_context and "missing_skills" in screening_context:
            missing = screening_context.get("missing_skills", [])
            listed = screening_context.get("listed_only_skills", [])
            tips = screening_context.get("resume_improvement_suggestions", [])
            return (
                f"**Personalized Tips for {screening_context.get('candidate_name', 'Your Latest Resume')} "
                f"(Current Match: {screening_context.get('match_percentage')}%):**\n"
                f"- **Move Listed-Only Skills into Projects:** {', '.join(listed[:4]) or 'All matched skills already have project evidence!'}\n"
                f"- **Address Missing JD Skills:** {', '.join(missing[:5]) or 'Zero missing skills!'}\n"
                + ("\n".join(f"- {t}" for t in tips) if tips else "")
            )
        if screening_context and "ranked_candidates" in screening_context:
            top = screening_context["ranked_candidates"][0]
            return (
                f"**Based on your latest batch (Top candidate: {top['candidate_name']} at {top['match_percentage']}%):**\n"
                "- Move core JD skills into **Projects / Experience** bullets so they earn full `1.0x` evidence weight instead of `0.5x`.\n"
                "- Avoid repeating keywords in summary blocks (triggers Keyword-Stuffing penalty).\n"
                f"- Cover missing JD skills like **{', '.join(top.get('missing_skills', [])[:4]) or 'production deployment metrics'}**."
            )
        return (
            "**How to Improve Your Resume Match Score:**\n"
            "1. **Prove skills in Projects/Experience** (1.0x weight) instead of only listing them in a Skills header (0.5x weight).\n"
            "2. **Highlight transferable tools** (e.g., TensorFlow if JD asks PyTorch, PostgreSQL if JD asks MySQL) to earn Adjacent Skill credit.\n"
            "3. **Avoid keyword stuffing** — write real engineering metrics rather than repeating buzzwords."
        )

    if "adjacent" in q or "transfer" in q or "ramp" in q:
        return (
            "**Adjacent / Transferable Skill Matching:**\n"
            "Related technologies like `PyTorch <-> TensorFlow`, `Scikit-learn <-> XGBoost`, and `MySQL <-> PostgreSQL` "
            "earn **0.5 partial credit** when the exact JD skill is missing, and determine the **Onboarding Ramp-Up** rating (`Low`, `Medium`, or `High`)."
        )

    return (
        "I am your **Resume Screener AI Assistant**. Ask me about:\n"
        "- **Evidence-Backed Scoring & Keyword-Stuffing Detection**\n"
        "- **10-Resume Batch Ranking** (`POST /rank-batch`)\n"
        "- **Adjacent / Transferable Skills** & Onboarding Ramp-Up\n"
        "- **MLOps, `v1` vs `v3` comparison, MLflow tracking & Skill Drift**\n"
        "- **How to improve your latest analyzed resume**"
    )


def answer_help_query(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    screening_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Answer a user support or screening-context question using Gemini/OpenAI or FAQ fallback."""
    cleaned_msg = (message or "").strip()
    if not cleaned_msg:
        raise ValueError("Chat message cannot be empty.")

    cfg = get_llm_runtime_config()
    context_block = _format_screening_context(screening_context)
    context_used = screening_context is not None

    if cfg["provider"] == "fallback":
        return {
            "reply": _rule_based_faq_fallback(cleaned_msg, screening_context),
            "chat_status": "Fallback",
            "llm_model_name": "rule_based_faq",
            "prompt_version": CHAT_PROMPT_VERSION,
            "latency_ms": 0.0,
            "context_used": context_used,
            "fallback_reason": "No GEMINI_API_KEY or OPENAI_API_KEY configured",
        }

    recent_turns = (history or [])[-6:]
    history_text = "\n".join(
        f"{turn.get('role', 'user').title()}: {turn.get('content', '')}" for turn in recent_turns
    )
    prompt = (
        f"You are the friendly AI Help & Support Assistant inside the Resume Screening & Job Matching app "
        f"(Prompt {CHAT_PROMPT_VERSION}). Answer clearly and concisely in simple English/Hinglish matching the user's tone.\n\n"
        f"{PROJECT_KNOWLEDGE}\n\n"
        f"Current User Session Context:\n{context_block}\n\n"
        + (f"Recent Conversation:\n{history_text}\n\n" if history_text else "")
        + f"User Question: {cleaned_msg}"
    )

    start = time.perf_counter()
    try:
        used_model = cfg["model_name"]
        if cfg["provider"] == "gemini":
            reply, used_model = _call_gemini(
                prompt,
                cfg["api_key"],
                cfg["model_name"],
                response_mime_type=None,
            )
        else:
            reply = _call_openai_compatible(
                prompt,
                cfg["api_key"],
                cfg["model_name"],
                cfg["base_url"],
                cfg["timeout"],
                json_mode=False,
            )

        reply_text = (reply or "").strip()
        if not reply_text:
            raise ValueError("Empty response from LLM")

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return {
            "reply": reply_text,
            "chat_status": "Gemini" if cfg["provider"] == "gemini" else "OpenAI",
            "llm_model_name": f"{cfg['provider']}:{used_model}",
            "prompt_version": CHAT_PROMPT_VERSION,
            "latency_ms": latency_ms,
            "context_used": context_used,
            "fallback_reason": "",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        app_logger.warning("Chatbot LLM call failed (%s), using FAQ fallback: %s", cfg["provider"], exc)
        return {
            "reply": _rule_based_faq_fallback(cleaned_msg, screening_context),
            "chat_status": "Fallback",
            "llm_model_name": "rule_based_faq",
            "prompt_version": CHAT_PROMPT_VERSION,
            "latency_ms": latency_ms,
            "context_used": context_used,
            "fallback_reason": str(exc),
        }
