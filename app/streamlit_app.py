"""Professional Blue-and-White Streamlit Web App for Resume Screening, LLM & LLMOps."""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.generate_samples import ensure_10_sample_pdfs
from src.config import API_URL, DATA_SAMPLES_DIR, METRICS_PATH
from src.llm.analyzer import get_llm_status_summary
from src.llm.chatbot import answer_help_query
from src.ml.matcher import analyze_resume, rank_resumes
from src.ml.train import train_and_log_model
from src.monitoring.logger import (
    get_monitoring_summary,
    log_chat_interaction,
    log_prediction,
    track_llm_run_in_mlflow,
)
from src.nlp.skills import detect_skill_drift
from src.pdf.extractor import extract_text_from_pdf

MAX_BATCH_RESUMES = 10

st.set_page_config(
    page_title="Resume Screening & Job Matching System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        color: #FFFFFF;
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(37, 99, 235, 0.18);
    }
    .hero-card h1 {
        color: #FFFFFF;
        margin: 0 0 0.5rem 0;
        font-size: 2rem;
    }
    .hero-card p {
        color: #DBEAFE;
        margin: 0;
        font-size: 1.05rem;
    }
    .info-card {
        background: #F8FAFC;
        border: 1px solid #DBEAFE;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1.2rem;
        height: 100%;
    }
    .info-card h4 {
        color: #1E3A8A;
        margin-top: 0;
    }
    .skill-pill {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        margin: 0.2rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .pill-matched {
        background: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #93C5FD;
    }
    .pill-missing {
        background: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
    }
    .pill-extra {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
    }
    .pill-transfer {
        background: #E0F2FE;
        color: #0369A1;
        border: 1px solid #7DD3FC;
    }
    .stButton > button[kind="primary"] {
        background-color: #1D4ED8;
        border-color: #1D4ED8;
        color: #FFFFFF;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_api_health() -> Dict[str, Any] | None:
    """Return FastAPI health payload if reachable, else None."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass
    return None


def render_skill_pills(skills: List[str], css_class: str, empty_msg: str) -> None:
    """Render skills as clean colored pill badges."""
    if not skills:
        st.caption(empty_msg)
        return
    html = "".join(f'<span class="skill-pill {css_class}">{skill}</span>' for skill in skills)
    st.markdown(html, unsafe_allow_html=True)


def render_llm_mode_badge(llm_mode: str, model_name: str, prompt_version: str = "") -> None:
    """Show a clear status banner indicating LLM Active vs Fallback Mode."""
    if llm_mode == "LLM Active":
        st.success(f"🤖 **LLM Active** — Model: `{model_name}` | Prompt: `{prompt_version}`")
    else:
        st.info(
            f"🛡️ **Fallback Mode** (`hybrid_evidence_v2`) — Using deterministic local scoring "
            f"(set `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` to enable live LLM)."
        )


def load_sample_texts() -> tuple[str, str, str]:
    """Load sample resume text and sample job description."""
    ensure_10_sample_pdfs()
    sample_pdf = DATA_SAMPLES_DIR / "sample_mlops_resume.pdf"
    sample_jd = DATA_SAMPLES_DIR / "sample_jd.txt"

    resume_text = extract_text_from_pdf(sample_pdf)
    jd_text = sample_jd.read_text(encoding="utf-8")
    return "Aarav Sharma (Sample)", resume_text, jd_text


def run_single_analysis(
    candidate_name: str,
    jd_text: str,
    pdf_bytes: bytes | None = None,
    pdf_filename: str | None = None,
    resume_text: str = "",
) -> Dict[str, Any]:
    """Run analysis via FastAPI if online, else fall back cleanly to local pipeline."""
    if get_api_health() is not None:
        data = {"job_description": jd_text, "candidate_name": candidate_name}
        files = None
        if pdf_bytes is not None:
            files = {"file": (pdf_filename or "resume.pdf", pdf_bytes, "application/pdf")}
        else:
            data["resume_text"] = resume_text
        resp = requests.post(f"{API_URL}/analyze", data=data, files=files, timeout=30)
        if resp.status_code != 200:
            raise ValueError(resp.json().get("detail", "API analysis failed."))
        return resp.json()

    start = time.perf_counter()
    text = extract_text_from_pdf(pdf_bytes) if pdf_bytes is not None else resume_text
    result = analyze_resume(text, jd_text, candidate_name=candidate_name).to_dict()
    latency_ms = (time.perf_counter() - start) * 1000.0
    log_prediction(result, latency_ms=latency_ms, source="streamlit:local")
    track_llm_run_in_mlflow([result], source="streamlit_local")
    return result


def run_batch_ranking(
    pdf_items: List[tuple[str, bytes]],
    jd_text: str,
) -> Dict[str, Any]:
    """Rank up to 10 PDFs via POST /rank-batch if online, else resilient local fallback."""
    if len(pdf_items) > MAX_BATCH_RESUMES:
        raise ValueError(f"Maximum {MAX_BATCH_RESUMES} PDF resumes allowed per batch.")

    if get_api_health() is not None:
        files = [("files", (fname, fbytes, "application/pdf")) for fname, fbytes in pdf_items]
        resp = requests.post(
            f"{API_URL}/rank-batch",
            data={"job_description": jd_text},
            files=files,
            timeout=90,
        )
        if resp.status_code != 200:
            raise ValueError(resp.json().get("detail", "API batch ranking failed."))
        return resp.json()

    start = time.perf_counter()
    parsed = []
    failed_files = []
    for fname, fbytes in pdf_items:
        try:
            if not fbytes:
                raise ValueError("Uploaded PDF file is empty.")
            parsed.append(
                {
                    "candidate_name": fname.rsplit(".", 1)[0],
                    "resume_text": extract_text_from_pdf(fbytes),
                }
            )
        except Exception as exc:
            failed_files.append({"filename": fname, "error": str(exc)})

    ranked = rank_resumes(parsed, jd_text) if parsed else []
    drift = detect_skill_drift(jd_text)
    llm_state = get_llm_status_summary()

    latency_ms = (time.perf_counter() - start) * 1000.0
    for item in ranked:
        log_prediction(item, latency_ms=latency_ms / max(1, len(ranked)), source="streamlit:local-batch")
    if ranked:
        track_llm_run_in_mlflow(ranked, source="streamlit_local_batch")

    return {
        "total_uploaded": len(pdf_items),
        "processed_count": len(ranked),
        "failed_count": len(failed_files),
        "llm_mode": ranked[0]["llm_mode"] if ranked else llm_state["llm_mode"],
        "llm_model_name": ranked[0]["llm_model_name"] if ranked else llm_state["model_name"],
        "prompt_version": llm_state["prompt_version"],
        "skill_drift_detected": drift["skill_drift_detected"],
        "unrecognized_jd_skills": drift["unrecognized_jd_skills"],
        "ranked_candidates": ranked,
        "failed_files": failed_files,
    }


def show_skill_drift_banner(drift_detected: bool, unknown_skills: List[str]) -> None:
    """Display an explicit alert when incoming JDs introduce out-of-taxonomy skills."""
    if drift_detected and unknown_skills:
        st.warning(
            f"⚠️ **Skill Drift Detected**: Incoming Job Description contains skills not yet in our core taxonomy: "
            f"**{', '.join(unknown_skills)}**. Consider updating `SKILL_ALIASES` and retraining."
        )


def run_chat_query(
    message: str,
    history: List[Dict[str, str]],
    screening_context: Dict[str, Any] | None,
) -> Dict[str, Any]:
    """Send chat query to FastAPI POST /chat if online, else local chatbot + logging."""
    clean_history = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    if get_api_health() is not None:
        resp = requests.post(
            f"{API_URL}/chat",
            json={
                "message": message,
                "history": clean_history,
                "screening_context": screening_context,
            },
            timeout=25,
        )
        if resp.status_code != 200:
            raise ValueError(resp.json().get("detail", "Chat API failed."))
        return resp.json()

    result = answer_help_query(
        message=message,
        history=clean_history,
        screening_context=screening_context,
    )
    log_chat_interaction(result, user_message=message, source="streamlit:local-chat")
    return result


if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "latest_screening_context" not in st.session_state:
    st.session_state.latest_screening_context = None


# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("## 🎯 Resume Screener")
    st.caption("MLOps + LLMOps Edition • Blue & White Theme")
    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📄 Analyze Resume",
            "🏆 Candidate Ranking",
            "📊 MLOps & Monitoring",
            "💬 AI Help & Support",
        ],
    )
    st.divider()
    api_health = get_api_health()
    if api_health:
        st.success(f"FastAPI Connected ({API_URL})")
        llm_mode = api_health.get("llm_mode", "Fallback Mode")
        llm_model = api_health.get("llm_model_name", "hybrid_evidence_v2")
    else:
        st.info("Local ML Pipeline Active (Start FastAPI anytime on :8000)")
        local_llm = get_llm_status_summary()
        llm_mode = local_llm["llm_mode"]
        llm_model = local_llm["model_name"]

    if llm_mode == "LLM Active":
        st.success(f"🤖 LLM Active: `{llm_model}`")
    else:
        st.warning("🛡️ Fallback Mode: `hybrid_evidence_v2`")

    with st.expander("💬 Quick AI Helper"):
        quick_q = st.text_input("Ask a quick question", key="sidebar_quick_q", placeholder="e.g. How does evidence score work?")
        if st.button("Ask Helper", key="sidebar_ask_btn", use_container_width=True) and quick_q.strip():
            try:
                ans = run_chat_query(
                    quick_q.strip(),
                    st.session_state.chat_messages,
                    st.session_state.latest_screening_context,
                )
                st.session_state.chat_messages.append({"role": "user", "content": quick_q.strip()})
                st.session_state.chat_messages.append(
                    {
                        "role": "assistant",
                        "content": ans["reply"],
                        "meta": f"{ans['chat_status']} ({ans['llm_model_name']}) • {ans['latency_ms']} ms",
                    }
                )
                st.markdown(ans["reply"])
                st.caption(f"Status: {ans['chat_status']} • {ans['latency_ms']} ms")
            except Exception as exc:
                st.error(f"Helper error: {exc}")


# --- Page 1: Home ---
if page == "🏠 Home":
    st.markdown(
        """
        <div class="hero-card">
            <h1>Resume Screening & Job Matching System</h1>
            <p>
                Hybrid Evidence-Backed NLP + Configurable Gemini/OpenAI LLM Evaluation,
                10-Resume Batch Ranking, and MLflow-tracked MLOps & LLMOps Monitoring.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. LLM + Evidence Screening</h4>
                <p>Generates semantic match score, 2-3 line Candidate Fit Summary,
                2 targeted interview questions, and resume improvement tips—with automatic Fallback Mode.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Adjacent Skill & 10-PDF Batch</h4>
                <p>Awards partial credit for transferable skills (<code>PyTorch ↔ TensorFlow</code>,
                <code>Scikit-learn ↔ XGBoost</code>, <code>MySQL ↔ PostgreSQL</code>) across up to 10 PDFs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. MLOps & LLMOps Tracking</h4>
                <p>Logs <b>baseline_tfidf_v1</b>, <b>hybrid_evidence_v2</b>, and <b>llm_semantic_v3</b>
                with prompt version, LLM latency, and Skill Drift in JSONL + MLflow.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Quick Walkthrough")
    st.markdown(
        """
        1. Open **📄 Analyze Resume** to screen a PDF with LLM Fit Summary, Interview Questions & Resume Tips.
        2. Open **🏆 Candidate Ranking** to upload up to **10 PDFs** or click **Load 10 Sample Resumes & Sample JD**.
        3. Open **📊 MLOps & Monitoring** to compare `baseline_tfidf_v1` vs `llm_semantic_v3` and inspect MLflow LLMOps telemetry.
        """
    )


# --- Page 2: Single Resume Analysis ---
elif page == "📄 Analyze Resume":
    st.title("📄 Single Resume Screening & LLM Reasoning")

    if "sample_resume_text" not in st.session_state:
        st.session_state.sample_resume_text = ""
    if "sample_jd_text" not in st.session_state:
        st.session_state.sample_jd_text = ""
    if "sample_candidate_name" not in st.session_state:
        st.session_state.sample_candidate_name = "Candidate"

    if st.button("✨ Load Sample Resume & Job Description"):
        name, r_text, j_text = load_sample_texts()
        st.session_state.sample_candidate_name = name
        st.session_state.sample_resume_text = r_text
        st.session_state.sample_jd_text = j_text
        st.toast("Sample Resume & JD loaded! Click 'Analyze Resume' below.")

    left, right = st.columns(2)
    with left:
        st.subheader("1. Candidate Resume")
        uploaded_pdf = st.file_uploader("Upload Resume PDF", type=["pdf"])
        candidate_name = st.text_input(
            "Candidate Name (optional)",
            value=(
                uploaded_pdf.name.rsplit(".", 1)[0]
                if uploaded_pdf is not None
                else st.session_state.sample_candidate_name
            ),
        )
        pasted_resume = st.text_area(
            "Or Paste Resume Text",
            value=st.session_state.sample_resume_text,
            height=220,
            placeholder="Paste resume text here if not uploading a PDF...",
        )

    with right:
        st.subheader("2. Job Description")
        jd_input = st.text_area(
            "Enter Job Description / Requirements",
            value=st.session_state.sample_jd_text,
            height=305,
            placeholder="Paste the job requirements, required skills, and role responsibilities...",
        )

    if st.button("🚀 Analyze Resume", type="primary", use_container_width=True):
        if not jd_input.strip():
            st.error("Please enter a Job Description before analyzing.")
        elif uploaded_pdf is None and not pasted_resume.strip():
            st.error("Please upload a PDF resume or paste resume text (or click Load Sample).")
        else:
            try:
                with st.spinner("Running hybrid evidence + LLM semantic screening..."):
                    res = run_single_analysis(
                        candidate_name=candidate_name.strip() or "Candidate",
                        jd_text=jd_input,
                        pdf_bytes=uploaded_pdf.getvalue() if uploaded_pdf else None,
                        pdf_filename=uploaded_pdf.name if uploaded_pdf else None,
                        resume_text=pasted_resume,
                    )
                st.session_state.latest_screening_context = res

                st.divider()
                render_llm_mode_badge(
                    res.get("llm_mode", "Fallback Mode"),
                    res.get("llm_model_name", "hybrid_evidence_v2"),
                    res.get("prompt_version", ""),
                )
                show_skill_drift_banner(
                    res.get("skill_drift_detected", False),
                    res.get("unrecognized_jd_skills", []),
                )
                if res.get("keyword_stuffing_flag"):
                    st.warning(f"🚩 **Keyword-Stuffing Warning**: {res.get('stuffing_reason')}")

                st.subheader(f"Screening Result: {res['candidate_name']}")

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Overall Match", f"{res['match_percentage']}%", f"v3 LLM: {res['llm_semantic_v3']}%")
                m2.metric("Evidence Score", f"{res['evidence_score']}%")
                m3.metric("Adjacent Skill Score", f"{res['adjacent_skill_score']}%")
                m4.metric("Onboarding Ramp-Up", res["onboarding_ramp_up"])
                m5.metric("Predicted Role", res["predicted_category"], f"{res['category_confidence']}% conf.")

                st.progress(min(1.0, max(0.0, res["match_percentage"] / 100.0)))

                st.markdown("#### 🧠 Candidate Fit Summary")
                st.info(res.get("candidate_fit_summary", ""))

                r1, r2 = st.columns(2)
                with r1:
                    st.markdown("#### 🔍 Evidence-Backed Verification")
                    st.write(res.get("evidence_reasoning", ""))
                with r2:
                    st.markdown("#### 🔗 Transferable / Adjacent Skills Reasoning")
                    st.write(res.get("adjacent_skills_reasoning", ""))

                q_col, tip_col = st.columns(2)
                with q_col:
                    st.markdown("#### 💬 2 Targeted Interview Questions")
                    for idx, q in enumerate(res.get("interview_questions", []), start=1):
                        st.markdown(f"**{idx}.** {q}")
                with tip_col:
                    st.markdown("#### 📝 Resume Improvement Suggestions")
                    for tip in res.get("resume_improvement_suggestions", []):
                        st.markdown(f"- {tip}")

                st.divider()
                s1, s2, s3 = st.columns(3)
                with s1:
                    st.markdown("#### ✅ Matched Skills")
                    render_skill_pills(res["matched_skills"], "pill-matched", "No overlapping skills found.")
                    st.markdown("##### Project-Proven Skills")
                    render_skill_pills(res.get("proven_skills", []), "pill-matched", "None proven in projects.")
                with s2:
                    st.markdown("#### ⚠️ Missing Skills")
                    render_skill_pills(res["missing_skills"], "pill-missing", "Zero missing skills from JD!")
                    st.markdown("##### Transferable / Adjacent Credit")
                    render_skill_pills(res.get("transferable_skills", []), "pill-transfer", "No adjacent matches needed.")
                with s3:
                    st.markdown("#### 💡 Listed-Only & All Skills")
                    render_skill_pills(res.get("listed_only_skills", []), "pill-extra", "All matched skills had project evidence!")
                    st.markdown("##### Full Resume Skills")
                    render_skill_pills(res["resume_skills"], "pill-extra", "No taxonomy skills detected.")
            except Exception as exc:
                st.error(f"Analysis error: {exc}")


# --- Page 3: Candidate Ranking Dashboard ---
elif page == "🏆 Candidate Ranking":
    st.title("🏆 Batch Candidate Ranking Dashboard (Up to 10 PDFs)")

    if "ranking_jd" not in st.session_state:
        st.session_state.ranking_jd = ""
    if "use_sample_pdfs" not in st.session_state:
        st.session_state.use_sample_pdfs = False

    if st.button("🧪 Load 10 Sample Resumes & Sample JD"):
        sample_paths = ensure_10_sample_pdfs()
        _, _, sample_jd = load_sample_texts()
        st.session_state.ranking_jd = sample_jd
        st.session_state.use_sample_pdfs = True
        st.toast(f"Loaded {len(sample_paths)} diverse sample PDF resumes + Sample JD!")

    uploaded_files = st.file_uploader(
        "Upload up to 10 Resume PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        st.session_state.use_sample_pdfs = False
        if len(uploaded_files) > MAX_BATCH_RESUMES:
            st.error(
                f"You selected {len(uploaded_files)} files. Maximum {MAX_BATCH_RESUMES} PDFs are allowed per batch."
            )

    ranking_jd = st.text_area(
        "Target Job Description",
        value=st.session_state.ranking_jd,
        height=180,
        placeholder="Enter job requirements to rank up to 10 candidates against...",
    )

    if st.button("📊 Rank Candidates", type="primary", use_container_width=True):
        pdf_items: List[tuple[str, bytes]] = []
        if uploaded_files:
            pdf_items = [(f.name, f.getvalue()) for f in uploaded_files]
        elif st.session_state.use_sample_pdfs:
            sample_paths = ensure_10_sample_pdfs()
            pdf_items = [(p.name, p.read_bytes()) for p in sample_paths[:MAX_BATCH_RESUMES]]

        if not ranking_jd.strip():
            st.error("Please enter a Target Job Description.")
        elif not pdf_items:
            st.error("Please upload 1 to 10 PDF resumes or click 'Load 10 Sample Resumes & Sample JD'.")
        elif len(pdf_items) > MAX_BATCH_RESUMES:
            st.error(f"Maximum {MAX_BATCH_RESUMES} PDF resumes allowed per batch.")
        else:
            try:
                with st.spinner(f"Processing {len(pdf_items)} resumes via batch ranking + LLM/Fallback..."):
                    batch_res = run_batch_ranking(pdf_items, ranking_jd)
                st.session_state.latest_screening_context = batch_res

                render_llm_mode_badge(
                    batch_res.get("llm_mode", "Fallback Mode"),
                    batch_res.get("llm_model_name", "hybrid_evidence_v2"),
                    batch_res.get("prompt_version", ""),
                )
                show_skill_drift_banner(
                    batch_res.get("skill_drift_detected", False),
                    batch_res.get("unrecognized_jd_skills", []),
                )

                if batch_res.get("failed_files"):
                    failed_msgs = "; ".join(
                        f"{item['filename']} ({item['error']})" for item in batch_res["failed_files"]
                    )
                    st.warning(f"Skipped {batch_res['failed_count']} unreadable/empty PDF(s): {failed_msgs}")

                ranked = batch_res.get("ranked_candidates", [])
                if not ranked:
                    st.error("No valid PDF resumes could be processed in this batch.")
                else:
                    leaderboard_rows = [
                        {
                            "Rank": r["rank"],
                            "Candidate Name": r["candidate_name"],
                            "Overall Match %": r["match_percentage"],
                            "Evidence Score": r["evidence_score"],
                            "Adjacent Skill Score": r["adjacent_skill_score"],
                            "Ramp-Up": r["onboarding_ramp_up"],
                            "Keyword-Stuffing Flag": "⚠️ Flagged" if r["keyword_stuffing_flag"] else "✅ Clean",
                            "Matched Skills": ", ".join(r["matched_skills"]) or "None",
                            "Missing Skills": ", ".join(r["missing_skills"]) or "None",
                            "Top Interview Question": r["top_interview_question"],
                        }
                        for r in ranked
                    ]
                    display_df = pd.DataFrame(leaderboard_rows)

                    st.subheader(
                        f"Recruiter Leaderboard ({batch_res['processed_count']}/{batch_res['total_uploaded']} Processed)"
                    )
                    st.dataframe(display_df, use_container_width=True, hide_index=True)

                    chart_df = pd.DataFrame(
                        {
                            "llm_semantic_v3": [r["llm_semantic_v3"] for r in ranked],
                            "hybrid_evidence_v2": [r["hybrid_evidence_v2"] for r in ranked],
                            "baseline_tfidf_v1": [r["baseline_tfidf_v1"] for r in ranked],
                        },
                        index=[r["candidate_name"] for r in ranked],
                    )
                    st.markdown("#### Model Score Comparison (`llm_semantic_v3` vs `hybrid_evidence_v2` vs `baseline_tfidf_v1`)")
                    st.bar_chart(chart_df)

                    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Leaderboard CSV",
                        data=csv_bytes,
                        file_name="candidate_leaderboard.csv",
                        mime="text/csv",
                    )

                    st.subheader("Detailed Candidate Cards (with LLM Fit Summary & Tips)")
                    for row in ranked:
                        flag_label = " | 🚩 Stuffing Flagged" if row["keyword_stuffing_flag"] else ""
                        with st.expander(
                            f"#{row['rank']} — {row['candidate_name']} | Match: {row['match_percentage']}% "
                            f"(Evidence: {row['evidence_score']}%, Ramp-Up: {row['onboarding_ramp_up']}){flag_label}"
                        ):
                            st.caption(
                                f"baseline_tfidf_v1: **{row['baseline_tfidf_v1']}%** | "
                                f"hybrid_evidence_v2: **{row['hybrid_evidence_v2']}%** | "
                                f"llm_semantic_v3: **{row['llm_semantic_v3']}%** | "
                                f"Mode: **{row['llm_mode']}** (`{row['llm_model_name']}`)"
                            )
                            st.info(f"🧠 **Fit Summary:** {row.get('candidate_fit_summary', '')}")
                            st.write(f"**Evidence Check:** {row.get('evidence_reasoning', '')}")
                            st.write(f"**Adjacent Skills:** {row.get('adjacent_skills_reasoning', '')}")

                            qc1, qc2 = st.columns(2)
                            with qc1:
                                st.markdown("**Targeted Interview Questions:**")
                                for idx, q in enumerate(row.get("interview_questions", []), start=1):
                                    st.markdown(f"{idx}. {q}")
                            with qc2:
                                st.markdown("**Resume Improvement Suggestions:**")
                                for tip in row.get("resume_improvement_suggestions", []):
                                    st.markdown(f"- {tip}")

                            if row["keyword_stuffing_flag"]:
                                st.warning(f"Keyword-Stuffing Reason: {row['stuffing_reason']}")
                            c1, c2, c3 = st.columns(3)
                            with c1:
                                st.markdown("**Proven in Projects:**")
                                render_skill_pills(row.get("proven_skills", []), "pill-matched", "None")
                                st.markdown("**Listed-Only Skills:**")
                                render_skill_pills(row.get("listed_only_skills", []), "pill-extra", "None")
                            with c2:
                                st.markdown("**Missing Skills:**")
                                render_skill_pills(row["missing_skills"], "pill-missing", "None")
                            with c3:
                                st.markdown("**Transferable (Partial Credit):**")
                                render_skill_pills(row.get("transferable_skills", []), "pill-transfer", "None")
            except Exception as exc:
                st.error(f"Batch ranking failed: {exc}")


# --- Page 4: MLOps & Monitoring ---
elif page == "📊 MLOps & Monitoring":
    st.title("📊 MLOps & LLMOps Evaluation Dashboard")

    col_retrain, _ = st.columns([1, 3])
    with col_retrain:
        if st.button("🔄 Train / Retrain Classifier (MLflow + Joblib)", type="primary"):
            with st.spinner("Training classifier and logging run to MLflow..."):
                new_metrics = train_and_log_model()
            st.success(f"Model trained! Accuracy: {new_metrics['accuracy']:.2%}")

    metrics_data = {}
    if METRICS_PATH.exists():
        metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    st.subheader("Trained Role Classifier Evaluation")
    if metrics_data:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics_data.get('accuracy', 0) * 100:.1f}%")
        c2.metric("Precision (Weighted)", f"{metrics_data.get('precision_weighted', 0) * 100:.1f}%")
        c3.metric("Recall (Weighted)", f"{metrics_data.get('recall_weighted', 0) * 100:.1f}%")
        c4.metric("F1 Score", f"{metrics_data.get('f1_weighted', 0) * 100:.1f}%")
        st.caption(
            f"Dataset: `{metrics_data.get('dataset_path')}` | "
            f"Samples: {metrics_data.get('num_samples')} | "
            f"MLflow Run ID: `{metrics_data.get('mlflow_run_id', 'N/A')}`"
        )
    else:
        st.warning("No trained model metrics found yet. Click 'Train / Retrain Classifier' above.")

    st.divider()
    st.subheader("LLMOps Telemetry & Model Comparison (`baseline_tfidf_v1` vs `llm_semantic_v3`)")
    mon = get_monitoring_summary()

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Screened", mon["total_predictions"])
    m2.metric("Avg baseline_tfidf_v1", f"{mon['avg_baseline_tfidf_v1']}%")
    m3.metric("Avg llm_semantic_v3", f"{mon['avg_llm_semantic_v3']}%")
    m4.metric("LLM Success / Fallback", f"{mon['llm_success_count']} / {mon['llm_fallback_count']}")
    m5.metric("Avg LLM Latency", f"{mon['avg_llm_latency_ms']} ms")
    m6.metric("Stuffing Flagged", mon["stuffing_flagged_count"])

    if mon["drift_events_count"] > 0 and mon["drift_skills_seen"]:
        st.warning(
            f"🚨 **Skill Drift Detected ({mon['drift_events_count']} events)**: "
            f"New JD skills outside taxonomy observed: **{', '.join(mon['drift_skills_seen'].keys())}**"
        )
        drift_df = pd.DataFrame(
            [{"New JD Skill": k, "Seen Count": v} for k, v in mon["drift_skills_seen"].items()]
        )
        st.dataframe(drift_df, use_container_width=True, hide_index=True)
    else:
        st.success("✅ No Skill Drift Detected across logged Job Descriptions yet.")

    if mon["recent_predictions"]:
        recent_df = pd.DataFrame(mon["recent_predictions"])
        comp_cols = [
            c for c in ("baseline_tfidf_v1", "hybrid_evidence_v2", "llm_semantic_v3") if c in recent_df.columns
        ]
        if comp_cols and "candidate_name" in recent_df.columns:
            st.markdown("#### `baseline_tfidf_v1` vs `llm_semantic_v3` Comparison Chart")
            st.bar_chart(recent_df.set_index("candidate_name")[["baseline_tfidf_v1", "llm_semantic_v3"]])

            compare_table_cols = [
                c for c in (
                    "candidate_name",
                    "baseline_tfidf_v1",
                    "hybrid_evidence_v2",
                    "llm_semantic_v3",
                    "llm_model_name",
                    "prompt_version",
                    "llm_latency_ms",
                    "llm_status",
                    "keyword_stuffing_flag",
                )
                if c in recent_df.columns
            ]
            st.markdown("#### LLMOps Evaluation Comparison Table")
            st.dataframe(recent_df[compare_table_cols], use_container_width=True, hide_index=True)

        st.markdown("#### Full Live Prediction Log (`logs/predictions.jsonl`)")
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        st.info("Screen a resume on the Analyze or Ranking tab to populate live MLOps & LLMOps logs.")

    st.divider()
    st.subheader("💬 AI Chatbot Telemetry (`logs/chat_logs.jsonl`)")
    chat_mon = mon.get("chat_monitoring", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Chat Queries", chat_mon.get("total_chats", 0))
    c2.metric("Gemini / OpenAI Replies", chat_mon.get("gemini_chats_count", 0))
    c3.metric("Fallback Replies", chat_mon.get("fallback_chats_count", 0))
    c4.metric("Avg Chat Latency", f"{chat_mon.get('avg_chat_latency_ms', 0.0)} ms")
    if chat_mon.get("recent_chats"):
        st.dataframe(pd.DataFrame(chat_mon["recent_chats"]), use_container_width=True, hide_index=True)


# --- Page 5: AI Help & Support Chatbot ---
elif page == "💬 AI Help & Support":
    st.title("💬 AI Help & Support Chatbot")
    st.caption("Project-aware assistant backed by Gemini (`gemini-2.5-flash` / `3.5-flash-lite`) with automatic FAQ Fallback.")

    ctx = st.session_state.latest_screening_context
    top_left, top_right = st.columns([3, 1])
    with top_left:
        if ctx is None:
            st.info("💡 Tip: Analyze a resume or run 10-Resume Batch Ranking first so I can also answer questions about your live results!")
        elif "ranked_candidates" in ctx:
            st.success(f"📌 Context Attached: Latest Batch Ranking ({ctx.get('processed_count', 0)} candidates)")
        else:
            st.success(f"📌 Context Attached: {ctx.get('candidate_name', 'Candidate')} ({ctx.get('match_percentage', 0)}%)")
    with top_right:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    st.markdown("#### Quick Starter Questions")
    starter_prompts = [
        "How does Evidence-Backed Scoring work?",
        "How to rank 10 resumes at once?",
        "Explain MLOps & Skill Drift in this project",
        "How can I improve my resume match score?",
    ]
    b1, b2 = st.columns(2)
    b3, b4 = st.columns(2)
    triggered_prompt = None
    if b1.button(starter_prompts[0], use_container_width=True):
        triggered_prompt = starter_prompts[0]
    if b2.button(starter_prompts[1], use_container_width=True):
        triggered_prompt = starter_prompts[1]
    if b3.button(starter_prompts[2], use_container_width=True):
        triggered_prompt = starter_prompts[2]
    if b4.button(starter_prompts[3], use_container_width=True):
        triggered_prompt = starter_prompts[3]

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.caption(msg["meta"])

    user_input = st.chat_input("Ask anything about Resume Screener features, MLOps, or your latest result...")
    active_query = triggered_prompt or user_input

    if active_query:
        st.session_state.chat_messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    chat_res = run_chat_query(
                        active_query,
                        st.session_state.chat_messages[:-1],
                        st.session_state.latest_screening_context,
                    )
                meta_line = (
                    f"Status: `{chat_res['chat_status']}` | Model: `{chat_res['llm_model_name']}` | "
                    f"Latency: `{chat_res['latency_ms']} ms`"
                )
                st.markdown(chat_res["reply"])
                st.caption(meta_line)
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": chat_res["reply"], "meta": meta_line}
                )
            except Exception as exc:
                st.error(f"Chat error: {exc}")
