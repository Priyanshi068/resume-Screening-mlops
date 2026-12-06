"""FastAPI endpoint integration tests using TestClient."""

from fastapi.testclient import TestClient
from fpdf import FPDF

from api.main import app
from scripts.generate_samples import ensure_10_sample_pdfs

client = TestClient(app)


def _pdf_bytes(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7, text)
    return bytes(pdf.output())


def test_health_and_sample_endpoints():
    home = client.get("/")
    assert home.status_code == 200
    assert "Resume Screening" in home.text

    fav = client.get("/favicon.ico")
    assert fav.status_code == 204

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    sample = client.get("/sample")
    assert sample.status_code == 200
    payload = sample.json()
    assert "resume_text" in payload and "job_description" in payload


def test_analyze_pdf_and_metrics_logging():
    pdf_data = _pdf_bytes("Python Developer skilled in FastAPI, Scikit-learn, Docker, MLflow.")
    resp = client.post(
        "/analyze",
        data={
            "job_description": "Need Python, FastAPI, Docker, SQL developer.",
            "candidate_name": "Test Candidate",
        },
        files={"file": ("test_resume.pdf", pdf_data, "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["candidate_name"] == "Test Candidate"
    assert "FastAPI" in body["matched_skills"]
    assert "SQL" in body["missing_skills"]

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["monitoring"]["total_predictions"] >= 1


def test_rank_multiple_pdfs():
    r1 = _pdf_bytes("Strong MLOps candidate with Python, MLflow, Docker, FastAPI.")
    r2 = _pdf_bytes("Web developer with HTML, CSS, JavaScript.")
    resp = client.post(
        "/rank",
        data={"job_description": "Hiring MLOps Engineer: Python, MLflow, Docker, FastAPI."},
        files=[
            ("files", ("web.pdf", r2, "application/pdf")),
            ("files", ("mlops.pdf", r1, "application/pdf")),
        ],
    )
    assert resp.status_code == 200
    ranked = resp.json()["ranked_candidates"]
    assert len(ranked) == 2
    assert ranked[0]["candidate_name"] == "mlops"
    assert ranked[0]["rank"] == 1


def test_rank_batch_resilient_and_10_samples():
    sample_paths = ensure_10_sample_pdfs()
    assert len(sample_paths) == 10

    good_1 = _pdf_bytes(
        "Technical Skills: Python, MLflow, Docker, FastAPI.\n"
        "Projects: Built an MLflow and FastAPI service in Docker using Python."
    )
    good_2 = _pdf_bytes(
        "Technical Skills: HTML, CSS, JavaScript.\n"
        "Projects: Built static portfolio site."
    )
    corrupt_pdf = b"not-a-valid-pdf"

    resp = client.post(
        "/rank-batch",
        data={"job_description": "Need Python, MLflow, Docker, FastAPI, LangChain."},
        files=[
            ("files", ("corrupt.pdf", corrupt_pdf, "application/pdf")),
            ("files", ("good_web.pdf", good_2, "application/pdf")),
            ("files", ("good_mlops.pdf", good_1, "application/pdf")),
        ],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_uploaded"] == 3
    assert body["processed_count"] == 2
    assert body["failed_count"] == 1
    assert body["failed_files"][0]["filename"] == "corrupt.pdf"
    assert body["skill_drift_detected"] is True
    assert "Langchain" in body["unrecognized_jd_skills"]
    assert body["ranked_candidates"][0]["candidate_name"] == "good_mlops"
    assert "top_interview_question" in body["ranked_candidates"][0]

    # Reject > 10 files cleanly
    too_many = [("files", (f"r{i}.pdf", good_1, "application/pdf")) for i in range(11)]
    over_limit = client.post(
        "/rank-batch",
        data={"job_description": "Need Python."},
        files=too_many,
    )
    assert over_limit.status_code == 400


def test_chat_endpoint_returns_reply_and_logs(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    resp = client.post(
        "/chat",
        json={
            "message": "How to rank 10 resumes at once?",
            "history": [],
            "screening_context": None,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["chat_status"] == "Fallback"
    assert "10" in body["reply"] or "Candidate Ranking" in body["reply"]

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["monitoring"]["chat_monitoring"]["total_chats"] >= 1
