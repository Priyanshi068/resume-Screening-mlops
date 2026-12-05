"""Tests for PDF extraction, NLP preprocessing, and skill extraction."""

from fpdf import FPDF

from src.nlp.preprocess import clean_text, preprocess_text
from src.nlp.skills import compare_skills, detect_skill_drift, extract_skills
from src.pdf.extractor import extract_text_from_pdf


def _make_sample_pdf_bytes(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7, text)
    return bytes(pdf.output())


def test_pdf_extraction_from_bytes():
    raw_pdf = _make_sample_pdf_bytes("Python Developer skilled in FastAPI and Docker.")
    extracted = extract_text_from_pdf(raw_pdf)
    assert "Python Developer" in extracted
    assert "FastAPI" in extracted


def test_clean_and_preprocess_strips_urls_and_emails():
    raw = "Contact me at test@example.com or https://github.com/user for Python ML work!"
    cleaned = clean_text(raw)
    assert "example" not in cleaned
    assert "github" not in cleaned
    processed = preprocess_text(raw)
    assert "python" in processed


def test_skill_extraction_boundaries_and_aliases():
    text = "Experienced in JavaScript, React.js, sklearn, k8s, and C++."
    skills = extract_skills(text)
    assert "JavaScript" in skills
    assert "Java" not in skills  # Boundary guard: javascript must not trigger Java
    assert "React" in skills
    assert "Scikit-learn" in skills
    assert "Kubernetes" in skills
    assert "C++" in skills


def test_compare_skills_matched_and_missing():
    resume = "Skills: Python, Pandas, Scikit-learn, Git."
    jd = "Required: Python, Pandas, Docker, MLflow."
    comparison = compare_skills(resume, jd)
    assert comparison["matched_skills"] == ["Pandas", "Python"]
    assert comparison["missing_skills"] == ["Docker", "MLflow"]
    assert comparison["skill_match_ratio"] == 0.5


def test_evidence_adjacency_stuffing_and_skill_drift():
    proven_resume = (
        "Technical Skills:\nPython, TensorFlow, PostgreSQL\n"
        "Projects:\nBuilt a fraud model with Python and TensorFlow backed by PostgreSQL."
    )
    listed_only_resume = (
        "Technical Skills:\nPython, TensorFlow, PostgreSQL\n"
        "Projects:\nOrganized college cultural festival posters."
    )
    jd = "Required: Python, PyTorch, MySQL, LangChain, Kubeflow."

    proven_cmp = compare_skills(proven_resume, jd)
    listed_cmp = compare_skills(listed_only_resume, jd)

    assert proven_cmp["evidence_score"] > listed_cmp["evidence_score"]
    assert "Python" in proven_cmp["proven_skills"]
    assert "Python" in listed_cmp["listed_only_skills"]
    assert proven_cmp["adjacent_skill_score"] > 0
    assert any("PyTorch" in item for item in proven_cmp["transferable_skills"])
    assert any("MySQL" in item for item in proven_cmp["transferable_skills"])
    assert proven_cmp["onboarding_ramp_up"] in ("Low", "Medium", "High")

    stuffed_resume = (
        "Summary: Python Python Python Python Docker Docker Docker Docker MLflow MLflow MLflow MLflow.\n"
        "Technical Skills: Python, Docker, MLflow, FastAPI\n"
        "Projects:\nCoordinated campus cultural event."
    )
    stuffed_cmp = compare_skills(stuffed_resume, "Need Python, Docker, MLflow.")
    assert stuffed_cmp["keyword_stuffing_flag"] is True

    drift = detect_skill_drift(jd)
    assert drift["skill_drift_detected"] is True
    assert "Langchain" in drift["unrecognized_jd_skills"]
    assert "Kubeflow" in drift["unrecognized_jd_skills"]
