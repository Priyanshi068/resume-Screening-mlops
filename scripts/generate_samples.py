"""Generate 10 diverse sample PDF resumes and a sample Job Description in data/samples/."""

from pathlib import Path
from typing import List

from fpdf import FPDF

from src.config import DATA_SAMPLES_DIR

SAMPLES = {
    "sample_mlops_resume.pdf": (
        "Aarav Sharma - Aspiring MLOps & ML Engineer\n"
        "Education: B.Tech CSE (3rd Year)\n"
        "Technical Skills:\n"
        "Python, Scikit-learn, Pandas, NumPy, NLP, TF-IDF, PyPDF2, FastAPI, Streamlit, MLflow, Joblib, Docker, Git, GitHub, SQL, Linux, Pytest.\n"
        "Projects:\n"
        "- Automated Resume Screening System: Built TF-IDF cosine similarity matcher using Python, Scikit-learn, Pandas, NumPy, and PyPDF2, logged experiments with MLflow, saved Joblib artifacts, and deployed FastAPI and Streamlit inside Docker with Git and pytest.\n"
        "- Student Performance Predictor: Trained supervised learning models and served predictions via REST API and SQL database.\n"
    ),
    "sample_datascience_resume.pdf": (
        "Priya Verma - Data Science Intern\n"
        "Education: B.Tech Computer Science\n"
        "Technical Skills:\n"
        "Python, Pandas, NumPy, Scikit-learn, NLP, NLTK, TF-IDF, TensorFlow, SQL, PostgreSQL, Matplotlib, Seaborn, Power BI, Git.\n"
        "Projects:\n"
        "- Customer Churn Prediction: Engineered features in Pandas and NumPy, trained Scikit-learn classifiers, and visualized metrics in Matplotlib.\n"
        "- News Topic Classification: Built NLP preprocessing and TF-IDF pipelines in Python stored in PostgreSQL.\n"
    ),
    "sample_webdev_resume.pdf": (
        "Rohan Mehta - Frontend & Full Stack Web Developer\n"
        "Education: B.Tech Information Technology\n"
        "Technical Skills:\n"
        "HTML5, CSS3, JavaScript, TypeScript, React, Next.js, Tailwind CSS, Node.js, Express, MongoDB, REST API, Git, GitHub.\n"
        "Projects:\n"
        "- E-commerce Storefront: Developed responsive React and Tailwind CSS frontend connected to Node.js and MongoDB REST APIs.\n"
        "- Portfolio Analytics UI: Built reusable TypeScript dashboard components managed with Git.\n"
    ),
    "sample_04_backend_python.pdf": (
        "Sneha Kulkarni - Python Backend & API Engineer\n"
        "Education: B.Tech CSE\n"
        "Technical Skills:\n"
        "Python, FastAPI, Flask, PostgreSQL, SQL, Docker, Git, Pytest, REST API, Linux, Redis.\n"
        "Projects:\n"
        "- Scalable Invoice API: Built FastAPI microservices with PostgreSQL, unit testing in pytest, and Docker containerization.\n"
        "- PDF Document Extractor: Automated invoice parsing with PyPDF2 and Python on Linux.\n"
    ),
    "sample_05_genai_nlp.pdf": (
        "Kabir Nair - NLP & GenAI Engineer\n"
        "Education: B.E. Artificial Intelligence\n"
        "Technical Skills:\n"
        "Python, PyTorch, NLP, NLTK, Scikit-learn, Pandas, FastAPI, MLflow, Docker, Git, HuggingFace, LangChain, RAG.\n"
        "Projects:\n"
        "- Domain Q&A Assistant: Built RAG retrieval pipelines with PyTorch, LangChain, and FastAPI tracked with MLflow and Docker.\n"
        "- Resume Classifier: Implemented NLP tokenization and TF-IDF feature extraction in Python.\n"
    ),
    "sample_06_data_engineer.pdf": (
        "Ananya Iyer - Data & Analytics Engineer\n"
        "Education: B.Tech Data Science\n"
        "Technical Skills:\n"
        "Python, Pandas, NumPy, SQL, MySQL, Docker, Git, Airflow, Spark, AWS, Linux.\n"
        "Projects:\n"
        "- ETL Pipeline Orchestrator: Built Python and Pandas ETL jobs scheduled via Airflow feeding MySQL and AWS S3.\n"
        "- Log Processing Job: Containerized Spark analytics scripts in Docker on Linux.\n"
    ),
    "sample_07_devops_cloud.pdf": (
        "Vikram Singh - Cloud & DevOps Intern\n"
        "Education: B.Tech CSE\n"
        "Technical Skills:\n"
        "Docker, Kubernetes, AWS, Linux, Bash, CI/CD, GitHub Actions, Git, Python, Terraform, Grafana.\n"
        "Projects:\n"
        "- Zero-Downtime CI/CD: Automated Docker builds and Kubernetes deployments on AWS EC2 using GitHub Actions.\n"
        "- Server Health Monitor: Scripted Linux Bash and Python health probes feeding Grafana.\n"
    ),
    "sample_08_adjacent_ml.pdf": (
        "Meera Joshi - Transferable ML & Modeling Engineer\n"
        "Education: B.Tech Computer Engineering\n"
        "Technical Skills:\n"
        "Python, TensorFlow, XGBoost, Pandas, NumPy, PostgreSQL, Flask, Git, Streamlit, Pytest.\n"
        "Projects:\n"
        "- Fraud Detection Engine: Trained XGBoost and TensorFlow models on Pandas dataframes stored in PostgreSQL and exposed via Flask.\n"
        "- Interactive Metrics App: Built a Streamlit dashboard tested with pytest and Git.\n"
    ),
    "sample_09_keyword_stuffed.pdf": (
        "Rahul Kapoor - Software Applicant\n"
        "Summary:\n"
        "Python Python Python Python Scikit-learn Scikit-learn Scikit-learn Scikit-learn Docker Docker Docker Docker MLflow MLflow MLflow MLflow FastAPI FastAPI FastAPI FastAPI.\n"
        "Technical Skills:\n"
        "Python, Scikit-learn, Pandas, NumPy, NLP, TF-IDF, PyPDF2, FastAPI, Streamlit, MLflow, Joblib, Docker, Git, SQL, Testing, Kubernetes, AWS.\n"
        "Projects:\n"
        "- College Event Poster Design: Coordinated campus cultural festival schedule and spreadsheet attendance.\n"
        "- Presentation Club: Organized weekly student speaking sessions.\n"
    ),
    "sample_10_java_fresher.pdf": (
        "Ishaan Patel - Junior Java Backend Developer\n"
        "Education: B.Tech Information Technology\n"
        "Technical Skills:\n"
        "Java, Spring Boot, MySQL, SQL, REST API, Git, Docker, HTML, CSS, Problem Solving.\n"
        "Projects:\n"
        "- Library Management Backend: Built Spring Boot REST APIs backed by MySQL and packaged with Docker.\n"
        "- DSA Practice Tracker: Implemented Java data structures and algorithms solutions.\n"
    ),
}

SAMPLE_JD = (
    "Role: Junior MLOps & Python ML Engineer\n"
    "Responsibilities:\n"
    "- Build and deploy NLP and Machine Learning pipelines using Python, Scikit-learn, Pandas, and NumPy.\n"
    "- Extract text from PDFs with PyPDF2 and perform text preprocessing with NLTK.\n"
    "- Track experiments using MLflow and serialize trained models with Joblib.\n"
    "- Deploy REST APIs with FastAPI and build interactive dashboards with Streamlit.\n"
    "- Containerize applications using Docker and maintain code with Git and pytest.\n"
    "Required Skills: Python, Scikit-learn, Pandas, NumPy, NLP, TF-IDF, PyPDF2, FastAPI, "
    "Streamlit, MLflow, Joblib, Docker, Git, Testing, MySQL, PyTorch.\n"
)


def _write_pdf(target_path: Path, content: str) -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in content.splitlines():
        safe_line = line.replace("—", "-")
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 7, safe_line)
    pdf.output(str(target_path))


def ensure_10_sample_pdfs() -> List[Path]:
    """Ensure at least 10 diverse sample PDFs and sample_jd.txt exist in data/samples/."""
    DATA_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLES.items():
        target = DATA_SAMPLES_DIR / filename
        if not target.exists():
            _write_pdf(target, content)

    jd_path = DATA_SAMPLES_DIR / "sample_jd.txt"
    if not jd_path.exists():
        jd_path.write_text(SAMPLE_JD, encoding="utf-8")

    return sorted(DATA_SAMPLES_DIR.glob("*.pdf"))[:10]


def generate_all_samples() -> None:
    """Regenerate all 10 sample PDFs and sample_jd.txt."""
    DATA_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLES.items():
        _write_pdf(DATA_SAMPLES_DIR / filename, content)

    (DATA_SAMPLES_DIR / "sample_jd.txt").write_text(SAMPLE_JD, encoding="utf-8")
    print(f"Generated {len(SAMPLES)} sample PDFs and sample_jd.txt in {DATA_SAMPLES_DIR}")


if __name__ == "__main__":
    generate_all_samples()
