# Project Specification (`SPEC.md`)

**Project Name:** Resume Screening and Job Matching System  
**Target Persona:** 3rd-year CSE student, beginner-level individual MLOps training assignment.  
**Language Preference:** Code & docs clean English; explanations & walkthroughs in beginner-friendly Hinglish.

## 1. Problem Statement
Recruiters spend significant manual effort screening large numbers of resumes against job descriptions. This application automates resume parsing, skill extraction, job-matching score calculation, candidate ranking, and MLOps lifecycle tracking.

## 2. Website Features (Required)
- Professional Home Page (Blue & White theme, clean responsive navigation).
- Resume PDF upload option (single & multi-PDF ranking).
- Job Description (JD) input option.
- **Analyze Resume** button.
- Automatic skill extraction from resume and JD.
- Skill comparison: **Matched Skills** and **Missing Skills**.
- **Matching Percentage** generation.
- **Candidate Ranking & Result Dashboard** (for multiple resumes).
- **Sample Resume & Sample JD Testing** option (1-click demo).

## 3. Machine Learning Requirements
- Language: **Python**.
- Dataset: **Kaggle Resume Dataset** compatible schema (`Category`, `Resume` text), with a built-in starter dataset (`data/raw/resumes_sample.csv`) and drop-in support for Kaggle CSV (`UpdatedResumeDataSet.csv` / `Resume.csv`).
- NLP preprocessing (cleaning, tokenization, stopword removal, lemmatization/normalization).
- Skills extraction (curated multi-domain tech & soft skills taxonomy + alias normalization).
- **Scikit-learn TF-IDF + Cosine Similarity** for semantic/text matching score.
- **Basic Classification**: Resume job-category classifier (e.g., TF-IDF + LogisticRegression) trained & evaluated on the dataset.

## 4. MLOps Requirements
- Model training & evaluation script (`accuracy`, `precision`, `recall`, `f1`).
- **MLflow** experiment tracking (params, metrics, model artifacts).
- **Joblib** model serialization (`models/`).
- **FastAPI** REST API deployment (`/health`, `/analyze`, `/rank`, `/metrics`, `/sample`).
- Basic structured logging & prediction monitoring (`logs/predictions.jsonl` + dashboard view).
- **Git & GitHub** integration (`.gitignore`, clean commit history).
- **Docker** containerization (`Dockerfile`, `docker-compose.yml`).
- No paid APIs.

## 5. Harness & Deployment Notes
- Living `docs/` directory that never drifts out of sync with the code.
- Deployment readiness guide for **GoDaddy / BigRock custom domain + Cloudflare DNS + free/student hosting** (`docs/DEPLOYMENT_CLOUDFLARE.md`).
