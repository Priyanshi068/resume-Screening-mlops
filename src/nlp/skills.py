"""Curated skill taxonomy, alias normalization, evidence check, adjacency, and drift detection."""

import re
from typing import Dict, List, Tuple

# Canonical skill names mapped to common aliases/variations found in resumes
SKILL_ALIASES: Dict[str, List[str]] = {
    "Python": ["python", "py"],
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    "SQL": ["sql", "sqlite", "t-sql"],
    "MySQL": ["mysql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "NoSQL": ["nosql", "mongodb", "dynamodb", "cassandra", "redis"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "tailwind", "bootstrap"],
    "React": ["react", "reactjs", "react.js", "next.js", "nextjs"],
    "Node.js": ["node.js", "nodejs", "express", "expressjs"],
    "FastAPI": ["fastapi"],
    "Flask": ["flask"],
    "Django": ["django"],
    "Streamlit": ["streamlit"],
    "REST API": ["rest api", "restful", "rest apis", "api development"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "XGBoost": ["xgboost", "xgb"],
    "NLP": ["nlp", "natural language processing", "nltk", "spacy", "text mining"],
    "Machine Learning": ["machine learning", "ml", "predictive modeling", "supervised learning"],
    "Deep Learning": ["deep learning", "dl", "neural networks"],
    "TensorFlow": ["tensorflow", "tf", "keras"],
    "PyTorch": ["pytorch"],
    "TF-IDF": ["tf-idf", "tfidf"],
    "Data Visualization": ["matplotlib", "seaborn", "plotly", "power bi", "tableau", "data visualization"],
    "Data Analysis": ["data analysis", "eda", "exploratory data analysis", "excel"],
    "MLflow": ["mlflow"],
    "Docker": ["docker", "containerization", "docker compose"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Git": ["git", "github", "gitlab", "version control"],
    "CI/CD": ["ci/cd", "github actions", "jenkins"],
    "AWS": ["aws", "amazon web services", "ec2", "s3", "lambda"],
    "GCP": ["gcp", "google cloud", "bigquery"],
    "Azure": ["azure", "microsoft azure"],
    "Linux": ["linux", "ubuntu", "bash", "shell scripting"],
    "PyPDF2": ["pypdf2", "pdf parsing"],
    "Joblib": ["joblib", "pickle"],
    "Testing": ["pytest", "unit testing", "unittest", "integration testing"],
    "Agile": ["agile", "scrum", "jira"],
    "Communication": ["communication", "presentation", "teamwork", "leadership"],
    "Problem Solving": ["problem solving", "data structures", "algorithms", "dsa"],
}

# Related/transferable skills that earn partial credit when exact skill is missing
ADJACENT_SKILLS_MAP: Dict[str, List[str]] = {
    "PyTorch": ["TensorFlow"],
    "TensorFlow": ["PyTorch"],
    "Scikit-learn": ["XGBoost", "TensorFlow", "PyTorch"],
    "XGBoost": ["Scikit-learn", "TensorFlow"],
    "MySQL": ["PostgreSQL", "SQL"],
    "PostgreSQL": ["MySQL", "SQL"],
    "SQL": ["MySQL", "PostgreSQL"],
    "FastAPI": ["Flask", "Django", "REST API"],
    "Flask": ["FastAPI", "Django"],
    "Django": ["FastAPI", "Flask"],
    "AWS": ["GCP", "Azure"],
    "GCP": ["AWS", "Azure"],
    "Azure": ["AWS", "GCP"],
    "Docker": ["Kubernetes"],
    "Kubernetes": ["Docker"],
    "React": ["JavaScript", "TypeScript"],
}

# Known emerging or external technical terms used to flag taxonomy drift in incoming JDs
KNOWN_EMERGING_TECH = {
    "airflow", "apache spark", "spark", "kafka", "snowflake", "terraform",
    "kubeflow", "langchain", "langgraph", "llamaindex", "polars", "dvc",
    "ray", "grafana", "prometheus", "ansible", "dbt", "elasticsearch",
    "pinecone", "chromadb", "weaviate", "qdrant", "huggingface", "rag",
    "llm", "llms", "genai", "graphql", "rust", "golang", "go", "scala",
    "databricks", "mlops", "ray serve", "bentoml", "vllm",
}

_SECTION_SPLIT_RE = re.compile(
    r"(?im)^\s*(projects?|work experience|experience|internships?|employment|technical skills|skills|education|summary|objective|achievements?)\s*:?\s*$"
)
_ACTION_CONTEXT_RE = re.compile(
    r"\b(built|developed|implemented|deployed|designed|trained|created|engineered|optimized|automated|integrated|architected|managed)\b",
    re.IGNORECASE,
)


def _compile_pattern(term: str) -> re.Pattern:
    """Build a boundary-aware regex so 'java' does not match 'javascript'."""
    escaped = re.escape(term.lower())
    return re.compile(rf"(?<![a-z0-9+#]){escaped}(?![a-z0-9+#])")


_COMPILED_PATTERNS = {
    canonical: [_compile_pattern(alias) for alias in aliases]
    for canonical, aliases in SKILL_ALIASES.items()
}


def extract_skills(text: str) -> List[str]:
    """Extract canonical skills found in a resume or job description."""
    if not text:
        return []
    lowered = text.lower()
    found = [
        canonical
        for canonical, patterns in _COMPILED_PATTERNS.items()
        if any(pattern.search(lowered) for pattern in patterns)
    ]
    return sorted(found)


def count_skill_mentions(text: str) -> Dict[str, int]:
    """Count total occurrences of each canonical skill in text."""
    if not text:
        return {}
    lowered = text.lower()
    counts: Dict[str, int] = {}
    for canonical, patterns in _COMPILED_PATTERNS.items():
        total = sum(len(pattern.findall(lowered)) for pattern in patterns)
        if total > 0:
            counts[canonical] = total
    return counts


def _extract_experience_and_project_text(resume_text: str) -> Tuple[str, str]:
    """Split resume text into (projects_experience_text, skills_only_text)."""
    lines = resume_text.splitlines()
    current_bucket = "general"
    exp_lines: List[str] = []
    skill_lines: List[str] = []

    for line in lines:
        stripped = line.strip()
        lower_line = stripped.lower()

        header_match = _SECTION_SPLIT_RE.match(stripped)
        if header_match:
            header = header_match.group(1).lower()
            if any(k in header for k in ("project", "experience", "internship", "employment", "achievement")):
                current_bucket = "experience"
            elif "skill" in header:
                current_bucket = "skills"
            else:
                current_bucket = "general"
            continue

        # Handle inline headings like "Projects: Built ..." or "Technical Skills: Python, ..."
        if lower_line.startswith(("projects:", "project:", "experience:", "work experience:", "internship:")):
            current_bucket = "experience"
            exp_lines.append(stripped)
            continue
        if lower_line.startswith(("technical skills:", "skills:", "core skills:")):
            skill_lines.append(stripped)
            continue

        if current_bucket == "experience":
            exp_lines.append(stripped)
        elif current_bucket == "skills":
            skill_lines.append(stripped)
        elif _ACTION_CONTEXT_RE.search(stripped):
            exp_lines.append(stripped)

    return "\n".join(exp_lines), "\n".join(skill_lines)


def evaluate_skill_evidence(
    resume_text: str,
    matched_skills: List[str],
    jd_skills: List[str],
) -> Dict[str, object]:
    """Distinguish skills proven in Projects/Experience from skills only listed."""
    if not matched_skills:
        return {
            "proven_skills": [],
            "listed_only_skills": [],
            "evidence_score": 0.0,
        }

    exp_text, _ = _extract_experience_and_project_text(resume_text)
    proven_in_exp = set(extract_skills(exp_text))

    proven_skills = sorted(s for s in matched_skills if s in proven_in_exp)
    listed_only_skills = sorted(s for s in matched_skills if s not in proven_in_exp)

    total_jd = len(jd_skills) if jd_skills else len(matched_skills)
    weighted_hits = len(proven_skills) * 1.0 + len(listed_only_skills) * 0.5
    evidence_score = round(min(100.0, (weighted_hits / max(1, total_jd)) * 100.0), 2)

    return {
        "proven_skills": proven_skills,
        "listed_only_skills": listed_only_skills,
        "evidence_score": evidence_score,
    }


def evaluate_adjacent_skills(
    missing_skills: List[str],
    resume_skills: List[str],
    jd_skills: List[str],
) -> Dict[str, object]:
    """Award partial credit for transferable skills and estimate onboarding ramp-up."""
    resume_set = set(resume_skills)
    transferable_matches: List[str] = []

    for missing in missing_skills:
        neighbors = ADJACENT_SKILLS_MAP.get(missing, [])
        found_neighbor = next((n for n in neighbors if n in resume_set), None)
        if found_neighbor:
            transferable_matches.append(f"{missing} (via {found_neighbor})")

    if not missing_skills:
        adjacent_score = 100.0 if jd_skills else 0.0
    else:
        adjacent_score = round((len(transferable_matches) / len(missing_skills)) * 100.0, 2)

    total_jd = max(1, len(jd_skills))
    uncovered_gap = (len(missing_skills) - 0.5 * len(transferable_matches)) / total_jd
    if uncovered_gap <= 0.25:
        ramp_up = "Low"
    elif uncovered_gap <= 0.55:
        ramp_up = "Medium"
    else:
        ramp_up = "High"

    return {
        "transferable_skills": transferable_matches,
        "adjacent_skill_score": adjacent_score,
        "onboarding_ramp_up": ramp_up,
    }


def detect_keyword_stuffing(
    resume_text: str,
    proven_skills: List[str],
    listed_only_skills: List[str],
) -> Dict[str, object]:
    """Detect keyword stuffing when skills are repeated without project context."""
    mentions = count_skill_mentions(resume_text)
    words = re.findall(r"[a-zA-Z0-9+#]+", resume_text.lower())
    total_words = len(words)
    unique_words = len(set(words))
    total_mentions = sum(mentions.values())

    exp_text, _ = _extract_experience_and_project_text(resume_text)
    exp_skills = set(extract_skills(exp_text))

    repeated_unproven = [
        skill for skill, count in mentions.items()
        if count >= 4 and skill not in exp_skills
    ]
    density = (total_mentions / total_words) if total_words else 0.0
    lexical_diversity = (unique_words / total_words) if total_words else 1.0

    flagged = False
    reasons: List[str] = []

    if repeated_unproven:
        flagged = True
        reasons.append(f"Repeated without project evidence: {', '.join(repeated_unproven[:3])}")
    if total_words >= 25 and density > 0.28 and len(listed_only_skills) > len(proven_skills):
        flagged = True
        reasons.append(f"High skill-keyword density ({density:.0%}) with low project backing")
    if total_words >= 30 and lexical_diversity < 0.42 and len(listed_only_skills) >= len(proven_skills):
        flagged = True
        reasons.append("Excessive word repetition")

    return {
        "keyword_stuffing_flag": flagged,
        "stuffing_reason": "; ".join(reasons) if reasons else "Clean",
    }


def detect_skill_drift(jd_text: str) -> Dict[str, object]:
    """Detect emerging or out-of-taxonomy skills in an incoming Job Description."""
    if not jd_text:
        return {"skill_drift_detected": False, "unrecognized_jd_skills": []}

    lowered = jd_text.lower()
    detected = []
    for term in sorted(KNOWN_EMERGING_TECH):
        pattern = _compile_pattern(term)
        if pattern.search(lowered):
            detected.append(term.title() if len(term) > 3 else term.upper())

    return {
        "skill_drift_detected": len(detected) > 0,
        "unrecognized_jd_skills": detected,
    }


def compare_skills(resume_text: str, jd_text: str) -> Dict[str, object]:
    """Compare resume skills against job description requirements with evidence & adjacency."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    matched = sorted(resume_set & jd_set)
    missing = sorted(jd_set - resume_set)
    extra = sorted(resume_set - jd_set)

    skill_ratio = (len(matched) / len(jd_set)) if jd_set else None
    evidence = evaluate_skill_evidence(resume_text, matched, jd_skills)
    adjacency = evaluate_adjacent_skills(missing, resume_skills, jd_skills)
    stuffing = detect_keyword_stuffing(
        resume_text,
        evidence["proven_skills"],
        evidence["listed_only_skills"],
    )
    drift = detect_skill_drift(jd_text)

    return {
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "skill_match_ratio": skill_ratio,
        **evidence,
        **adjacency,
        **stuffing,
        **drift,
    }
