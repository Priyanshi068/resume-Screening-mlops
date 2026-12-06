"""Harness Engineering guardrail tests to ensure living docs never drift from code."""

from pathlib import Path

from scripts.verify_harness import verify_harness

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_required_harness_docs_exist():
    required_docs = [
        "AGENTS.md",
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "requirements-local.txt",
        "vercel.json",
        ".vercelignore",
        "Dockerfile",
        "docker-compose.yml",
        ".env.example",
        ".streamlit/config.toml",
        "docs/HARNESS.md",
        "docs/PROMPTS.md",
        "docs/SPEC.md",
        "docs/DECISIONS.md",
        "docs/ARCHITECTURE.md",
        "docs/PLAN.md",
        "docs/TODO.md",
        "docs/RUNBOOK.md",
        "docs/DEPLOYMENT_CLOUDFLARE.md",
    ]
    for rel_path in required_docs:
        assert (ROOT_DIR / rel_path).exists(), f"Missing harness artifact: {rel_path}"


def test_core_modules_referenced_in_architecture_exist():
    expected_paths = [
        "src/config.py",
        "src/llm/analyzer.py",
        "src/llm/chatbot.py",
        "src/pdf/extractor.py",
        "src/nlp/preprocess.py",
        "src/nlp/skills.py",
        "src/ml/dataset.py",
        "src/ml/matcher.py",
        "src/ml/train.py",
        "src/monitoring/logger.py",
        "api/schemas.py",
        "api/web_ui.py",
        "api/main.py",
        "app/streamlit_app.py",
        "data/raw/resumes_sample.csv",
    ]
    for rel_path in expected_paths:
        assert (ROOT_DIR / rel_path).exists(), f"Missing architecture module: {rel_path}"


def test_harness_anti_staleness_checks_pass():
    errors = verify_harness()
    assert errors == [], f"Harness drift detected: {errors}"
