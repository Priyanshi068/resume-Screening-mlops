"""Automated anti-staleness checks for Harness Engineering documentation."""

import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.main import app


def verify_harness() -> list[str]:
    """Return a list of doc-to-code drift errors (empty list means healthy)."""
    errors: list[str] = []

    agents_md = ROOT_DIR / "AGENTS.md"
    arch_md = ROOT_DIR / "docs" / "ARCHITECTURE.md"

    if not agents_md.exists():
        return ["Missing AGENTS.md"]
    if not arch_md.exists():
        return ["Missing docs/ARCHITECTURE.md"]

    agents_text = agents_md.read_text(encoding="utf-8")
    arch_text = arch_md.read_text(encoding="utf-8")

    # 1. Every markdown file in docs/ must be indexed in AGENTS.md
    for doc_file in sorted((ROOT_DIR / "docs").glob("*.md")):
        rel = f"docs/{doc_file.name}"
        if rel not in agents_text:
            errors.append(f"Undocumented doc file in AGENTS.md: {rel}")

    # 2. Every FastAPI route documented in docs/ARCHITECTURE.md must exist on api.main.app
    documented_routes = set(re.findall(r"\|\s*`(/[a-zA-Z0-9_-]+)`\s*\|", arch_text))
    live_routes = {route.path for route in app.routes}
    for route in sorted(documented_routes):
        if route not in live_routes:
            errors.append(f"Documented route missing from FastAPI app: {route}")

    # 3. Core project files must exist
    required_files = [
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
        "scripts/generate_samples.py",
        "scripts/verify_harness.py",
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
    for rel_path in required_files:
        if not (ROOT_DIR / rel_path).exists():
            errors.append(f"Missing required project file: {rel_path}")

    return errors


if __name__ == "__main__":
    issues = verify_harness()
    if issues:
        for issue in issues:
            print(f"FAIL: {issue}")
        sys.exit(1)
    print("OK: All Harness Docs are synchronized with the codebase.")
