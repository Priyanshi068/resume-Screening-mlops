"""Dataset loader supporting both Kaggle Resume datasets and the built-in sample CSV."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import DATA_RAW_DIR, DEFAULT_SAMPLE_DATASET

KAGGLE_FILENAMES = (
    "UpdatedResumeDataSet.csv",
    "Resume.csv",
    "resumes_kaggle.csv",
)


def resolve_dataset_path(explicit_path: Path | None = None) -> Path:
    """Return user-supplied Kaggle dataset if present, otherwise the starter dataset."""
    if explicit_path is not None:
        return Path(explicit_path)

    for name in KAGGLE_FILENAMES:
        candidate = DATA_RAW_DIR / name
        if candidate.exists():
            return candidate

    return DEFAULT_SAMPLE_DATASET


def load_resume_dataset(dataset_path: Path | None = None) -> Tuple[pd.DataFrame, Path]:
    """Load and standardize a resume classification dataset.

    Supports columns ('Category', 'Resume') or Kaggle's ('Category', 'Resume_str').
    """
    path = resolve_dataset_path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)

    # Normalize common Kaggle column names into ('Category', 'Resume')
    rename_map = {}
    for col in df.columns:
        lowered = col.strip().lower()
        if lowered == "category":
            rename_map[col] = "Category"
        elif lowered in ("resume", "resume_str", "resume_text"):
            rename_map[col] = "Resume"
    df = df.rename(columns=rename_map)

    if "Category" not in df.columns or "Resume" not in df.columns:
        raise ValueError(
            f"Dataset {path} must contain 'Category' and 'Resume' (or 'Resume_str') columns."
        )

    df = df[["Category", "Resume"]].dropna().copy()
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Resume"] = df["Resume"].astype(str).str.strip()
    df = df[(df["Category"] != "") & (df["Resume"] != "")].reset_index(drop=True)
    return df, path
