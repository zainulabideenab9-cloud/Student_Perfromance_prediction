from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "notebook" / "data" / "StudentsPerformance.csv"
MODEL_PATH = ROOT / "artifacts" / "student_model.joblib"
SCORES = ["reading score", "writing score"]
PREP = "test preparation course"
PREP_OPTIONS = ("none", "completed")
FEATURES = [*SCORES, PREP]
TARGET = "math score"


def validate_inputs(frame: pd.DataFrame, *, training: bool = False) -> pd.DataFrame:
    score_columns = [*SCORES, TARGET] if training else SCORES
    columns = [*FEATURES, TARGET] if training else FEATURES
    missing = [name for name in columns if name not in frame]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Provide at least one data row.")

    cleaned = frame[columns].copy()
    for name in score_columns:
        scores = pd.to_numeric(cleaned[name], errors="coerce")
        allowed = np.isfinite(scores) & scores.between(0, 100)
        if not allowed.all():
            rows = ", ".join(map(str, (np.flatnonzero(~allowed.to_numpy()) + 1)[:5]))
            raise ValueError(f"{name} must be a number from 0 to 100. Check data rows {rows}.")
        cleaned[name] = scores

    prep = cleaned[PREP].astype("string").str.strip().str.lower()
    allowed = prep.isin(PREP_OPTIONS)
    if not allowed.all():
        rows = ", ".join(map(str, (np.flatnonzero(~allowed.to_numpy()) + 1)[:5]))
        raise ValueError(f"Test preparation must be 'none' or 'completed'. Check data rows {rows}.")
    cleaned[PREP] = prep
    return cleaned


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("scores", StandardScaler(), SCORES),
            ("prep", OneHotEncoder(categories=[list(PREP_OPTIONS)], drop="first"), [PREP]),
        ]
    )
