import csv
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.component.datatransformation import FEATURES, MODEL_PATH, validate_inputs


MAX_CSV_ROWS = 10_000
MAX_CSV_BYTES = 1024 * 1024


def load_model(path: Path = MODEL_PATH) -> dict:
    # Only load the artifact built by the project's training command.
    bundle = joblib.load(path)
    if bundle["schema_version"] != 1 or bundle["report"]["sklearn_version"] != sklearn.__version__:
        raise ValueError("Model version mismatch. Retrain using the app's environment.")
    return bundle


def predict(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    validated = validate_inputs(frame)
    estimates = np.clip(bundle["pipeline"].predict(validated), 0, 100)
    typical_error = bundle["report"]["error_90"]
    return pd.DataFrame({
        "estimated math score": estimates.round(1),
        "lower reference": np.clip(estimates - typical_error, 0, 100).round(1),
        "upper reference": np.clip(estimates + typical_error, 0, 100).round(1),
    })


def score_csv(bundle: dict, content: bytes) -> pd.DataFrame:
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("Upload a CSV file under 1 MB.")
    try:
        reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or set(header) != set(FEATURES):
            raise ValueError(f"The CSV must contain exactly these columns: {', '.join(FEATURES)}.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Data row {len(rows) + 1} must contain {len(header)} fields.")
            if len(rows) == MAX_CSV_ROWS:
                raise ValueError(f"Upload at most {MAX_CSV_ROWS:,} rows at a time.")
            rows.append(row)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Upload a valid UTF-8 CSV file.") from exc
    results = predict(bundle, pd.DataFrame(rows, columns=header))
    results.insert(0, "data row", np.arange(1, len(results) + 1))
    return results
