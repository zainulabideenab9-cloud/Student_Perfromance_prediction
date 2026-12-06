import argparse
import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
import sklearn

from src.component.datatransformation import DEFAULT_DATA, MODEL_PATH, TARGET, validate_inputs
from src.component.model_trainer import fit_and_evaluate
from src.utils import save_model


def train_model(data_path: Path, output: Path) -> dict:
    source = data_path.read_bytes()
    data = validate_inputs(pd.read_csv(BytesIO(source)), training=True)
    if len(data) < 50 or data[TARGET].nunique() < 2:
        raise ValueError("Training requires at least 50 rows and more than one math score.")
    pipeline, report = fit_and_evaluate(data)
    report.update(
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        data_sha256=hashlib.sha256(source).hexdigest(),
        sklearn_version=sklearn.__version__,
    )
    save_model(output, {"schema_version": 1, "pipeline": pipeline, "report": report})
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the student math score model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    try:
        report = train_model(args.data, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
