"""Prediction log and fraud labels: the files that close the loop from serving to training.

The API appends every prediction to the prediction log and every label sent to /feedback
to the labels file. Joining the two on prediction_id gives labelled live transactions,
which measure live accuracy and are added to the training data on the next retrain.
"""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABEL_COLUMNS = ["prediction_id", "is_fraud", "labelled_at"]
EMPTY_JOIN_COLUMNS = ["prediction_id", "fraud_probability", "decision", "Class"]


def default_paths() -> tuple[Path, Path]:
    """Return (prediction log, labels file) from configs/serving_config.yaml."""
    with open(PROJECT_ROOT / "configs" / "serving_config.yaml") as f:
        config = yaml.safe_load(f)
    return PROJECT_ROOT / config["predictions_log"], PROJECT_ROOT / config["labels_log"]


def _read_column(path: Path, column: str) -> pd.Series:
    """Read one column as strings, or nothing if the file or column doesn't exist."""
    if not path.exists() or column not in pd.read_csv(path, nrows=0).columns:
        return pd.Series(dtype=str)
    return pd.read_csv(path, usecols=[column], dtype={column: str})[column]


def append_prediction(row: dict, path: Path | None = None) -> None:
    """Append one served prediction to the log.

    Rows are written in the column order of the existing file. A log written before a
    column was added is rewritten once with the new column, leaving it blank on old rows.
    """
    path = path or default_paths()[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])

    if not path.exists():
        new.to_csv(path, index=False)
        return

    header = pd.read_csv(path, nrows=0).columns.tolist()
    if set(new.columns) <= set(header):
        new.reindex(columns=header).to_csv(path, mode="a", header=False, index=False)
        return

    existing = pd.read_csv(path)
    columns = header + [c for c in new.columns if c not in header]
    pd.concat([existing, new], ignore_index=True)[columns].to_csv(path, index=False)


def prediction_exists(prediction_id: str, path: Path | None = None) -> bool:
    path = path or default_paths()[0]
    return bool((_read_column(path, "prediction_id") == prediction_id).any())


def label_exists(prediction_id: str, path: Path | None = None) -> bool:
    path = path or default_paths()[1]
    return bool((_read_column(path, "prediction_id") == prediction_id).any())


def latest_model_version(path: Path | None = None) -> str | None:
    """Return the model version that served the most recent logged prediction."""
    path = path or default_paths()[0]
    versions = _read_column(path, "model_version")
    if versions.empty or pd.isna(versions.iloc[-1]):
        return None
    return versions.iloc[-1]


def append_label(prediction_id: str, is_fraud: bool, path: Path | None = None) -> None:
    """Append one fraud label. Callers check label_exists first to reject duplicates."""
    path = path or default_paths()[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [[prediction_id, int(is_fraud), pd.Timestamp.now().isoformat()]], columns=LABEL_COLUMNS
    )
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def load_labelled_predictions(
    predictions_path: Path | None = None, labels_path: Path | None = None
) -> pd.DataFrame:
    """Join labels to the predictions they describe.

    Returns the prediction log rows that have a label, oldest prediction first, with the
    label as a Class column (1 = fraud) like the training data. Labels whose prediction
    isn't in the log are dropped, and so is any second label for the same prediction.
    """
    default_predictions, default_labels = default_paths()
    predictions_path = predictions_path or default_predictions
    labels_path = labels_path or default_labels

    if not predictions_path.exists() or not labels_path.exists():
        return pd.DataFrame(columns=EMPTY_JOIN_COLUMNS)

    predictions = pd.read_csv(predictions_path, dtype={"prediction_id": str})
    if "prediction_id" not in predictions.columns:
        return pd.DataFrame(columns=EMPTY_JOIN_COLUMNS)

    labels = pd.read_csv(labels_path, dtype={"prediction_id": str})
    labels = labels.drop_duplicates("prediction_id", keep="first")
    labels = labels[["prediction_id", "is_fraud"]].rename(columns={"is_fraud": "Class"})

    predictions = predictions.dropna(subset=["prediction_id"])
    predictions = predictions.drop_duplicates("prediction_id", keep="first")
    joined = predictions.merge(labels, on="prediction_id", how="inner")
    joined["Class"] = joined["Class"].astype(int)

    if "timestamp" in joined.columns:
        joined = joined.sort_values("timestamp", kind="stable")
    return joined.reset_index(drop=True)
