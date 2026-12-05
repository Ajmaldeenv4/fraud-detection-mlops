"""Data ingestion module — loads the credit card fraud dataset."""

from pathlib import Path

import pandas as pd

from src.data import feedback

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_CSV = RAW_DATA_DIR / "creditcard.csv"

# Transaction fields the API receives, which are also the dataset's feature columns
RAW_FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def load_feedback_data() -> pd.DataFrame:
    """Return live transactions labelled through /feedback, in the raw dataset's columns.

    Rows the raw schema would reject (missing values, negative Time or Amount) are
    dropped, so one bad request can't stop a retrain.
    """
    labelled = feedback.load_labelled_predictions()
    if labelled.empty:
        return pd.DataFrame(columns=[*RAW_FEATURES, "Class"])

    rows = labelled.reindex(columns=[*RAW_FEATURES, "Class"])
    valid = rows.notna().all(axis=1) & (rows["Time"] >= 0) & (rows["Amount"] >= 0)
    if not valid.all():
        print(f"Skipping {int((~valid).sum())} labelled transactions with invalid values")
    return rows[valid].reset_index(drop=True)


def load_raw_data(path: Path | None = None, include_feedback: bool = True) -> pd.DataFrame:
    """Load the raw credit card fraud dataset from CSV.

    Args:
        path: Path to the CSV file. Defaults to data/raw/creditcard.csv.
        include_feedback: Append live transactions labelled through /feedback, so a
            retrain learns from them.

    Returns:
        DataFrame with raw transaction data.
    """
    csv_path = path or RAW_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Download it from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            f"and place creditcard.csv in {RAW_DATA_DIR}"
        )
    df = pd.read_csv(csv_path)

    if include_feedback:
        labelled = load_feedback_data()
        if not labelled.empty:
            print(
                f"Adding {len(labelled)} labelled live transactions "
                f"({int(labelled['Class'].sum())} fraud)"
            )
            df = pd.concat([df, labelled], ignore_index=True)
    return df


if __name__ == "__main__":
    df = load_raw_data()
    print(f"Loaded {len(df)} transactions")
    print(f"Fraud rate: {df['Class'].mean():.4%}")
    print(f"Columns: {list(df.columns)}")
