"""Shared test fixtures."""

import itertools
import shutil
import uuid

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def feedback_paths(tmp_path, monkeypatch):
    """Keep every test away from the real prediction log and labels."""
    from src.data import feedback

    root = tmp_path / "feedback"
    paths = (root / "recent.csv", root / "labels.csv")
    monkeypatch.setattr(feedback, "default_paths", lambda: paths)
    return paths


@pytest.fixture
def log_predictions():
    """Write served predictions, and optionally their labels, the way the API does."""
    from src.data import feedback

    counter = itertools.count()

    def log(probabilities, labels=None, model_version="Production (v1)", threshold=0.5):
        ids = []
        for i, probability in enumerate(probabilities):
            n = next(counter)
            prediction_id = str(uuid.uuid4())
            row = {
                "Time": float(n),
                **{f"V{j}": 0.1 * j for j in range(1, 29)},
                "Amount": 10.0 + n,
                "prediction_id": prediction_id,
                "fraud_probability": probability,
                "decision": "block" if probability >= threshold else "allow",
                "latency_ms": 1.0,
                "timestamp": (pd.Timestamp("2026-01-01") + pd.Timedelta(seconds=n)).isoformat(),
                "model_version": model_version,
            }
            feedback.append_prediction(row)
            if labels is not None and labels[i] is not None:
                feedback.append_label(prediction_id, bool(labels[i]))
            ids.append(prediction_id)
        return ids

    return log


@pytest.fixture
def sample_raw_data():
    """Create a small sample of raw credit card data."""
    np.random.seed(42)
    n = 200
    data = {
        "Time": np.random.uniform(0, 172800, n),
        "Amount": np.random.exponential(100, n),
        "Class": np.concatenate([np.zeros(195), np.ones(5)]).astype(int),
    }
    for i in range(1, 29):
        data[f"V{i}"] = np.random.randn(n)

    np.random.shuffle(data["Class"])
    return pd.DataFrame(data)


@pytest.fixture
def sample_features(sample_raw_data):
    """Create a sample with engineered features."""
    from src.features.engineer import engineer_features

    return engineer_features(sample_raw_data)


@pytest.fixture
def sample_split(sample_features):
    """Create train/val/test split from sample data."""
    from src.data.split import get_xy, stratified_split

    train, val, test = stratified_split(sample_features, test_size=0.2, val_size=0.2)
    X_train, y_train = get_xy(train)
    X_val, y_val = get_xy(val)
    X_test, y_test = get_xy(test)
    return X_train, y_train, X_val, y_val, X_test, y_test


@pytest.fixture(scope="session")
def _mlflow_db_template(tmp_path_factory):
    """Build the MLflow schema once; running its migrations for every test is slow."""
    import mlflow
    from mlflow.tracking import MlflowClient

    path = tmp_path_factory.mktemp("mlflow_template") / "mlflow.db"
    uri = f"sqlite:///{path.as_posix()}"
    MlflowClient(tracking_uri=uri).search_experiments()
    mlflow.set_tracking_uri(uri)
    return path


@pytest.fixture
def mlflow_store(tmp_path, monkeypatch, _mlflow_db_template):
    """Point tracking and the registry at an isolated local store."""
    from src.training.train import setup_mlflow

    root = tmp_path / "mlruns"
    root.mkdir()
    shutil.copy(_mlflow_db_template, root / "mlflow.db")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(root))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow()
    return root
