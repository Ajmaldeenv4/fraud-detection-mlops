"""Tests for model loading and inference with a real MLflow registry."""

import shutil
import uuid

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from src.features.engineer import engineer_features
from src.registry.promote import promote_if_better
from src.serving import predict as predict_module
from src.serving.predict import FraudPredictor


class RecordingModel:
    """Stands in for a trained model and keeps the features it was given."""

    def __init__(self):
        self.seen = []

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.seen.append(df)
        return np.array([[0.75, 0.25]])


def promote_small_model(pr_auc: float = 0.9, decision_threshold: float | None = None) -> bool:
    """Log a model whose probabilities are strictly between 0 and 1 and try to promote it."""
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    with mlflow.start_run() as run:
        model = LogisticRegression().fit(X, [0, 0, 1, 1])
        mlflow.sklearn.log_model(model, name="model")
        mlflow.log_metric("val_pr_auc", pr_auc)
        if decision_threshold is not None:
            mlflow.log_metric("decision_threshold", decision_threshold)
    return promote_if_better(run.info.run_id)


class TestInference:
    def test_streamed_features_match_training_features(self, sample_raw_data):
        """One-at-a-time serving must build the features the model was trained on."""
        raw = sample_raw_data.drop(columns=["Class"])
        batch = engineer_features(raw).head(20)

        predictor = FraudPredictor()
        predictor.model = RecordingModel()
        for row in raw.head(20).to_dict("records"):
            predictor.predict(row)

        streamed = pd.concat(predictor.model.seen, ignore_index=True)
        pd.testing.assert_frame_equal(streamed, batch.reset_index(drop=True), check_exact=False)

    def test_decision_uses_configured_threshold(self):
        predictor = FraudPredictor()
        predictor.model = RecordingModel()
        predictor.threshold = 0.2

        result = predictor.predict({"Time": 0.0, "Amount": 10.0})

        assert result["decision"] == "block"
        assert result["fraud_probability"] == pytest.approx(0.25)

    def test_each_prediction_gets_its_own_id(self):
        predictor = FraudPredictor()
        predictor.model = RecordingModel()

        ids = [predictor.predict({"Time": 0.0, "Amount": 10.0})["prediction_id"] for _ in range(3)]

        assert len(set(ids)) == 3
        assert all(uuid.UUID(i).version == 4 for i in ids)

    def test_log_records_prediction_id_and_model_version(self, feedback_paths):
        predictor = FraudPredictor()
        predictor.model = RecordingModel()
        predictor.model_version = "Production (v3)"
        features = {"Time": 0.0, "Amount": 10.0}

        result = predictor.predict(features)
        predictor.log_prediction(features, result)

        log = pd.read_csv(feedback_paths[0])
        assert log["prediction_id"].tolist() == [result["prediction_id"]]
        assert log["model_version"].tolist() == ["Production (v3)"]


class TestLoadModel:
    def test_loads_champion_with_probabilities(self, mlflow_store):
        promote_small_model()

        predictor = FraudPredictor()
        predictor.load_model()

        assert predictor.model_version == "champion (v1)"
        probability = predictor.model.predict_proba(pd.DataFrame({"x": [1.5]}))[0, 1]
        assert 0.0 < probability < 1.0

    def test_loads_after_store_moves_to_another_location(self, mlflow_store, tmp_path, monkeypatch):
        """Train on the host, serve in a container: recorded paths no longer exist."""
        promote_small_model()

        moved = tmp_path / "mounted" / "mlruns"
        shutil.copytree(mlflow_store, moved)
        shutil.rmtree(mlflow_store / "models")  # the open database can't be moved on Windows
        monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(moved))

        predictor = FraudPredictor()
        predictor.load_model()

        assert predictor.model is not None

    def test_serves_champion_not_newer_challenger(self, mlflow_store):
        promote_small_model(0.9)
        assert promote_small_model(0.5) is False

        predictor = FraudPredictor()
        predictor.load_model()

        assert predictor.model_version == "champion (v1)"

    def test_refuses_model_that_failed_promotion(self, mlflow_store):
        """A challenger lost its promotion check and must never serve traffic."""
        promote_small_model(0.9)
        promote_small_model(0.5)
        MlflowClient().delete_registered_model_alias("fraud-detector", "champion")

        predictor = FraudPredictor()
        with pytest.raises(RuntimeError, match="No version has the 'champion' alias"):
            predictor.load_model()

        assert predictor.model is None

    def test_reports_empty_registry(self, mlflow_store):
        with pytest.raises(RuntimeError, match="No version has the 'champion' alias"):
            FraudPredictor().load_model()

    def test_remote_store_loads_through_the_registry(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow-service:5000")

        class Version:
            name = "fraud-detector"
            version = "7"
            source = "models:/m-abc"

        assert predict_module._resolve_model_uri(Version()) == "models:/fraud-detector/7"


class TestDecisionThreshold:
    def test_falls_back_to_config_when_run_has_no_threshold(self, mlflow_store):
        """Models trained before per-model thresholds, such as Production v1."""
        promote_small_model()

        predictor = FraudPredictor()
        predictor.load_model()

        assert predictor.threshold == predict_module.load_serving_config()["decision_threshold"]
        assert predictor.threshold_source == "config"

    def test_serves_threshold_logged_to_the_models_run(self, mlflow_store):
        promote_small_model(decision_threshold=0.12)

        predictor = FraudPredictor()
        predictor.load_model()
        assert predictor.threshold == pytest.approx(0.12)
        assert predictor.threshold_source == "model"

        # A probability of 0.25 is allowed at the config's 0.5 but blocked at 0.12.
        predictor.model = RecordingModel()
        assert predictor.predict({"Time": 0.0, "Amount": 10.0})["decision"] == "block"

    def test_reload_drops_the_previous_models_threshold(self, mlflow_store):
        promote_small_model(pr_auc=0.9, decision_threshold=0.12)
        predictor = FraudPredictor()
        predictor.load_model()

        promote_small_model(pr_auc=0.95)
        predictor.load_model()

        assert predictor.model_version == "champion (v2)"
        assert predictor.threshold_source == "config"
