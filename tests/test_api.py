"""Tests for the FastAPI prediction API."""

from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY


@pytest.fixture
def mock_predictor():
    """Create a mock predictor that returns a fixed prediction."""
    predictor = MagicMock()
    predictor.model = MagicMock()
    predictor.model_version = "test-v1"
    predictor.threshold = 0.17
    predictor.threshold_source = "model"
    predictor.predict.return_value = {
        "prediction_id": "3f2b9c1e-8a4d-4f6b-9c2e-1d5a7b8e9f00",
        "fraud_probability": 0.85,
        "decision": "block",
        "latency_ms": 5.0,
    }
    predictor.log_prediction = MagicMock()
    return predictor


@pytest.fixture
def client(mock_predictor):
    """Create a test client with mocked model."""
    from src.serving.app import app

    app.state.predictor = mock_predictor
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_version"] == "test-v1"

    def test_health_reports_threshold_in_use(self, client):
        data = client.get("/health").json()
        assert data["decision_threshold"] == 0.17
        assert data["threshold_source"] == "model"


class TestPredictEndpoint:
    def test_predict_returns_fraud_decision(self, client):
        payload = {
            "Time": 0.0,
            "Amount": 149.62,
            **{f"V{i}": 0.0 for i in range(1, 29)},
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert "fraud_probability" in data
        assert "decision" in data
        assert "latency_ms" in data
        assert data["decision"] in ["block", "allow"]
        assert data["prediction_id"] == "3f2b9c1e-8a4d-4f6b-9c2e-1d5a7b8e9f00"

    def test_predict_rejects_negative_amount(self, client):
        payload = {
            "Time": 0.0,
            "Amount": -10.0,
            **{f"V{i}": 0.0 for i in range(1, 29)},
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422  # Validation error

    def test_predict_requires_amount(self, client):
        payload = {"Time": 0.0}
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_no_model_returns_503(self, client, mock_predictor):
        mock_predictor.model = None
        response = client.post(
            "/predict",
            json={
                "Time": 0.0,
                "Amount": 100.0,
                **{f"V{i}": 0.0 for i in range(1, 29)},
            },
        )
        assert response.status_code == 503

    def test_predict_records_fraud_probability_metric(self, client):
        before = REGISTRY.get_sample_value("fraud_probability_distribution_sum") or 0.0

        response = client.post(
            "/predict",
            json={"Time": 0.0, "Amount": 1.0, **{f"V{i}": 0.0 for i in range(1, 29)}},
        )

        assert response.status_code == 200
        after = REGISTRY.get_sample_value("fraud_probability_distribution_sum")
        assert after - before == pytest.approx(0.85)


class TestReadyEndpoint:
    def test_ready_reports_threshold_in_use(self, client):
        assert client.get("/ready").json()["decision_threshold"] == 0.17

    def test_ready_with_model(self, client):
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["model_version"] == "test-v1"

    def test_not_ready_without_model(self, client, mock_predictor):
        mock_predictor.model = None
        assert client.get("/ready").status_code == 503
        # Liveness must stay green so the pod isn't restarted while waiting for a model.
        assert client.get("/health").status_code == 200


class TestFeedbackEndpoint:
    def test_label_is_recorded(self, client, log_predictions, feedback_paths):
        [prediction_id] = log_predictions([0.9])

        response = client.post("/feedback", json={"prediction_id": prediction_id, "is_fraud": True})

        assert response.status_code == 201
        assert response.json() == {"prediction_id": prediction_id, "is_fraud": True}
        labels = pd.read_csv(feedback_paths[1])
        assert labels["prediction_id"].tolist() == [prediction_id]
        assert labels["is_fraud"].tolist() == [1]

    def test_unknown_prediction_returns_404(self, client, log_predictions):
        log_predictions([0.9])

        response = client.post(
            "/feedback",
            json={"prediction_id": "00000000-0000-4000-8000-000000000000", "is_fraud": False},
        )

        assert response.status_code == 404

    def test_second_label_returns_409(self, client, log_predictions, feedback_paths):
        [prediction_id] = log_predictions([0.2])
        client.post("/feedback", json={"prediction_id": prediction_id, "is_fraud": False})

        response = client.post("/feedback", json={"prediction_id": prediction_id, "is_fraud": True})

        assert response.status_code == 409
        assert pd.read_csv(feedback_paths[1])["is_fraud"].tolist() == [0]

    def test_label_must_be_a_boolean(self, client, log_predictions):
        [prediction_id] = log_predictions([0.2])

        response = client.post("/feedback", json={"prediction_id": prediction_id, "is_fraud": "x"})

        assert response.status_code == 422

    def test_feedback_refreshes_performance_gauges(self, client, log_predictions):
        first, second = log_predictions([0.9, 0.1])
        client.post("/feedback", json={"prediction_id": first, "is_fraud": True})

        client.post("/feedback", json={"prediction_id": second, "is_fraud": True})

        assert REGISTRY.get_sample_value("fraud_model_labelled_predictions") == 2
        assert REGISTRY.get_sample_value("fraud_model_recall") == pytest.approx(0.5)

    def test_feedback_is_counted(self, client, log_predictions):
        [prediction_id] = log_predictions([0.9])
        before = REGISTRY.get_sample_value("fraud_feedback_total", {"label": "fraud"}) or 0.0

        client.post("/feedback", json={"prediction_id": prediction_id, "is_fraud": True})

        after = REGISTRY.get_sample_value("fraud_feedback_total", {"label": "fraud"})
        assert after - before == 1
