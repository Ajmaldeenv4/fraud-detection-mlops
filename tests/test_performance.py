"""Tests for live model performance measured from labelled predictions."""

import math

import pandas as pd
import pytest
from prometheus_client import REGISTRY

from src.monitoring import performance
from src.monitoring.metrics import update_performance_metrics


def labelled(probabilities, labels, threshold=0.5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fraud_probability": probabilities,
            "decision": ["block" if p >= threshold else "allow" for p in probabilities],
            "Class": labels,
        }
    )


@pytest.fixture
def rules(monkeypatch):
    """Small limits so tests need only a handful of labels."""
    config = performance.load_monitoring_config()
    config["performance"].update(window_size=10, min_fraud_labels=4, min_recall=0.7)
    monkeypatch.setattr(performance, "load_monitoring_config", lambda: config)
    return config["performance"]


class TestComputePerformance:
    def test_metrics_follow_the_served_decision(self):
        # 3 frauds: 2 blocked, 1 allowed. 1 legitimate transaction blocked.
        df = labelled([0.9, 0.8, 0.3, 0.6, 0.1, 0.2], [1, 1, 1, 0, 0, 0])

        result = performance.compute_performance(df)

        assert result["n_labels"] == 6
        assert result["n_fraud"] == 3
        assert result["precision"] == pytest.approx(2 / 3)
        assert result["recall"] == pytest.approx(2 / 3)
        assert 0 < result["pr_auc"] <= 1

    def test_perfect_ranking_has_pr_auc_of_one(self):
        result = performance.compute_performance(labelled([0.9, 0.7, 0.2, 0.1], [1, 1, 0, 0]))

        assert result["pr_auc"] == pytest.approx(1.0)

    def test_undefined_metrics_are_none(self):
        """No fraud labels and no blocks: recall, precision and PR-AUC can't be computed."""
        result = performance.compute_performance(labelled([0.1, 0.2], [0, 0]))

        assert result["recall"] is None
        assert result["precision"] is None
        assert result["pr_auc"] is None

    def test_empty_window(self):
        result = performance.compute_performance(labelled([], []))

        assert result["n_labels"] == 0
        assert result["recall"] is None


class TestCheckPerformance:
    def test_too_few_fraud_labels_is_not_judged(self, rules, log_predictions):
        log_predictions([0.1, 0.1, 0.2], labels=[1, 1, 0])

        result = performance.check_performance()

        assert result["is_degraded"] is False
        assert "2 fraud labels" in result["message"]

    def test_low_recall_is_degradation(self, rules, log_predictions):
        # 4 frauds, only 1 blocked: recall 0.25
        log_predictions([0.9, 0.1, 0.2, 0.3, 0.1], labels=[1, 1, 1, 1, 0])

        result = performance.check_performance()

        assert result["is_degraded"] is True
        assert result["recall"] == pytest.approx(0.25)
        assert result["n_fraud"] == 4

    def test_good_recall_is_healthy(self, rules, log_predictions):
        log_predictions([0.9, 0.8, 0.7, 0.6, 0.1], labels=[1, 1, 1, 1, 0])

        result = performance.check_performance()

        assert result["is_degraded"] is False
        assert result["recall"] == pytest.approx(1.0)

    def test_only_the_latest_window_counts(self, rules, log_predictions):
        log_predictions([0.1] * 4, labels=[1] * 4)  # old misses, pushed out of the window
        log_predictions([0.9] * 4 + [0.1] * 6, labels=[1] * 4 + [0] * 6)

        result = performance.check_performance()

        assert result["n_labels"] == 10
        assert result["recall"] == pytest.approx(1.0)
        assert result["is_degraded"] is False

    def test_only_the_current_model_counts(self, rules, log_predictions):
        """Labels on a replaced model's predictions must not trigger another retrain."""
        log_predictions([0.1] * 4, labels=[1] * 4, model_version="Production (v1)")
        log_predictions([0.9, 0.2], labels=[1, 0], model_version="Production (v2)")

        result = performance.check_performance()

        assert result["model_version"] == "Production (v2)"
        assert result["n_labels"] == 2
        assert result["is_degraded"] is False

    def test_unlabelled_predictions_are_ignored(self, rules, log_predictions):
        log_predictions([0.9, 0.1, 0.1], labels=[1, None, None])

        assert performance.check_performance()["n_labels"] == 1

    def test_no_data_is_not_degraded(self, rules):
        result = performance.check_performance()

        assert result["is_degraded"] is False
        assert result["n_labels"] == 0


class TestPerformanceGauges:
    def test_gauges_show_latest_result(self):
        update_performance_metrics(
            {"precision": 0.8, "recall": 0.6, "pr_auc": 0.75, "n_labels": 120, "n_fraud": 30}
        )

        assert REGISTRY.get_sample_value("fraud_model_precision") == pytest.approx(0.8)
        assert REGISTRY.get_sample_value("fraud_model_recall") == pytest.approx(0.6)
        assert REGISTRY.get_sample_value("fraud_model_pr_auc") == pytest.approx(0.75)
        assert REGISTRY.get_sample_value("fraud_model_labelled_predictions") == 120
        assert REGISTRY.get_sample_value("fraud_model_labelled_frauds") == 30

    def test_undefined_metrics_are_nan(self):
        update_performance_metrics(
            {"precision": None, "recall": None, "pr_auc": None, "n_labels": 0, "n_fraud": 0}
        )

        assert math.isnan(REGISTRY.get_sample_value("fraud_model_recall"))
