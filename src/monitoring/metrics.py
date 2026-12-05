"""Custom Prometheus metrics for fraud detection monitoring."""

import math

from prometheus_client import Counter, Gauge, Histogram

# Prediction counters by decision
PREDICTIONS_TOTAL = Counter(
    "fraud_predictions_total",
    "Total number of fraud predictions",
    ["decision"],
)

# Prediction latency histogram
PREDICTION_LATENCY = Histogram(
    "fraud_prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0],
)

# Fraud probability distribution
FRAUD_PROBABILITY = Histogram(
    "fraud_probability_distribution",
    "Distribution of predicted fraud probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)


# Labels received through /feedback
FEEDBACK_TOTAL = Counter(
    "fraud_feedback_total",
    "Total number of fraud labels received",
    ["label"],
)

# Live performance over the latest labelled predictions from the served model.
# NaN when a metric can't be computed yet, e.g. recall before any fraud label.
MODEL_PRECISION = Gauge("fraud_model_precision", "Share of blocked transactions that were fraud")
MODEL_RECALL = Gauge("fraud_model_recall", "Share of fraudulent transactions that were blocked")
MODEL_PR_AUC = Gauge("fraud_model_pr_auc", "Precision-recall AUC of the fraud probabilities")
LABELLED_PREDICTIONS = Gauge(
    "fraud_model_labelled_predictions", "Labelled predictions the performance gauges cover"
)
LABELLED_FRAUDS = Gauge("fraud_model_labelled_frauds", "Fraud labels the performance gauges cover")


def track_prediction(decision: str, latency_ms: float, fraud_prob: float = 0.0):
    """Record a prediction in Prometheus metrics."""
    PREDICTIONS_TOTAL.labels(decision=decision).inc()
    PREDICTION_LATENCY.observe(latency_ms / 1000)
    FRAUD_PROBABILITY.observe(fraud_prob)


def track_feedback(is_fraud: bool):
    """Record a label received through /feedback."""
    FEEDBACK_TOTAL.labels(label="fraud" if is_fraud else "legitimate").inc()


def update_performance_metrics(result: dict):
    """Set the performance gauges from a check_performance() result."""

    def value(key: str) -> float:
        return math.nan if result.get(key) is None else float(result[key])

    MODEL_PRECISION.set(value("precision"))
    MODEL_RECALL.set(value("recall"))
    MODEL_PR_AUC.set(value("pr_auc"))
    LABELLED_PREDICTIONS.set(result.get("n_labels", 0))
    LABELLED_FRAUDS.set(result.get("n_fraud", 0))
