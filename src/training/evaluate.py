"""Model evaluation module — metrics focused on imbalanced classification."""

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def decision_cost(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    cost_false_negative: float,
    cost_false_positive: float,
) -> float:
    """Average cost per transaction of a set of block (1) / allow (0) decisions."""
    y_true = np.asarray(y_true)
    false_negatives = np.sum((y_pred == 0) & (y_true == 1))
    false_positives = np.sum((y_pred == 1) & (y_true == 0))
    total = cost_false_negative * false_negatives + cost_false_positive * false_positives
    return float(total / len(y_true))


def choose_threshold(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    cost_false_negative: float,
    cost_false_positive: float,
) -> dict:
    """Find the blocking threshold with the lowest expected cost on the given data.

    A transaction is blocked when its probability is at least the threshold. Every
    distinct way of splitting the sorted probabilities is tried, so the result is the
    exact optimum on this data. The threshold sits halfway between the lowest blocked
    and the highest allowed probability, rather than on one example's probability.

    Call this with validation data only: choosing it on the test set would make the
    test metrics an optimistic estimate.

    Returns:
        Dict with the threshold, the expected cost per transaction, and precision
        and recall at that threshold.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        raise ValueError("Cannot choose a threshold on an empty dataset")

    order = np.argsort(-y_prob, kind="stable")
    probs, labels = y_prob[order], y_true[order]

    # Counts when everything down to each position is blocked. Only the last position
    # in a run of equal probabilities is a split a threshold can make.
    group_end = np.r_[probs[:-1] != probs[1:], True]
    lowest_blocked = probs[group_end]
    # The leading 0 is the option of blocking nothing.
    true_pos = np.r_[0, np.cumsum(labels)[group_end]]
    false_pos = np.r_[0, np.cumsum(1 - labels)[group_end]]
    n_fraud = labels.sum()
    costs = cost_false_negative * (n_fraud - true_pos) + cost_false_positive * false_pos

    best = int(np.argmin(costs))
    if best == 0:
        threshold = float(np.nextafter(lowest_blocked[0], np.inf))
    elif best < len(lowest_blocked):
        threshold = float((lowest_blocked[best - 1] + lowest_blocked[best]) / 2)
    else:
        threshold = float(lowest_blocked[-1])

    tp, fp = true_pos[best], false_pos[best]
    return {
        "threshold": threshold,
        "expected_cost": float(costs[best] / len(labels)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(n_fraud, 1)),
    }


def evaluate_model(
    model,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    dataset_name: str = "validation",
    threshold: float = 0.5,
    costs: dict | None = None,
) -> dict:
    """Evaluate a model and return metrics.

    Primary metric: PR-AUC (Average Precision) — because accuracy is
    meaningless at 0.17% fraud rate.

    Args:
        model: Trained sklearn-compatible model.
        X: Feature matrix.
        y: True labels.
        dataset_name: Name prefix for logged metrics.
        threshold: Probability at or above which a transaction is blocked. F1,
            precision, recall and cost are measured at this threshold.
        costs: cost_false_negative and cost_false_positive. When given, the expected
            cost per transaction is included.

    Returns:
        Dict of metric name -> value.
    """
    y = np.asarray(y)
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        f"{dataset_name}_pr_auc": average_precision_score(y, y_prob),
        f"{dataset_name}_roc_auc": roc_auc_score(y, y_prob),
        f"{dataset_name}_f1": f1_score(y, y_pred),
        f"{dataset_name}_precision": np.sum((y_pred == 1) & (y == 1)) / max(np.sum(y_pred == 1), 1),
        f"{dataset_name}_recall": np.sum((y_pred == 1) & (y == 1)) / max(np.sum(y == 1), 1),
    }
    if costs is not None:
        metrics[f"{dataset_name}_expected_cost"] = decision_cost(y, y_pred, **costs)

    return metrics


def log_metrics_to_mlflow(metrics: dict) -> None:
    """Log all metrics to the active MLflow run."""
    mlflow.log_metrics(metrics)


def log_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    dataset_name: str = "validation",
) -> None:
    """Log confusion matrix as an MLflow artifact."""
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Legit", "Fraud"])

    artifact_text = f"Confusion Matrix ({dataset_name}):\n{cm}\n\n{report}"
    mlflow.log_text(artifact_text, f"{dataset_name}_confusion_matrix.txt")
