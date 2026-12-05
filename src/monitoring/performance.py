"""Live model performance, measured on predictions whose outcome came back through /feedback."""

import json

import pandas as pd
from sklearn.metrics import average_precision_score

from src.data import feedback
from src.monitoring.drift import load_monitoring_config


def compute_performance(labelled: pd.DataFrame) -> dict:
    """Score served predictions against their labels.

    Precision and recall use the decision the API returned, so they describe what
    customers experienced. PR-AUC uses the probabilities and doesn't depend on the
    threshold. A metric that can't be computed, such as recall with no fraud labels,
    is None.
    """
    y = labelled["Class"].astype(int)
    blocked = labelled["decision"].eq("block")
    n_labels = len(labelled)
    n_fraud = int(y.sum())
    n_blocked = int(blocked.sum())
    true_positives = int((blocked & y.eq(1)).sum())

    return {
        "n_labels": n_labels,
        "n_fraud": n_fraud,
        "precision": true_positives / n_blocked if n_blocked else None,
        "recall": true_positives / n_fraud if n_fraud else None,
        "pr_auc": (
            float(average_precision_score(y, labelled["fraud_probability"]))
            if 0 < n_fraud < n_labels
            else None
        ),
    }


def check_performance() -> dict:
    """Check whether the served model's recall has fallen below the configured floor.

    Only predictions from the model currently being served count, so labels on a
    replaced model can't trigger another retrain. Of those, the latest window_size
    labelled predictions are scored. Recall is judged only once the window holds
    min_fraud_labels fraud labels, because fraud is rare and recall over a handful of
    cases swings widely by chance.

    Returns:
        Dict with is_degraded, the metrics from compute_performance, the model_version
        scored, and the rule's limits. Includes a message when recall wasn't judged.
    """
    rules = load_monitoring_config()["performance"]
    min_fraud_labels = rules["min_fraud_labels"]
    min_recall = rules["min_recall"]

    labelled = feedback.load_labelled_predictions()
    model_version = feedback.latest_model_version()
    if model_version is not None and "model_version" in labelled.columns:
        labelled = labelled[labelled["model_version"] == model_version]

    window = labelled.tail(rules["window_size"])
    result = {
        **compute_performance(window),
        "model_version": model_version,
        "min_recall": min_recall,
        "min_fraud_labels": min_fraud_labels,
    }

    if result["n_fraud"] < max(min_fraud_labels, 1):
        result["is_degraded"] = False
        result["message"] = f"Only {result['n_fraud']} fraud labels, need {min_fraud_labels}"
        return result

    result["is_degraded"] = result["recall"] < min_recall
    return result


if __name__ == "__main__":
    print(json.dumps(check_performance(), indent=2))
