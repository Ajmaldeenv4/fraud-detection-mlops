"""Model registry and promotion — MLflow Model Registry management.

Registry aliases mark which version does what:

    champion    the version the API serves
    challenger  the newest version that trained successfully but didn't clear the
                promotion gate; it is kept for comparison and never served
"""

from pathlib import Path

import mlflow
import yaml
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from src.tracking import configure_tracking

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"


def load_config() -> dict:
    config_path = PROJECT_ROOT / "configs" / "model_config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def register_model(run_id: str, model_name: str | None = None) -> str:
    """Register a model from an MLflow run to the Model Registry.

    Returns the model version string.
    """
    configure_tracking()
    config = load_config()
    model_name = model_name or config["model_name"]

    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri, model_name)
    return result.version


def get_version_by_alias(client: MlflowClient, model_name: str, alias: str) -> ModelVersion | None:
    """Return the version an alias names, or None if the model or the alias doesn't exist.

    Any other registry error propagates. The alias map is read from the registered model
    because a missing alias is reported with the same error code as invalid input.
    """
    try:
        model = client.get_registered_model(model_name)
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return None
        raise

    if alias not in model.aliases:
        return None
    return client.get_model_version(model_name, str(model.aliases[alias]))


def get_champion_model_version(model_name: str | None = None) -> dict | None:
    """Get the version the champion alias points to.

    Returns dict with 'version', 'run_id', and metrics, or None if there is no champion.
    """
    configure_tracking()
    config = load_config()
    model_name = model_name or config["model_name"]
    client = MlflowClient()

    # Registry errors must propagate: returning None here would mean "no champion yet",
    # and the candidate would be promoted without being compared.
    champion = get_version_by_alias(client, model_name, CHAMPION_ALIAS)
    if champion is None:
        return None

    run = client.get_run(champion.run_id)
    return {
        "version": int(champion.version),
        "run_id": champion.run_id,
        "metrics": run.data.metrics,
    }


def promote_if_better(
    candidate_run_id: str,
    model_name: str | None = None,
    threshold: float | None = None,
) -> bool:
    """Make a candidate model the champion if it beats the current one.

    The candidate must exceed the champion's validation PR-AUC by at least
    `threshold` (default from configs/model_config.yaml). Otherwise it becomes the
    challenger.

    Args:
        candidate_run_id: MLflow run ID of the candidate model.
        model_name: Model registry name.
        threshold: Minimum PR-AUC improvement required for promotion.

    Returns:
        True if promoted, False otherwise.
    """
    configure_tracking()
    config = load_config()
    model_name = model_name or config["model_name"]
    threshold = config["promotion"]["threshold"] if threshold is None else threshold
    client = MlflowClient()

    # Get candidate metrics
    candidate_run = client.get_run(candidate_run_id)
    candidate_pr_auc = candidate_run.data.metrics.get("val_pr_auc")
    if candidate_pr_auc is None:
        print("Candidate has no val_pr_auc metric. Skipping promotion.")
        return False

    # Register the candidate
    version = register_model(candidate_run_id, model_name)

    current = get_champion_model_version(model_name)

    if current is None:
        client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)
        print(f"No existing champion. Promoted v{version} (PR-AUC: {candidate_pr_auc:.4f})")
        return True

    current_pr_auc = current["metrics"].get("val_pr_auc", 0)
    improvement = candidate_pr_auc - current_pr_auc

    if improvement >= threshold:
        # An alias names one version, so this also takes it off the previous champion.
        client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version)
        print(
            f"Promoted v{version} (PR-AUC: {candidate_pr_auc:.4f}, "
            f"improvement: {improvement:+.4f} over v{current['version']})"
        )
        return True

    client.set_registered_model_alias(model_name, CHALLENGER_ALIAS, version)
    print(
        f"v{version} is the challenger but NOT promoted (PR-AUC: {candidate_pr_auc:.4f}, "
        f"improvement: {improvement:+.4f} < threshold {threshold})"
    )
    return False


if __name__ == "__main__":
    champion = get_champion_model_version()
    if champion:
        pr_auc = champion["metrics"].get("val_pr_auc", "N/A")
        print(f"Current champion: v{champion['version']}, PR-AUC: {pr_auc}")
    else:
        print("No champion registered yet.")
