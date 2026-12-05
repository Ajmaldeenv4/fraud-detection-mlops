"""Tests for model promotion against a real MLflow registry."""

import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from scripts.migrate_stages_to_aliases import migrate
from src.registry import promote

MODEL_NAME = "fraud-detector"


def log_candidate(pr_auc: float) -> str:
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(LogisticRegression().fit(X, y), name="model")
        mlflow.log_metric("val_pr_auc", pr_auc)
    return run.info.run_id


def aliases() -> dict[str, str]:
    """Map each alias to the version it names, e.g. {"champion": "1"}."""
    model = MlflowClient().get_registered_model(MODEL_NAME)
    return {alias: str(version) for alias, version in model.aliases.items()}


@pytest.mark.usefixtures("mlflow_store")
class TestPromotion:
    def test_first_model_becomes_champion(self):
        assert promote.promote_if_better(log_candidate(0.70)) is True
        assert aliases() == {"champion": "1"}

    def test_better_model_replaces_champion(self):
        promote.promote_if_better(log_candidate(0.70))

        assert promote.promote_if_better(log_candidate(0.80)) is True

        assert aliases() == {"champion": "2"}

    def test_small_improvement_is_only_challenger(self):
        promote.promote_if_better(log_candidate(0.70))

        assert promote.promote_if_better(log_candidate(0.71)) is False

        assert aliases() == {"champion": "1", "challenger": "2"}

    def test_worse_model_is_only_challenger(self):
        promote.promote_if_better(log_candidate(0.70))

        assert promote.promote_if_better(log_candidate(0.50)) is False

        assert aliases() == {"champion": "1", "challenger": "2"}

    def test_newest_failed_candidate_is_challenger(self):
        promote.promote_if_better(log_candidate(0.70))
        promote.promote_if_better(log_candidate(0.50))

        promote.promote_if_better(log_candidate(0.60))

        assert aliases() == {"champion": "1", "challenger": "3"}

    def test_explicit_zero_threshold_is_respected(self):
        promote.promote_if_better(log_candidate(0.70))

        assert promote.promote_if_better(log_candidate(0.705), threshold=0.0) is True

    def test_registry_failure_does_not_promote(self, monkeypatch):
        """A failed champion lookup must not read as 'no champion yet'."""
        promote.promote_if_better(log_candidate(0.70))

        def broken_lookup(*args, **kwargs):
            raise ConnectionError("registry unavailable")

        monkeypatch.setattr(MlflowClient, "get_registered_model", broken_lookup)

        with pytest.raises(ConnectionError):
            promote.promote_if_better(log_candidate(0.10))

        monkeypatch.undo()
        assert aliases() == {"champion": "1"}

    def test_champion_lookup_returns_metrics(self):
        promote.promote_if_better(log_candidate(0.70))

        champion = promote.get_champion_model_version()

        assert champion["version"] == 1
        assert champion["metrics"]["val_pr_auc"] == pytest.approx(0.70)

    def test_no_champion_returns_none(self):
        assert promote.get_champion_model_version() is None

    def test_registered_model_without_champion_returns_none(self):
        promote.register_model(log_candidate(0.70))

        assert promote.get_champion_model_version() is None


# Building a registry the old way needs the deprecated stage API.
@pytest.mark.filterwarnings("ignore:.*stage.*:FutureWarning")
@pytest.mark.usefixtures("mlflow_store")
class TestStageMigration:
    def staged_registry(self, *stages: str) -> None:
        client = MlflowClient()
        for stage in stages:
            version = promote.register_model(log_candidate(0.70))
            if stage != "None":
                client.transition_model_version_stage(MODEL_NAME, version, stage)

    def test_production_becomes_champion_and_staging_challenger(self):
        self.staged_registry("Archived", "Production", "Staging", "None")

        migrate()

        assert aliases() == {"champion": "2", "challenger": "3"}

    def test_newest_version_in_a_stage_wins(self):
        self.staged_registry("Staging", "Staging")

        migrate()

        assert aliases() == {"challenger": "2"}

    def test_running_twice_changes_nothing(self):
        self.staged_registry("Production")
        migrate()

        report = migrate()

        assert aliases() == {"champion": "1"}
        assert report["champion"] == "already on v1, left alone"

    def test_existing_alias_is_not_overwritten(self):
        self.staged_registry("Production", "None")
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", "2")

        migrate()

        assert aliases() == {"champion": "2"}

    def test_empty_registry_sets_nothing(self):
        assert migrate() == {
            "champion": "no Production version, not set",
            "challenger": "no Staging version, not set",
        }
        assert promote.get_champion_model_version() is None
