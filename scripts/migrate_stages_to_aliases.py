"""One-off migration from registry stages to aliases.

Gives the newest Production version the champion alias and the newest Staging version
the challenger alias. An alias that is already set is left alone, so it is safe to run
more than once. Stages are left in place, so an older checkout still finds its model.

This is the only code that still reads the deprecated stages. Delete it once every
registry has been migrated.

    uv run python -m scripts.migrate_stages_to_aliases
    MLFLOW_TRACKING_URI=http://localhost:5000 uv run python -m scripts.migrate_stages_to_aliases
"""

from mlflow.tracking import MlflowClient

from src.registry.promote import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    get_version_by_alias,
    load_config,
)
from src.tracking import configure_tracking

STAGE_TO_ALIAS = {"Production": CHAMPION_ALIAS, "Staging": CHALLENGER_ALIAS}


def migrate(model_name: str | None = None) -> dict[str, str]:
    """Set aliases from stages. Returns {alias: what happened} for reporting."""
    configure_tracking()
    model_name = model_name or load_config()["model_name"]
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")

    report = {}
    for stage, alias in STAGE_TO_ALIAS.items():
        existing = get_version_by_alias(client, model_name, alias)
        if existing is not None:
            report[alias] = f"already on v{existing.version}, left alone"
            continue

        in_stage = [v for v in versions if v.current_stage == stage]
        if not in_stage:
            report[alias] = f"no {stage} version, not set"
            continue

        target = max(in_stage, key=lambda v: int(v.version))
        client.set_registered_model_alias(model_name, alias, str(target.version))
        report[alias] = f"set on v{target.version} (was {stage})"

    return report


if __name__ == "__main__":
    for alias, outcome in migrate().items():
        print(f"{alias}: {outcome}")
