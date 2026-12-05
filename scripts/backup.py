"""Copy the files git doesn't track, and that can't be re-downloaded, to another folder.

mlruns/ holds the MLflow database and every trained model, and reference.csv is the
exact training split drift checks compare against. Retraining would give different
models, so a copy is the only way to get these back. The raw dataset is left out
because it can be downloaded again (see README).

Usage:
    uv run python scripts/backup.py [DESTINATION]

DESTINATION defaults to the BACKUP_DIR environment variable. Each run writes a new
timestamped folder inside it and never overwrites an earlier backup.
"""

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCES = [Path("mlruns"), Path("data/processed/reference.csv")]


def backup(destination: Path) -> Path:
    """Copy SOURCES into a new timestamped folder under destination and return it."""
    target = destination / datetime.now().strftime("%Y%m%d-%H%M%S")
    target.mkdir(parents=True)

    for relative in SOURCES:
        source = PROJECT_ROOT / relative
        if not source.exists():
            print(f"Skipped {relative}: not found")
            continue
        copy_to = target / relative
        copy_to.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, copy_to)
        else:
            shutil.copy2(source, copy_to)
        print(f"Copied {relative}")

    return target


def main() -> int:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BACKUP_DIR")
    if not raw:
        print(__doc__)
        return 2
    destination = Path(raw).resolve()
    if destination.is_relative_to(PROJECT_ROOT):
        print("Choose a destination outside the project, ideally on another drive.")
        return 2
    print(f"Backed up to {backup(destination)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
