# Fraud Detection MLOps

An end-to-end MLOps pipeline for credit card fraud detection: validated data, tracked training, gated model promotion, a real-time API, drift and live-accuracy monitoring with automatic retraining, and dashboards.

| Stage | Tools | Code |
|---|---|---|
| Orchestration | Prefect | `src/pipelines/` |
| Validation and features | Pandera, pandas | `src/data/`, `src/features/` |
| Training | XGBoost with SMOTE, scikit-learn baseline | `src/training/` |
| Tracking and registry | MLflow | `src/tracking.py`, `src/registry/` |
| Serving | FastAPI | `src/serving/` |
| Monitoring | Evidently, Prometheus, Grafana | `src/monitoring/`, `dashboards/` |
| Delivery | Docker, Kubernetes, GitHub Actions | `docker/`, `k8s/`, `.github/` |

## Quick start

These steps rebuild everything from a fresh clone. They need [uv](https://docs.astral.sh/uv/), which also installs Python 3.11 if you don't have it.

**1. Install the locked dependencies.**

```bash
uv sync --extra dev
```

**2. Get the dataset.** It's too large for git, so `data/raw/creditcard.csv` has to be fetched. Download the [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), or use TensorFlow's public copy:

```bash
mkdir -p data/raw
curl -o data/raw/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

The file should be about 151 MB, with 284,807 transactions of which 492 are fraud.

**3. Train.** This validates the data, trains both models, scores the winner on the test set, and makes it the `champion` if it beats the current one.

```bash
uv run python -m src.pipelines.training_pipeline
```

**4. Serve.**

```bash
uv run uvicorn src.serving.app:app --port 8000
```

Interactive API docs are at http://localhost:8000/docs. To send sample traffic from a second terminal:

```bash
uv run python send_predictions.py
```

**5. Check for drift.** This needs at least 1,000 logged predictions. `send_predictions.py` sends 50 per run unless you set `N_REQUESTS`, and its random values don't look like real transactions, so expect them to be reported as drift.

```bash
uv run python -m src.pipelines.monitoring_pipeline
```

The commands above also have `make` shortcuts if you have make installed; see the [Makefile](Makefile).

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one transaction. Returns a `prediction_id`, `fraud_probability`, a `block` or `allow` `decision`, and `latency_ms` |
| `POST /feedback` | Report whether a prediction turned out to be fraud: `{"prediction_id": "...", "is_fraud": true}`. Returns 201, or 404 for an unknown ID and 409 if it already has a label |
| `GET /health` | Liveness: always 200 while the process is up. Once a model is loaded, also reports its `decision_threshold` and `threshold_source` |
| `GET /ready` | Readiness: 503 until a model is loaded, then the same details as `/health` |
| `POST /reload` | Load the current `champion` model without restarting |
| `GET /metrics` | Prometheus metrics |

The API doesn't notice a newly promoted model by itself, so call `/reload` after training.

Once you know a transaction's outcome, for example from a chargeback or a customer confirming it, send it back with the ID `/predict` returned:

```bash
curl -X POST localhost:8000/feedback -H "Content-Type: application/json" \
  -d '{"prediction_id": "3f2b9c1e-8a4d-4f6b-9c2e-1d5a7b8e9f00", "is_fraud": true}'
```

Labels are appended to `data/predictions/labels.csv` (`labels_log` in `configs/serving_config.yaml`). They're how live accuracy is measured and how a retrain learns from new transactions.

## How the pipeline behaves

**Promotion.** Registry aliases mark each model's role. The best model on validation PR-AUC takes the `champion` alias only if it improves on the current champion by at least 0.02 (`configs/model_config.yaml`). Otherwise it gets the `challenger` alias, which always names the newest model that didn't clear that bar. The API serves only the champion (`model_alias` in `configs/serving_config.yaml`) and never falls back to another version.

Registries created before aliases replaced the deprecated Production and Staging stages need a one-off migration. It gives the Production version the `champion` alias and the newest Staging version the `challenger` alias, leaves aliases that are already set alone, and is safe to run again:

```bash
uv run python -m scripts.migrate_stages_to_aliases
```

**Decision threshold.** The API blocks a transaction when its fraud probability is at least the model's decision threshold. Training chooses that threshold for each model: on the validation set, it tries every cut-off between the predicted probabilities and keeps the one with the lowest expected cost, where a missed fraud costs `cost_false_negative` and blocking a legitimate transaction costs `cost_false_positive` (`decision` in `configs/model_config.yaml`). The defaults are assumptions: 122, the mean fraud `Amount` in the dataset, and 5 for a false block. Replace them with your own figures.

The threshold is logged to the model's MLflow run as the `decision_threshold` metric, together with `val_expected_cost` (cost per transaction), `val_precision`, `val_recall`, and `val_expected_cost_at_0_5` for comparison. The test set is never used to choose it, and the `test_*` metrics are measured at it. The API reads the threshold from the champion model's run on startup and on `/reload`. A model trained before this change has none, so the API falls back to `decision_threshold` in `configs/serving_config.yaml` and `/health` reports `threshold_source: config`.

The threshold matters most for the logistic regression baseline: `class_weight="balanced"` inflates its probabilities, so its threshold comes out near 0.99 and 0.5 would block about 30 times more legitimate transactions. XGBoost trained on SMOTE data gives probabilities close to 0 or 1, so its threshold lands near 0.5 and changes few decisions.

**Drift.** Each column is compared with the training data using Jensen-Shannon distance, which measures how big a difference is. Data counts as drifted when more than 15% of columns exceed 0.15 (`configs/monitoring_config.yaml`). `Time` is left out because it's a running clock, so live values always differ from training. Only the latest 5,000 predictions are compared (`window_size`), so a recent change isn't averaged away by older traffic, and drift stops being reported once shifted traffic has aged out.

Those settings come from testing stretches of the real transactions. Spending patterns change through the day, so tests of statistical significance flag nearly every window, while these settings flagged no normal stretch of 1,000 rows or more and caught a half standard deviation shift in a third of the columns. The dataset covers only two days, so treat them as a starting point. Smaller shifts look like normal daily variation and won't be detected.

**Live performance.** Labels sent to `/feedback` are joined to the logged predictions by `prediction_id`. Precision and recall come from the decisions the API returned and PR-AUC from the probabilities, over the latest 5,000 labelled predictions from the model being served (`performance` in `configs/monitoring_config.yaml`). Predictions from a replaced model don't count, so its labels can't trigger another retrain. The API updates the `fraud_model_precision`, `fraud_model_recall` and `fraud_model_pr_auc` gauges after each label, and the Grafana dashboard plots them.

Performance counts as degraded when recall falls below 0.7. Production v1 had 0.84 recall on its test set. Fraud is rare, so recall over a handful of cases swings widely by chance, and it's judged only once the window holds at least 50 fraud labels. Labels usually arrive late and skew towards disputed transactions, so treat these numbers as a check on the model rather than an unbiased estimate.

**Retraining.** When drift is detected or performance has degraded, and `auto_retrain` is on, the training flow runs, at most once per `cooldown_hours`. Degraded performance triggers a retrain even when there are too few predictions for a drift check. To check on a schedule rather than once:

```bash
uv run python -m src.pipelines.monitoring_pipeline --serve
```

Retraining reads `data/raw/creditcard.csv` and adds every labelled live transaction to it before validation: `Time`, `V1`–`V28` and `Amount` from the prediction log, with the label as `Class`. That's what lets a retrain learn something new. Rows the schema would reject are skipped. The labelled rows join the random train, validation and test split like any other row, so if you replay rows from the Kaggle file through the API and label them, they're duplicated and can land on both sides of the split.

**Rolling features.** The dataset has no cardholder ID, so `amount_rolling_*` covers the last five transactions overall. The API keeps those amounts in memory, which means each process has its own window and it restarts empty.

## Where things are stored

| Path | Contents |
|---|---|
| `mlruns/` | MLflow database (`mlflow.db`), runs and models |
| `data/raw/` | Source dataset |
| `data/processed/reference.csv` | Training data that drift checks compare against |
| `data/predictions/recent.csv` | Log of every served prediction, with its `prediction_id` and model version |
| `data/predictions/labels.csv` | Outcomes sent to `/feedback`, used for live performance and retraining |
| `reports/drift_report.html` | Latest Evidently report |

All of these are gitignored, so **they exist only on the machine that created them.** The `.dvc/` folder is configured, but no dataset was ever tracked with it and `dvc` isn't a project dependency, so it can't restore anything.

To keep trained models, copy `mlruns/` and `reference.csv` to another drive after each training run:

```bash
uv run python scripts/backup.py /path/on/another/drive
```

Each run makes a new timestamped folder there. To restore, copy its contents back into the project. The raw dataset isn't included because it can be downloaded again.

To browse runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Docker

Train locally first, then start the API, MLflow, Prometheus and Grafana:

```bash
docker compose -f docker/docker-compose.yml up --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| MLflow | http://localhost:5001 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (dashboard is viewable without signing in) |

The API reads models from the mounted `mlruns/` folder.

## Kubernetes

Pushes to `main` build and publish `ghcr.io/ajmaldeenv4/fraud-detection-api`. To deploy it with an MLflow server:

```bash
kubectl apply -f k8s/
```

The API pods stay unready until the new MLflow server has a `champion` model. To train into it, forward its port and point training at it:

```bash
kubectl port-forward service/mlflow-service 5000:5000
```

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 uv run python -m src.pipelines.training_pipeline
```

Then call `/reload` on each API pod, or restart the deployment.

An MLflow server whose models were promoted with the old Production stage needs the alias migration first, with the same port forward:

```bash
MLFLOW_TRACKING_URI=http://localhost:5000 uv run python -m scripts.migrate_stages_to_aliases
```

## Development

```bash
uv run pytest tests/ -v --cov=src
```

```bash
uv run ruff check src/ tests/ scripts/ send_predictions.py
```

Dependency versions are locked in `uv.lock`, and CI and the Docker image both install from it. After changing `pyproject.toml`, run `uv lock` and commit the result.
