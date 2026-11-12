# Taxi Demand MLOps

A closed-loop MLOps system that forecasts NYC yellow-taxi demand — trips per pickup zone per hour, one day ahead — and keeps itself healthy. Each month new data arrives, the system checks whether the live model is still accurate, looks for drift, retrains when needed, and promotes a new model only if it beats the current one.

Everything is open source and runs on a laptop: **dbt + DuckDB** for features, **MLflow** for experiment tracking and the model registry, **scikit-learn** gradient boosting for the model, **FastAPI** for serving, **Airflow** for orchestration, **Evidently** for drift detection.

> Built as a hands-on learning project. Each chapter below explains the concept, walks through the code, and has exercises to run.

## Chapters

| # | Chapter | Tool | Status |
|---|---|---|---|
| 0 | [Project setup](docs/chapters/00-project-setup.md) | uv | ✅ |
| 1 | [Get the data, explore it](docs/chapters/01-get-the-data.md) | DuckDB | ✅ |
| 2 | [Build features](docs/chapters/02-build-features.md) | dbt | ✅ |
| 3 | [Train & track experiments](docs/chapters/03-train-and-track.md) | MLflow | ✅ |
| 4 | [Version & promote models](docs/chapters/04-version-and-promote.md) | MLflow Registry | ✅ |
| 5 | [Serve predictions](docs/chapters/05-serve-predictions.md) | FastAPI | ✅ |
| 6 | [Schedule the monthly cycle](docs/chapters/06-schedule-the-monthly-cycle.md) | Airflow + Docker Compose | ✅ |
| 7 | [Detect drift](docs/chapters/07-detect-drift.md) | Evidently | ✅ |
| 8 | Close the loop | All | — |
| 9 | How this maps to AWS | — | — |

## How to run

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m taxi_mlops.ingest 2023-01 2024-01     # ~650 MB of NYC taxi data
uv run python -m taxi_mlops.explore
uv run python -m taxi_mlops.ingest 2025-01 --dest data/peek   # look-ahead file, only for the congestion check
uv run python -m taxi_mlops.explore --congestion
(cd dbt && uv run dbt build)                         # features → data/warehouse.duckdb
```

Browse the warehouse in DuckDB's web UI (read-only; stop it with Ctrl-C before any `dbt build`):

```bash
uv run python -m taxi_mlops.duckdb_ui                 # opens http://localhost:4213
```

Train (from the project folder: MLflow tracking server in one terminal, training in another):

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5050
uv run python -m taxi_mlops.train --model baseline   # same hour last week
uv run python -m taxi_mlops.train                    # gradient-boosted trees → compare at http://127.0.0.1:5050
uv run python -m taxi_mlops.promote                  # register it; becomes @champion only if it wins
uv run python -m taxi_mlops.promote --rollback-to 1  # make an earlier version champion again
```

Serve forecasts (dbt writes tomorrow's features to `data/forecast_features.parquet`; the API never opens the warehouse):

```bash
uv run uvicorn taxi_mlops.api:app --port 8000
curl "http://127.0.0.1:8000/forecast?zone_id=132&hour=2024-02-01T18:00"   # → JFK Airport, 275.6 trips, model v3
curl -X POST http://127.0.0.1:8000/reload                                # after every dbt build and promotion
```

Interactive docs: http://127.0.0.1:8000/docs

Run everything in Docker, with Airflow replaying one month per run (ingest → dbt build → monitor → train and promote only if needed → reload API):

```bash
docker compose up -d                # MLflow :5050, API :8000, Airflow :8080 — localhost only (first time / after dependency changes: add --build)
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle \
  --from-date 2024-10-01 --to-date 2024-10-01 --max-active-runs 1 --reprocess-behavior failed
# add --dag-run-conf '{"force_retrain": true}' to retrain whatever the monitor finds
docker compose down
```

Commit before replaying: promotion rejects models trained from uncommitted code.

Retrain rule (the `monitor` step, every month): retrain when there is no champion, when the champion's error (WAPE) on the new month is more than 10% worse than when it was tested, when Evidently finds drift in at least 2 of the 4 demand columns against the same month a year earlier (Wasserstein distance ≥ 0.05: about a 15% shift in trips, a little less in the smoothed columns), or when forced. Each check-up is a run in the `taxi-demand-monitoring` experiment, with the Evidently report attached. Check a month by hand (records a check-up, never trains):

```bash
uv run python -m taxi_mlops.monitor --month 2024-09 [--drift-threshold 0.1] [--max-wape-increase 0.10]
```

Promotion rule (in order): code committed → fair comparison → beats the baseline → beats the current champion on the same month. Every decision is written on the model version and appended to the `taxi-demand-promotions` log.

| Holdout Jan 2024 | WAPE |
|---|---|
| Baseline (same hour last week) | 0.277 |
| Gradient-boosted trees (Poisson) | **0.217** (22% less error) |

![JFK, 8–14 January 2024: actual vs model vs baseline](docs/images/ch3-holdout-jfk.png)

More steps arrive with each chapter.
