# Taxi Demand MLOps

Hands-on MLOps learning + portfolio project: forecast NYC yellow-taxi pickups per zone per hour (day-ahead), with a closed loop (dbt → MLflow → FastAPI → Airflow → Evidently). Spec: `docs/superpowers/specs/2026-10-27-taxi-demand-mlops-design.md`.

## How Kashyap works on this

- Claude writes all code; Kashyap learns it. Every chapter ships a guide in `docs/chapters/NN-*.md`: Concept → Code walkthrough → Hands-on (incl. "break it on purpose" experiments) → Check yourself.
- Chapters are delivered one at a time; the next starts when Kashyap says so.
- Guides must be understandable by a non-technical reader: one-sentence summary → plain-English story + analogy → real example with real numbers → "what was run, from which folder, what happened, where to see it" → code path with file:line links → flow diagram → FAQ of the questions a learner would ask → hands-on → check yourself. Correct misconceptions explicitly.
- Every number and experiment claimed in a guide must be verified by actually running it.

## Commands

```bash
uv sync                                      # Python 3.12 env from uv.lock
uv run pytest                                # Python tests
uv run python -m taxi_mlops.ingest START [END] [--dest DIR]
uv run python -m taxi_mlops.explore [--congestion]
(cd dbt && uv run dbt build)                 # always run dbt from dbt/ (paths are ../data/...); run everything else from the root
uv run mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5050
uv run python -m taxi_mlops.duckdb_ui          # DuckDB web UI on :4213; warehouse attached READ_ONLY in an in-memory session (UI needs a writable session for its notebooks); blocks dbt build while open
uv run python -m taxi_mlops.train [--model baseline] [--holdout-month YYYY-MM] [--drop-feature F]
uv run python -m taxi_mlops.promote [--run-id ID] [--rollback-to VERSION]
uv run python -m taxi_mlops.monitor [--month YYYY-MM] [--drift-threshold 0.05] [--max-wape-increase 0.10] [--force-retrain]   # check-up only, never trains; last line retrain|skip
uv run uvicorn taxi_mlops.api:app --port 8000     # forecast API; POST /reload after every dbt build and promotion
docker compose up -d                              # mlflow :5050, api :8000, airflow :8080 (ports overridable: MLFLOW_PORT/API_PORT/AIRFLOW_PORT); --build only after pyproject/uv.lock change
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-10-01 --to-date 2024-10-01 --max-active-runs 1 --reprocess-behavior failed   # + --dag-run-conf '{"force_retrain": true}' to override
```

## Conventions

- `data/raw/` = months that have "arrived" in the replay; dbt reads every file there. `data/peek/` is for human look-ahead only — the pipeline must never read it (leakage).
- dbt layers `raw → clean → prod` (schemas of the same names). Armakuni naming: `stg_<source>__<table>`, `fct_`, `mart_`, surrogate keys `*_sk`, timestamps `*_at`, booleans `is_*`.
- Every model and column documented in YAML; `unique` + `not_null` on keys; FK `relationships`; singular tests in `dbt/tests/` return failing rows. Source freshness is replaced by `assert_every_arrived_month_has_demand` (historical replay).
- Day-ahead rule: every feature uses only hours that *started* ≥ 24h before the target hour (lag_24h finishes 23h before), so a midnight forecast covers the whole next day.
- Serving (Ch5): `mart_demand_features` will also emit rows for the 24 hours after the last arrived hour (trips null) so serving uses the same dbt feature logic; training must filter `trips is not null`.
- DuckDB: one writer process OR many readers, never both — close Python connections before `dbt build`. DuckDB 2.0 relations have no `fetchone()`; use `fetchall()`.
- Model: sklearn `HistGradientBoostingRegressor(loss="poisson")` — LightGBM/XGBoost need `libomp` (not installed). `pickup_zone_id` is numeric (sklearn categoricals cap at 255). `load_features` casts int32→int64 so the model signature matches plain Python/JSON ints. Each run logs `train_data_hash`/`holdout_data_hash` (full-data fingerprint; MLflow's digest samples only 10k rows). `git_state` returns "unknown" when git fails. Saved via skops: `skops_trusted_types` must list `TreePredictor`.
- MLflow 3.17 on port 5050 (5000 = macOS AirPlay); UI opens in GenAI view — switch to "Model training". Time-based split: holdout = latest month, train = 12 months before.
- Registry: model `taxi-demand`, aliases `@champion`/`@challenger` (no stages). Rule in `promote.decide()`: git clean → champion didn't train on exam month → beats baseline → (no champion: promote) → beats champion re-scored on the challenger's month (ties keep champion). A version's first verdict is permanent (re-evaluations write `latest_*`); rollbacks add `manual_reason`; every decision is appended to experiment `taxi-demand-promotions`. `train` tags runs with `model_uri` and logs models with explicit `MODEL_REQUIREMENTS` (scikit-learn, skops, numpy, pandas): never let MLflow infer requirements (slow subprocess / whole uv.lock). MLflow 3.17 `ModelVersion.version` is an int; `search_model_versions` doesn't return aliases (use `get_model_version`). API (`api.py`, `create_app()`): resolves `@champion` then loads that exact version; reads only `data/forecast_features.parquet` (dbt `mart_forecast_features`, external) — never the warehouse; requests read one frozen `Served` bundle; `load()` checks MLflow is reachable and that model columns fit the file (plus one test prediction) before swapping; reloads serialized by a lock; any reload failure → 503 with the old model kept. Holiday seed must cover every year in the data (dbt test). `mart_demand_features` includes 263×24 forecast rows (`is_forecast`, trips null); training filters `trips is not null`. Hours are NY local time (tz-aware → 422), floored to the hour.
- Docker (Ch6): one image `taxi-mlops` FROM apache/airflow:3.3.2-python3.12; project libs in `/opt/taxi-venv` (uv sync --no-install-project), project folder mounted at `/opt/project` (PYTHONPATH=src). MLflow needs `--allowed-hosts "localhost:*,127.0.0.1:*,mlflow:*"` (host:port patterns) and `--workers 1`. git safe.directory via GIT_CONFIG_* env so git_state works. DuckDB capped via DUCKDB_MEMORY_LIMIT (4GB default, 3GB in Airflow) — uncapped dbt was OOM-killed (-9). DAG `taxi_monthly_cycle`: month = logical_date, catchup False (replay = backfill, always `--max-active-runs 1 --reprocess-behavior failed`), max_active_runs 1, depends_on_past True (replay months in order), tasks ingest_month → dbt_build → monitor → retrain_or_skip (`@task.branch` on monitor's last line, refuses anything but retrain/skip) → train → promote (gets train's run ID via XCom: `train.cli()` prints it last) → reload_api (trigger rule `none_failed_min_one_success`: also runs on skip months). DAG param `force_retrain` (bool) via `--dag-run-conf`. Dockerfile sets `UV_COMPILE_BYTECODE=1`. Ports bound to 127.0.0.1. Airflow depends on mlflow healthy + api started (not healthy). Commit before replaying (promotion rejects dirty code). One writer at a time: never two MLflow servers on mlflow.db; no host dbt/train/promote/duckdb_ui during a replay. Replayed so far: 2024-02..2024-09 (champion v13; Jul retrain → v12 rejected, Aug skip, Sep forced + drift → v13). promote prints WAPE to 5 decimals (June: v11 beat v10 by 0.00007, which 3 decimals showed as a tie).
- dbt-core is pinned `>=1.11.16,<1.12`: 1.12's `dbt-core-experimental-parser` sdist hangs on install here.
- pandas is pinned `>=2.3.3,<3`: Evidently 0.7.23 imports `infer_dtype_from_object`, removed in pandas 3 (its metadata doesn't say so). Models logged before Ch7 record pandas==3.1.0 → MLflow mismatch WARNING on load (harmless). pytest filters Evidently's import-time warnings; the host shell sets PYTHONDONTWRITEBYTECODE=1, so host runs print Evidently's docstring SyntaxWarning every time (harmless).
- Monitoring (Ch7, `monitor.py`): one MLflow run per check-up in `taxi-demand-monitoring` (Airflow or by hand), metrics at step = months since 2024-01, tags decision/reason, artifact `drift_report.html` (~3.8 MB). Retrain if no champion; champion WAPE on the month > its exam WAPE × 1.10 (skipped when the champion trained on the month); ≥2 of `DRIFT_COLUMNS` (trips + 3 lags; calendar columns excluded) drift vs the same month a year earlier (Evidently Wasserstein normed ≥ 0.05 ≈ a 15% demand shift; score ≈ 0.003 per 1%); or forced. Never p-value tests (KS flags every month at ~190k rows). Sept 2023 has a TLC data hole (21 Sep afternoon–24 Sep, ~95% fewer trips, both vendors) → Sept 2024 drifts; no trip-volume test yet (Ch8).
- Progress dashboard: `.dashboard/index.html` (git-ignored). Plan ledger: `.superpowers/sdd/` (git-ignored).
