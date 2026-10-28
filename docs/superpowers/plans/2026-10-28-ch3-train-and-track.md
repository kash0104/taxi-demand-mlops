# Chapter 3: Train & Track Experiments — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a seasonal-naive baseline and a gradient-boosted Poisson model on `prod.mart_demand_features`, evaluate both on the most recent month, and record every run (params, metrics, data, code version, model, charts) in a local MLflow tracking server. Ship the Chapter 3 guide.

**Architecture:** Three small modules: `metrics.py` (WAPE/MAE/RMSE), `features.py` (read-only loading of feature rows by month from DuckDB), `train.py` (CLI that splits by time, trains, evaluates and logs one MLflow run). An MLflow **tracking server** (SQLite backend store and proxied local artifact store under `mlflow/`) runs in its own terminal. Clients talk to it over HTTP, so artifact URIs are `mlflow-artifacts:/…` and don't depend on folder paths. That matters for Docker in Chapter 6.

**Tech Stack:** mlflow 3.x, scikit-learn (`HistGradientBoostingRegressor`, `loss="poisson"`), pandas, matplotlib (via mlflow), DuckDB.

**Spec:** `docs/superpowers/specs/2026-10-27-taxi-demand-mlops-design.md`

## Global Constraints

- **Model: scikit-learn `HistGradientBoostingRegressor(loss="poisson")`.** This replaces LightGBM. LightGBM and XGBoost both need `libomp`, which isn't installed (`brew install libomp`) and would need `libgomp` in Docker. Record this as a spec §12 decision.
- **Baseline: seasonal naive.** The prediction is `lag_168h`. Every model must beat it.
- **Metrics on the holdout month:**
  - `holdout_wape`, primary: WAPE = Σ|actual − predicted| / Σ actual
  - `holdout_mae`
  - `holdout_rmse`
- **Time split:**
  - The holdout defaults to the latest month in the warehouse.
  - Training uses the 12 months immediately before it (spec: rolling 12-month window).
  - Never a random split. The holdout is never in training.
- **Training rows:** `trips is not null` (Chapter 5 adds forecast rows with null trips) and `rolling_mean_7d is not null`, so every feature is complete.
- **Features:** `pickup_zone_id, hour_of_day, day_of_week, is_weekend, is_holiday, lag_24h, lag_168h, rolling_mean_7d`.
  - `pickup_zone_id` is numeric, not categorical, because sklearn's native categorical support caps at 255 categories and there are 263 zones.
  - The target is `trips`.
- **Tracking:**
  - URI `http://127.0.0.1:5050`, overridable with the `MLFLOW_TRACKING_URI` env var. Port 5000 is macOS AirPlay.
  - Experiment `taxi-demand`.
- **Server command:** `uv run mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5050`
- **Reproducibility:** `random_state=42`. Every run is tagged `git_commit` and `git_dirty`.
- **Warehouse access:** open DuckDB read-only and close it before returning (one-writer-or-many-readers rule).
- **Git-ignore:** `mlflow/` and `mlruns/`.
- **Conventions:** Global constraints of the Ch0–2 plan still apply: comments only for non-obvious *why*, plain code, every guide claim verified by running it, they/them for Kashyap, and conventional commits with the `Co-Authored-By` trailer.

## Review Focus

1. **MLflow server not running:** must exit with a message that includes the start command, not a connection traceback. → `test_unreachable_server_exits_with_start_command`
2. **Holdout month missing from the warehouse, or fewer than 12 training months available:** must give a clear error naming the month. → `test_missing_months_are_named`
3. **Leakage:** every training month must be strictly before the holdout. → `test_training_window_is_strictly_before_holdout`
4. **Reproducibility:** the same data and args give identical metrics, and re-running creates a new run instead of overwriting. → `test_rerun_is_reproducible_and_creates_new_run`
5. **Warehouse missing, or locked by a running dbt:** must give a clear message (run `dbt build` / close other connections). → `test_missing_warehouse_message`

---

### Task 1: Dependencies, config, metrics, month arithmetic

**Files:** Modify `pyproject.toml`, `src/taxi_mlops/config.py`, `src/taxi_mlops/months.py`, `.gitignore`. Create `src/taxi_mlops/metrics.py`. Test `tests/test_metrics.py`, `tests/test_months.py`.

**Interfaces — produces:**
- `config.MLFLOW_TRACKING_URI: str`, `config.EXPERIMENT_NAME = "taxi-demand"`, `config.FEATURES: list[str]`, `config.TARGET = "trips"`, `config.TRAIN_MONTHS = 12`
- `months.add_months(month: str, n: int) -> str`
- `metrics.wape(actual, predicted) -> float` raises `ValueError` if Σ actual = 0. Also `metrics.mae`, `metrics.rmse`, and `metrics.evaluate(actual, predicted) -> dict[str, float]` with keys `wape`, `mae`, `rmse`.

- [ ] **Step 1:** `uv add mlflow scikit-learn pandas`. Add `mlflow/` and `mlruns/` to `.gitignore`.
- [ ] **Step 2:** Write the failing tests:
  - `add_months("2023-11", 2) == "2024-01"` and `add_months("2024-01", -12) == "2023-01"`
  - `wape([10, 0, 10], [8, 1, 12]) == 0.25`
  - `wape([0, 0], [1, 1])` raises `ValueError`
  - `mae([1, 3], [2, 5]) == 1.5`
  - `rmse([0, 0], [3, 4]) == pytest.approx(3.5355, rel=1e-4)`
  - `evaluate` returns exactly the 3 keys
- [ ] **Step 3:** Run them; expect FAIL. Implement. Run; expect PASS. Commit `feat: metrics and month arithmetic for training`.

### Task 2: Feature loading

**Files:** Create `src/taxi_mlops/features.py`, `tests/conftest.py` (fixture `synthetic_warehouse`), `tests/test_features.py`.

**Interfaces — produces:**
- `features.available_months(warehouse: Path = WAREHOUSE_PATH) -> list[str]`: sorted.
- `features.training_window(holdout_month: str, available: list[str], n: int = TRAIN_MONTHS) -> list[str]`: the `n` months before the holdout. Raises `ValueError` naming the holdout or the first missing month.
- `features.load_features(months: list[str], warehouse: Path = WAREHOUSE_PATH) -> pd.DataFrame`
  - Columns: `FEATURES + [TARGET, "month", "pickup_hour_at"]`.
  - Rows with `trips is not null and rolling_mean_7d is not null`.
  - Opens the warehouse read-only and always closes it.
  - Missing file: `FileNotFoundError` mentioning `dbt build`.
  - Lock error: `RuntimeError` mentioning closing other connections.
- `conftest.synthetic_warehouse(tmp_path) -> Path`: a DuckDB file with table `prod.mart_demand_features` covering 3 zones × 2023-01..2024-01 (13 months, hourly).
  - `trips` is Poisson-ish from zone × hour.
  - Lags and the rolling mean are computed with the same window SQL as dbt.

- [ ] **Step 1:** Write the failing tests:
  - `available_months` returns 13 sorted months.
  - `training_window("2024-01", …)` returns `"2023-01"..."2023-12"`, and none of them is ≥ the holdout (Review Focus #3).
  - `training_window("2024-02", …)` raises naming `2024-02`. With only 6 months of history it raises naming the first missing month (Review Focus #2).
  - `load_features(["2024-01"])` returns only January rows and has no nulls in `FEATURES`.
  - After `load_features`, a write connection to the file succeeds (it was closed).
  - A missing path raises `FileNotFoundError` matching `dbt build` (Review Focus #5).
- [ ] **Step 2:** FAIL. Implement. PASS. Commit `feat: load feature rows by month from the warehouse`.

### Task 3: Training CLI with MLflow tracking

**Files:** Create `src/taxi_mlops/train.py`, `tests/test_train.py`.

**Interfaces — produces:** `train.main(argv: list[str] | None = None) -> str` returns the MLflow run ID. The CLI is `python -m taxi_mlops.train [--model {hgb,baseline}] [--holdout-month YYYY-MM] [--learning-rate 0.1] [--max-iter 300] [--max-leaf-nodes 63] [--min-samples-leaf 50] [--drop-feature NAME]...`

Each run logs:
- **params:** `model`, `holdout_month`, `train_start`, `train_end`, `features` (comma-joined), `n_train_rows`, `n_holdout_rows`, plus the hyperparameters (`hgb` only)
- **metrics:** `holdout_wape`, `holdout_mae`, `holdout_rmse`, `baseline_holdout_wape`
- **tags:** `git_commit`, `git_dirty`
- **inputs:** `mlflow.log_input` for the train and holdout DataFrames, using `mlflow.data.from_pandas(..., targets="trips")`
- **artifacts:**
  - `holdout_jfk.png`: zone 132, January, actual vs model vs baseline
  - `feature_importance.csv`: permutation importance on a 50,000-row holdout sample, `hgb` only
  - the model, via `mlflow.sklearn.log_model(model, name="model", signature=…, input_example=…)`, `hgb` only

Other behaviour:
- **Server check:** before doing anything, if the URI is `http(s)`, `GET {uri}/health`. If unreachable, `parser.exit(1, …)` with the server start command.
- **Bad input:** a `ValueError`, `FileNotFoundError` or `RuntimeError` from `features` becomes `parser.exit(1, "error: …")`.
- **Output:** prints the run ID, model WAPE vs baseline WAPE, and the UI URL.

- [ ] **Step 1:** Write the failing tests. Use `MLFLOW_TRACKING_URI=sqlite:///{tmp_path}/mlflow.db` and `monkeypatch.chdir(tmp_path)`.
  - `test_hgb_run_logs_everything`: params, the 4 metrics, the tags, the 2 artifacts, and a model that loads with `mlflow.pyfunc.load_model` and predicts with the right row count.
  - `test_baseline_run_logs_metrics_without_model`: `holdout_wape == baseline_holdout_wape`.
  - `test_drop_feature_removes_it_from_params_and_model_input`.
  - `test_unreachable_server_exits_with_start_command`: URI `http://127.0.0.1:9` gives `SystemExit` with stderr containing `mlflow server` (Review Focus #1).
  - `test_rerun_is_reproducible_and_creates_new_run`: two runs, different IDs, equal `holdout_wape` (Review Focus #4).
  - `test_missing_months_are_named`: `--holdout-month 2030-01` gives `SystemExit` with stderr containing `2030-01`.
- [ ] **Step 2:** FAIL. Implement. PASS. Run the whole suite. Commit `feat: train and track baseline and boosted models with MLflow`.

### Task 4: Real runs and the Chapter 3 guide

**Files:** Create `docs/chapters/03-train-and-track.md`. Modify `README.md`, `CLAUDE.md`, and the spec (§4 model, §12 decision).

- [ ] **Step 1:** Start the server in the background. Run `--model baseline`, then the default `hgb`, then one variant (`--max-leaf-nodes 15`) and one `--drop-feature lag_168h`. Record real WAPE, MAE and RMSE, training time, and the permutation importance order.
- [ ] **Step 2:** Check each guide experiment by running it, including stopping the server and running `train` to see the message.
- [ ] **Step 3:** Write the guide in the standard 4-part template, with a real results section. Cover:
  - Concept: model vs training vs inference; time-based splits and why not random; baselines; WAPE vs MAE vs RMSE; Poisson loss for counts with 62% zeros; gradient boosting (analogy: a relay of forecasters, each fixing the last one's mistakes).
  - Concept: experiment tracking (analogy: a lab notebook that writes itself); MLflow architecture (client → tracking server → backend store + artifact store); runs, params, metrics, artifacts, signatures, datasets.
  - Concept: reproducibility (git commit, data window, `uv.lock`, `random_state`).
  - Hands-on: two terminals; comparing runs in the UI; 3 verified experiments.
- [ ] **Step 4:** Update README (chapter row, how to run), CLAUDE.md (server command, model choice) and the spec. Commit `docs: chapter 3 guide with real training results`.
