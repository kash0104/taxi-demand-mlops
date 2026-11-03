# Chapter 6: Schedule the Monthly Cycle (Airflow + Docker Compose) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the whole system in Docker: MLflow, the forecast API, and Airflow. An Airflow DAG performs one month of the replay end-to-end: ingest the month, `dbt build`, train with that month as the exam, promote by rule, then reload the API. Replaying history is an Airflow **backfill**. Ship a Chapter 6 guide for non-technical readers.

**Architecture:**
- **One image, `taxi-mlops`,** built `FROM apache/airflow:3.3.2-python3.12`. The project's libraries go in their own venv at `/opt/taxi-venv` (`uv sync --frozen --no-install-project --no-dev`), separate from Airflow's own Python, so the two never fight over versions.
- **The project folder is bind-mounted at `/opt/project`.** Data, MLflow store, dbt and code are shared with the host, so earlier runs, versions and the warehouse carry straight over.
- **Three services** in `docker-compose.yml`:
  - `mlflow`: same SQLite store and artifact folder as before
  - `api`: uvicorn
  - `airflow`: `airflow standalone`
- **The DAG** `airflow/dags/taxi_monthly_cycle.py` chains 5 `BashOperator` tasks that call the existing CLIs with the venv's Python. Month = the run's logical date (`YYYY-MM`).

**Tech Stack:** Docker Compose, Apache Airflow 3.3.2 (standalone, SimpleAuthManager with all-admins for local learning), apache-airflow-providers-standard (bundled), existing project CLIs.

**Spec:** `docs/superpowers/specs/2026-10-27-taxi-demand-mlops-design.md` (§6 monthly replay, §12 carry-overs into Chapter 6)

## Global Constraints

- No changes to how the project's own code computes anything. The DAG only orchestrates existing commands.
- **Published host ports are configurable:** `${MLFLOW_PORT:-5050}`, `${API_PORT:-8000}`, `${AIRFLOW_PORT:-8080}`. Inside the network, services use `mlflow:5050` and `api:8000`.
- **One MLflow server at a time** on `mlflow/mlflow.db`. The guide tells Kashyap to stop the local MLflow, API and `dbt docs serve` before `docker compose up`. (While building, Claude uses alternate ports only.)
- **Git inside containers:** `safe.directory` is set through `GIT_CONFIG_*` env vars, so `git_state` works and promotion's clean-code rule applies. **The repo must be committed before a run**, otherwise every promotion is correctly rejected as uncommitted code.
- **DAG settings:** `schedule="@monthly"`, `start_date=2024-02-01`, `end_date=2025-12-31`, `catchup=False` (nothing runs just because the DAG was unpaused), `max_active_runs=1` (months in order), `retries=0`.
- **Tasks**, in order:
  1. `ingest_month`
  2. `dbt_build`
  3. `train` (`--holdout-month {{ logical_date | ds[:7] }}`)
  4. `promote` (the latest model run)
  5. `reload_api` (`curl -fsS -X POST http://api:8000/reload`)
- `.dockerignore` excludes `data/`, `mlflow/`, `.venv/`, `.git/`, `dbt/target/`, `dbt/logs/`, `.dashboard/` and `.superpowers/`. The build context should be a few MB, not GBs.
- **Downloads:** each replayed month downloads one TLC file (~50 MB). These are within the approved design (36 files ≈ 2 GB by Chapter 8). Verification here runs 2024-02 (and 2024-03 if time allows).

## Review Focus

1. A month whose file isn't published, or whose download fails → the `ingest_month` task fails with the clear CLI error, and nothing downstream runs.
2. Uncommitted changes in the repo → `promote` rejects with "code wasn't committed" instead of silently promoting.
3. Running the same month twice (Airflow "clear") → ingest is skipped ("already present"), dbt is idempotent, and promote reuses or decides consistently.
4. The API is down when `reload_api` runs → the task fails visibly; the registry change has still happened (documented).
5. Host port already in use → `docker compose up` errors clearly; the guide shows how to check and free ports.

---

### Task 1: Image and Compose (MLflow + API in containers)

- [ ] Write `Dockerfile`, `.dockerignore` and `docker-compose.yml` (services `mlflow` and `api`; `airflow` added in Task 2).
- [ ] Build. Run `MLFLOW_PORT=5150 API_PORT=8100 docker compose up -d mlflow api`. Verify:
  - `/health` on both
  - the API's `/model-info` reports v3, so the existing registry is visible through the container
  - a forecast for JFK at 18:00 returns 275.6
- [ ] Verify MLflow's host-allowlist accepts `Host: mlflow:5050` from the API container, and adjust `--allowed-hosts` if it doesn't.
- [ ] Commit `feat: run MLflow and the forecast API in Docker Compose`.

### Task 2: Airflow and the monthly DAG

- [ ] Add the `airflow` service: `standalone`, the DAGs folder at `/opt/project/airflow/dags`, no example DAGs, all-admins auth, and the `API_URL` env var.
- [ ] Write `airflow/dags/taxi_monthly_cycle.py` as specified.
- [ ] Verify: `airflow dags list-import-errors` is empty; `airflow tasks list taxi_monthly_cycle` shows the 5 tasks in order.
- [ ] Commit `feat: monthly Airflow DAG — ingest, dbt build, train, promote, reload`.

### Task 3: Run a month for real, then write the guide

- [ ] Commit everything (clean tree). Run the 2024-02 month with `airflow dags test`, or a backfill of 2024-02-01 → 2024-02-01. Record:
  - each task's duration and output: download, `dbt build` count, train WAPE vs baseline, promote verdict
  - the API's new forecast window (1 March 2024)
- [ ] Re-run the same month to check it's safe to repeat. Try a month that hasn't been published to check the failure path.
- [ ] Verify the Airflow UI (grid view, task logs) in the browser pane.
- [ ] Write `docs/chapters/06-schedule-the-monthly-cycle.md` in the non-technical structure: Docker and containers, Compose, Airflow (DAG, task, run, logical date, backfill), how the month flows through the five tasks, ports, and the clean-git requirement.
- [ ] Update README, `CLAUDE.md` and spec §12. Commit.
