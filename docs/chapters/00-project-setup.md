# Chapter 0 — Project setup

**Goal of this chapter:** understand what MLOps is, what we're building, and how the project is laid out. You'll leave with a working Python environment and a passing test suite.

---

## 1. Concept

### What is MLOps?

**MLOps** (Machine Learning Operations) is the set of practices that get a model from a notebook into production and keep it working there.

You already know DevOps: code changes, CI/CD (Continuous Integration / Continuous Delivery) tests and ships it. MLOps is DevOps with two extra things that change underneath you:

| Thing that changes | DevOps has it? | MLOps has it? |
|---|---|---|
| **Code** | ✅ | ✅ |
| **Data** — the world shifts, so last year's patterns stop being true | ❌ | ✅ |
| **Model** — a file produced *from* code + data, which goes stale | ❌ | ✅ |

> **Analogy:** a weather forecaster. Writing the forecasting method once is the easy part. The hard part is that the climate keeps shifting, so you need to keep checking your forecasts against what actually happened, notice when you're getting worse, re-learn from recent weather, and only switch to the new method if it's genuinely better. That checking-and-relearning cycle *is* MLOps.

### What we're building

A system that forecasts **NYC yellow-taxi pickups per zone per hour, one day ahead**, and keeps itself healthy as new data arrives each month.

```
 new month of taxi data
        │
        ▼
 build features (dbt)  ──►  how did the live model do on this month?  ──►  has the data drifted?
                                          │                                     │
                                          └──────────────┬──────────────────────┘
                                                         ▼
                                             retrain needed? ── no ──► keep current model
                                                         │ yes
                                                         ▼
                                    train a "challenger" model, compare with the "champion"
                                                         │ better?
                                                         ▼
                                    promote it in the registry ──► the API serves it
```

Airflow runs this cycle once per month. We replay 2024–2025 month by month, so you can watch the system react to real changes in New York.

### The tools, and why each one is here

| Concern | Tool | Why this one |
|---|---|---|
| Warehouse | **DuckDB** | A laptop-sized Redshift. Reads Parquet files in place. No server. |
| Features | **dbt** | Feature pipelines *are* data pipelines. This is where your data engineering shows. |
| Experiments + model registry | **MLflow** | The most widely used open-source MLOps platform. Records every training run and versions every model. |
| Serving | **FastAPI** | A small, fast Python web API framework. |
| Orchestration | **Airflow** | Runs the monthly cycle. Same tool as MWAA (Amazon Managed Workflows for Apache Airflow). |
| Drift detection | **Evidently** | Compares this month's data with a reference and flags what changed. |
| Python environment | **uv** | Fast package manager with a lockfile — see below. |

### Why a lockfile matters (reproducibility)

A model is the product of **code + data + library versions**. Change any one and you can get a different model. If you can't recreate how a model was built, you can't debug it, audit it, or trust it.

`uv.lock` records the *exact* version of every library (including libraries your libraries depend on). Anyone who runs `uv sync` gets an identical environment. This is the first MLOps principle in the project: **make everything reproducible.**

---

## 2. Code walkthrough

### Repo layout

```
.
├── pyproject.toml       # project definition: name, Python version, dependencies
├── uv.lock              # exact versions of every dependency (commit this!)
├── .python-version      # tells uv to use Python 3.12
├── src/taxi_mlops/      # our Python package
│   └── config.py        # every path, URL and date window — one place
├── tests/               # pytest tests
├── dbt/                 # (Chapter 2) the feature pipeline
├── data/                # downloaded files + DuckDB warehouse — git-ignored
└── docs/chapters/       # these guides
```

### `pyproject.toml`

- `requires-python = ">=3.12,<3.13"` pins the Python version range.
- `dependencies` lists what the project needs at runtime: `duckdb`, `dbt-core`, `dbt-duckdb`.
- `[dependency-groups] dev` holds tools only developers need: `pytest`.
- `[tool.uv.build-backend] module-name = "taxi_mlops"` — the project is called `taxi-demand-mlops`, but we import it as `taxi_mlops` (shorter).

### `src/taxi_mlops/config.py`

Every path and every "magic value" lives here:

- `PROJECT_ROOT` — computed from the file's own location, so the code works no matter which folder you run it from.
- `DATA_DIR`, `RAW_DIR`, `PEEK_DIR`, `WAREHOUSE_PATH` — where files go.
- `TRIP_URL_TEMPLATE`, `ZONES_URL` — where NYC publishes the data.
- `HISTORY_START/END` (2023) — the data the first model learns from.
- `REPLAY_START/END` (2024–2025) — the months we replay one at a time.

**Why one config file?** When the AWS version of this project moves data to S3, only this file changes. Scattered paths are how pipelines break silently.

### `src/` layout

The package lives in `src/taxi_mlops/`, not at the root. This forces tests to import the *installed* package, the same way production would, so a test can't accidentally pass because of a stray file in the current folder.

### `tests/test_config.py`

Three small tests: the project root really contains `pyproject.toml`, all data paths sit under `data/`, and the URL template produces the right file name.

---

## 3. Hands-on

Run these yourself from the project folder.

```bash
uv sync
```
Creates `.venv/` and installs the exact versions from `uv.lock`.

```bash
uv run pytest -v
```
Expect: every test passes. (Chapter 0 alone adds 3 tests; later chapters add more, so the count grows.)

```bash
uv run python -c "from taxi_mlops import config; print(config.RAW_DIR)"
```
Expect: a path ending in `data/raw`.

### Try this

1. **Prove reproducibility.** Delete the environment and rebuild it:
   ```bash
   rm -rf .venv
   uv sync
   uv run pytest
   ```
   Same versions, same result. Now open `uv.lock` and search for `name = "duckdb"` to see the pinned version.
2. **Break a test on purpose.** In `config.py`, change `"raw"` to `"../raw"` in `RAW_DIR`. Run `uv run pytest`. Which test fails, and why does it matter that raw data stays inside `data/`? Change it back.
3. **See what's ignored.** Run `git status`. Why does `data/` never show up? (Hint: `.gitignore`. Large data never goes in git.)

---

## 4. Check yourself

<details>
<summary>1. What are the three things that change in MLOps, compared with two in DevOps?</summary>

Code, data, and the model. Data changes because the world changes; the model changes because it's retrained on new data.
</details>

<details>
<summary>2. Why is a lockfile an MLOps concern, not just a Python housekeeping detail?</summary>

A model depends on code + data + library versions. Without pinned versions you can't reproduce how a model was built, so you can't debug, audit or trust it.
</details>

<details>
<summary>3. What is the "champion/challenger" pattern in one sentence?</summary>

The current production model (champion) is only replaced by a newly trained model (challenger) if the challenger is measurably better on the same test data.
</details>

<details>
<summary>4. Why does all path configuration live in one file?</summary>

One place to change when storage moves (e.g. local disk → S3), and no silent breakage from paths scattered across scripts.
</details>

<details>
<summary>5. Why is the package under <code>src/</code>?</summary>

So tests import the installed package rather than whatever happens to be in the current folder. Tests then match how production imports the code.
</details>

---

**Next:** [Chapter 1 — Get the data, explore it](01-get-the-data.md)
