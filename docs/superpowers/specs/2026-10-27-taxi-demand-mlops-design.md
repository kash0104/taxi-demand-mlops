# Taxi Demand MLOps — Design

Date: 2026-10-27
Owner: Kashyap Vadhel

Legend: **[Kashyap]** = decided by Kashyap. **[Claude's call]** = default chosen by Claude, open to change.

---

## 1. Intent and why

Kashyap is a senior data engineer (AWS, dbt, Redshift, Python) with basic ML experience. They want to:

1. **Learn MLOps hands-on** — understand every piece theoretically *and* practically. **[Kashyap]**
2. **Build a portfolio piece** that shows they can take a model from training to production and keep it healthy. **[Kashyap]**

The platform must be **open source** (MLflow or similar). **[Kashyap]**

A separate LLM-focused project follows this one. It is out of scope here. **[Kashyap]**

The story the finished project should tell: *"a data engineer who can run the full ML lifecycle"* — not *"a beginner data scientist."* **[Claude's call]**

## 2. Who writes what — the learning format

- **Claude writes all the code.** Kashyap does not write code; they read, run, and understand it. **[Kashyap]**
- The project is built as **chapters**. Each chapter ships with a markdown guide in `docs/chapters/NN-<name>.md` containing: **[Kashyap approved the shape; details Claude's call]**
  1. **Concept** — what problem this stage solves, plain English, with an analogy. Acronyms defined on first use.
  2. **Code walkthrough** — what each file does and *why it is written that way*. Points at specific files/lines.
  3. **Hands-on** — commands Kashyap runs themselves, UIs to open (MLflow, Airflow), and 2–3 "try this" experiments (change a setting, break something on purpose, observe).
  4. **Check yourself** — 4–6 interview-style questions with answers hidden in `<details>` blocks.
- Chapters are delivered **one at a time**. After each chapter Kashyap works through it; the next chapter starts when they say so. **[Claude's call]**
- Each chapter must leave the project in a **working, runnable state**.

## 3. Goals, non-goals, anti-goals

**Goals**
- A closed MLOps loop that runs on its own: new month of data → features → evaluate live model → detect drift → retrain → compare → promote only if better → serve.
- Every component is something Kashyap can explain in an interview.
- Runs entirely on Kashyap's laptop, free.
- A portfolio-ready README: problem, architecture diagram, results chart, how to run.

**Non-goals**
- LLM / GenAI work (next project).
- Real-time / streaming data.
- Kubernetes, cloud deployment, auth, multi-user setup.
- Sophisticated forecasting (deep learning, hierarchical forecasting). The model is deliberately simple.

**Anti-goals** (would be a failure even if it technically works)
- Kashyap can run it but can't explain it.
- A pile of tools wired together with no clear reason for each.
- Code too clever to read. Prefer plain, linear code over abstractions.
- A loop that's only "simulated" by hand-editing — the replay must be driven by the scheduler.

## 4. The ML problem

**[Kashyap: NYC taxi demand forecasting]**

- **Target:** number of yellow-taxi pickups per **taxi zone** per **hour**.
- **Framing — day-ahead forecast** **[Claude's call]**: every feature uses only hours that started at least 24 hours before the target hour, so a forecast made at midnight covers the whole coming day (e.g. lag-24h, lag-168h/same hour last week, rolling 7-day mean ending 24h earlier, hour of day, day of week, holiday flag, zone ID). Business story: *"how many cabs should each zone expect tomorrow, hour by hour?"*
- **Model:** gradient-boosted trees with a Poisson objective (suits count data) — scikit-learn `HistGradientBoostingRegressor(loss="poisson")`. **[Claude's call]** (Originally LightGBM; changed in Chapter 3 — see §12 #12.)
- **Baseline:** seasonal naive — "same zone, same hour, one week ago." Every model must beat it. Teaches "is the model actually good?" **[Claude's call]**
- **Metrics:** primary **WAPE** (Weighted Absolute Percentage Error = sum of absolute errors ÷ sum of actuals — comparable across months with different volumes). Also log MAE and RMSE. **[Claude's call]**

## 5. Data

- **Source:** NYC TLC (Taxi & Limousine Commission) Trip Record Data — monthly Yellow Taxi Parquet files, public, no account needed.
  - Trips: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_YYYY-MM.parquet` (~50–60 MB, ~3M rows per month)
  - Zones: `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`
- **Window** **[Claude's call]**:
  - **2023-01 → 2023-12** — initial training data (the "history" the first model learns from).
  - **2024-01 → 2025-12** — replayed one month at a time by the scheduler (24 cycles).
  - This window includes a real-world shift: **Manhattan congestion pricing started 5 January 2025**. It *may* surface as drift, but this is not guaranteed — the charge is a small per-trip surcharge, and the model only sees pickup counts.
  - **Chapter 1 checks this early** **[Claude's call]**: compare Jan 2025 vs Jan 2024 pickups per zone (congestion-zone zones vs the rest). The result sets expectations before Chapters 7–8 are built.
  - If the effect is flat, the project **reports what actually happened** (default — see open questions). No synthetic shifts.
- Total download ≈ 36 files ≈ 2 GB. Raw files stay local and are git-ignored.
- No personal data in this dataset (no customer IDs), so no hashing needed.

## 6. Architecture

```
  NYC TLC monthly parquet
          │  (ingest one month)
          ▼
  ┌──────────────────────┐
  │ DuckDB + dbt         │  raw → clean → prod
  │ prod: fct_zone_hour_demand, mart_demand_features
  └──────────┬───────────┘
             │
   ┌─────────┴───────────────────────────────┐
   ▼                                         ▼
 Evaluate champion on new month        Drift check (Evidently)
 (WAPE vs baseline, logged to MLflow)  reference = same month last year
   │                                     current  = new month
   └──────────────┬──────────────────────────┘
                  ▼
        Retrain decision (simple rules)
                  │ yes
                  ▼
        Train challenger (rolling window) ──► MLflow tracking
                  │
                  ▼
        Compare challenger vs champion on the same holdout
                  │ better
                  ▼
        MLflow Registry: move alias @champion ──► FastAPI serves @champion

  Airflow runs this whole cycle once per (simulated) month.
```

### Components

| Concern | Tool | Notes |
|---|---|---|
| Storage / warehouse | **DuckDB** (single file) | Local stand-in for Redshift. |
| Feature pipeline | **dbt Core + dbt-duckdb** | Kashyap's strength — makes their DE background visible. |
| Experiment tracking & model registry | **MLflow** (3.x) | Registry uses **aliases** (`@champion`, `@challenger`), not the deprecated stages. |
| Serving | **FastAPI** | Loads `models:/taxi_demand@champion`. Picks up a newly promoted model without a rebuild. |
| Orchestration | **Apache Airflow** (3.x) | **[Claude's call]** over Prefect: maps directly to MWAA (Amazon Managed Workflows for Apache Airflow), so it carries over to client work. |
| Drift detection | **Evidently** | HTML reports logged to MLflow as artifacts. |
| Packaging | **Docker Compose** | Introduced in Chapter 6. Earlier chapters run directly via `uv`. |
| Python env | **uv**, Python **3.12** | Already installed on Kashyap's Mac. |

### The monthly replay

**[Claude's call]** The replay is driven by **Airflow's own scheduling**: the DAG is `@monthly` from 2024-01 to 2025-12 with catch-up enabled and one active run at a time. Each run processes the month given by its data interval. "Replaying history" is literally an Airflow backfill — this teaches Airflow's data-interval concept, which matters on MWAA.

### Retrain and promotion rules **[Claude's call]**

- **Performance is the primary trigger** (forecasting gets ground truth within a month, so we can measure accuracy directly): retrain when champion WAPE on the new month is worse than its training-time WAPE by more than a threshold (start at 10% relative, configurable).
- **Drift is the secondary trigger:** retrain when Evidently flags dataset drift on the new month.
- **Drift reference = the same calendar month one year earlier**, not the whole training window. Comparing December against a 12-month average would flag "drift" every month just from seasonality, making the rule fire constantly and teaching nothing.
- **Train** on a rolling window of the most recent 12 months.
- **Promote** the challenger only if its WAPE beats the champion's on the same most-recent-month holdout **and** beats the seasonal-naive baseline. Otherwise keep the champion and record why.
- Every decision (retrain yes/no, promote yes/no, reason) is logged to MLflow so the history is auditable.

### Monitoring view **[Claude's call]**

No extra dashboard tool. Champion WAPE per month is logged to MLflow as a metric with `step = month index`, so MLflow's own charts show performance over time. Evidently HTML reports are MLflow artifacts. The final chapter produces one static chart (WAPE over 24 months, retrain/promotion events marked) for the README.

## 7. Chapters

| # | Chapter | Main tool | Runnable outcome |
|---|---|---|---|
| 0 | Project setup | uv | `uv run` works; repo layout explained |
| 1 | Get the data, explore it | DuckDB | Download 2023 + first replay month; explore demand patterns with SQL; congestion-pricing check (Jan 2025 vs Jan 2024) |
| 2 | Build features | dbt | `dbt build` produces `fct_zone_hour_demand` and `mart_demand_features`, tests pass |
| 3 | Train & track experiments | MLflow | Baseline + gradient-boosted runs visible in MLflow UI with params, metrics, artifacts |
| 4 | Version & promote models | MLflow Registry | Registered model with `@champion` alias; promotion script with rules |
| 5 | Serve predictions | FastAPI | `curl` returns a forecast for a zone + hour; `/model-info` shows version |
| 6 | Schedule the monthly cycle | Airflow + Docker Compose | One month runs end-to-end as a DAG; all services in Compose |
| 7 | Detect drift | Evidently | Drift report per month in MLflow; retrain rule uses it |
| 8 | Close the loop | All | Full 24-month backfill runs; README chart shows drift + retrains |
| 9 | How this maps to AWS (theory only) | — | Table + diagram: SageMaker Managed MLflow, MWAA, ECS/Fargate, S3, Redshift — useful for client conversations |

## 8. Constraints and conventions

From Kashyap's standards:
- dbt layers named **`raw` → `clean` → `prod`**. `clean` = rename, cast, deduplicate only — no business logic (filtering bad trips belongs in `prod`).
- `unique` + `not_null` tests on every primary key (composite keys via a combined-column test).
- YAML docs for every `prod` model and column.
- Source freshness: TLC data is historical and replayed, so wall-clock freshness doesn't apply. **[Claude's call]** Replace with a dbt test that the replayed month's rows exist and fall inside that month. Document why in Chapter 2.
- No comments in code unless the *why* is non-obvious (the chapter guides carry the explanation instead).
- Don't over-engineer: no abstractions, plugins, or config frameworks beyond what a chapter needs.
- Small, focused commits, conventional commit messages.
- Python tests (pytest) for the decision logic: retrain rule, promotion rule, metric calculation.

## 9. Environment

- Apple M5 Mac, 16 GB RAM, 10 cores, ~278 GB free.
- `uv` 0.13 and Python 3.12 available. Docker Desktop installed but **not running** today — needed from Chapter 6.
- Everything runs locally, no cloud costs.
- `gh` CLI not installed; Kashyap pushes to GitHub themselves when ready.

## 10. Left to the builder

- Exact repo layout and file names.
- Exact library versions (pin them; prefer latest stable).
- Exact feature list beyond the ones named, and model hyperparameters (keep a small, explainable set).
- How the API gets features for a request (must not conflict with DuckDB's single-writer lock while Airflow is writing — e.g. read a small exported "latest features" file).
- Airflow deployment mode inside Compose (simplest that works on a 16 GB Mac).
- MLflow backend store (SQLite is fine) and artifact store (local volume).

## 11. Open questions (defaults in use)

| Question | Default |
|---|---|
| Deploy to AWS too? | No — local only; Chapter 9 is a theory mapping to AWS. |
| Permanent repo location / GitHub name | **Resolved:** `~/Projects/taxi-demand-mlops` (moved 2026-10-27, before Chapter 3). |
| Congestion-pricing effect turns out flat? | **Resolved — not flat.** Jan 2024→Jan 2025: +17% total, Yellow Zone +16%, Boro Zone +73%, Airports flat, vs −3% total in the normal year before. The shift is real but *upward* — opposite to the naive guess. Plan unchanged. |

## 12. Decisions made while building Chapters 0–7

Calls Claude made on Kashyap's behalf during implementation, each with what it costs if wrong. Review and overrule any of them.

| # | Decision | Why | Cost if wrong |
|---|---|---|---|
| 1 | dbt-core pinned `>=1.11.16,<1.12` | 1.12 needs `dbt-core-experimental-parser`, whose source build hangs on install here | Miss 1.12 features we don't use; revisit when a wheel ships |
| 2 | Team naming convention: `stg_tlc__yellow_trips`, `stg_tlc__taxi_zones`, `fct_zone_hour_demand`, `mart_demand_features`; surrogate keys `*_sk`; `pickup_hour_at`. Folders stay `raw/clean/prod` | Kashyap's team standard, applied before anything consumed the names | Renames |
| 3 | `source_month` is text `YYYY-MM`, not a date | Matches `month` in prod and `file_month` in exploration; the naming convention reserves `_date` for dates | One cast |
| 4 | `stg_tlc__yellow_trips` and `stg_tlc__taxi_zones` are tables, not views | Trips: hashing 41M rows once per build instead of per test. Zones: a view keeps a relative CSV path and fails outside `dbt/` | ~1 GB disk |
| 5 | `cbd_congestion_fee` not carried into the clean layer | Absent from every pre-2025 file, so selecting it breaks the build; nothing uses it | Re-add when 2025 files arrive, if needed |
| 6 | De-duplicate over the full raw record; `trip_sk` = MD5 of the full record | Distinct on a subset of columns could merge genuinely different trips | See deferred item A |
| 7 | Extra tests beyond the plan: FK `relationships`, `accepted_values`, rolling-mean check (JFK only), spine check per month (also catches a missing zone), real schema-union test | Team test standard; the rolling-mean window is the easiest place for an off-by-one | None |
| 8 | `hourly_profile` ignores stray-dated trips | Each stray trip formed a one-trip hour and biased averages | None |
| 9 | Downloads verified before rename (Content-Length + Parquet `PAR1` markers), 60 s timeout, clean CLI errors | Python doesn't raise when a server closes early, so a truncated file was being kept forever; stalls would hang Airflow | None |
| 10 | **Serving horizon:** Chapter 5 extends `mart_demand_features` with rows for the 24 hours after the last arrived hour (`trips` null). Chapter 3 trains on `trips is not null` | Serving then uses the same dbt feature logic as training (no training/serving skew); spec §10 left API features to the builder | Redesign of one model in Ch5 |
| 11 | Project `CLAUDE.md` added | Team standard; lets future sessions pick up the conventions | None |
| 12 | **Model: scikit-learn `HistGradientBoostingRegressor` instead of LightGBM** (Chapter 3) | LightGBM and XGBoost both need `libomp` (`brew install libomp`, plus `libgomp` in Docker); sklearn is the same algorithm family with no system dependency. `pickup_zone_id` is numeric because sklearn's categorical support caps at 255 categories | `brew install libomp` + swap one class |
| 13 | MLflow **tracking server** from Chapter 3 (port 5050), not local files | Artifact URIs become `mlflow-artifacts:/…`, so Docker (Ch6) doesn't break old runs; mirrors SageMaker Managed MLflow | One extra terminal while learning |
| 14 | **Promote the evaluated model as-is** (no refit that includes the holdout month) (Chapter 4) | The champion is exactly the model that was tested; day-ahead lags already use the latest data | The champion's training data lags one month behind |
| 15 | **Rule adds two checks before the spec's:** committed code (`git_dirty=false`) and a fairness check (the champion must not have trained on the exam month) | Unreproducible models can't be audited; comparing on a month one model trained on is leakage | Stricter than spec §6 |
| 16 | **Audit trail = version tags (a version's first verdict is permanent; re-evaluations write `latest_*`, rollbacks `manual_*`) + `taxi-demand-promotions` experiment (one run per decision)** | First implementation let rollbacks and re-evaluations overwrite verdicts; caught on real runs / self-review and fixed test-first | One extra experiment |
| 17 | **Models declare their libraries** (`MODEL_REQUIREMENTS`: scikit-learn, skops, numpy, pandas) instead of MLflow inferring them | Inference started a slow subprocess per model (stalled tests on a busy machine) or copied the whole `uv.lock`; explicit is fast, lean, and works the same in Docker | Must update the list if the model's libraries change |
| 18 | **Serving (Chapter 5):** forecast rows live in `mart_demand_features` (`is_forecast`), and dbt `external` model `mart_forecast_features` writes them to `data/forecast_features.parquet`, which the API reads | One feature definition for training and serving (no skew); the API never locks the warehouse (dbt can rebuild while it runs) | Forecast horizon fixed at 24h after the last actual hour |
| 19 | **API reloads only on `POST /reload`** (no polling) — after every dbt build and promotion; resolves `@champion` to its exact version; checks model/file fit before swapping one frozen bundle; any failure keeps the old model (503) | Explicit, testable, no per-request dependency on MLflow; Chapter 6 runs dbt build → train → promote → reload | Someone must call reload |
| 20 | **Docker (Chapter 6): one image FROM apache/airflow:3.3.2-python3.12, project libraries in a separate venv, project folder bind-mounted** | Airflow and our libraries never clash; containers share data/MLflow/warehouse with the host so history carries over | Image 5.3 GB |
| 21 | **Replay = Airflow backfill with `catchup=False`, `max_active_runs=1`, month = logical date** | Replaying is deliberate and ordered (each month's challenger meets the previous month's champion) | Kashyap must start backfills |
| 22 | **DuckDB memory capped** (`DUCKDB_MEMORY_LIMIT`, 4GB / 3GB in Docker) | Uncapped dbt was OOM-killed inside Compose; DuckDB spills to disk past the cap | Slightly slower builds on very large months |
| 23 | **Replay safety (from the Chapter 6 review):** train's run ID handed to promote via XCom; `depends_on_past=True` with backfills using `--max-active-runs 1 --reprocess-behavior failed`; ports bound to 127.0.0.1; Airflow waits for MLflow only; restart policies | A month judges exactly its own model, months run in order and never skip a failure, nothing is exposed to the network, and the first champion can be created from scratch | Months must be replayed in order |
| 24 | **pandas pinned `>=2.3.3,<3`** (Chapter 7) | Evidently 0.7.23 (latest) imports `infer_dtype_from_object`, which pandas 3 removed; its metadata doesn't say so. All 119 tests pass on 2.3.3 and data fingerprints are unchanged (`851cd7a2c9c9d642` for 2024-06 under both) | Unpin when Evidently supports pandas 3; models logged before Chapter 7 record pandas==3.1.0, so MLflow prints a harmless mismatch warning when loading them |
| 25 | **Drift columns = the 4 demand columns** (`trips`, `lag_24h`, `lag_168h`, `rolling_mean_7d`); calendar columns excluded | Calendar columns differ only by how the weekdays fall (`day_of_week` scored 0.059–0.060 in Mar–Jun 2024); with all 9 columns, "half the columns drifted" would need a calendar column to drift | A purely calendar-driven change goes unflagged |
| 26 | **Drift = Evidently Wasserstein distance (normed) ≥ 0.05 per column; dataset drift = at least 2 of 4; reference = the same month a year earlier** | Measured on `trips`: score ≈ 0.003 per 1% change in demand (2024: +4% to +8% → 0.009 to 0.025), so 0.05 ≈ a 15% shift; the smoothed clue columns react more (normal-month peaks 0.026 / 0.031 / 0.037), so dataset drift can fire from roughly an 11–15% shift. Evidently's default 0.1 (~30%) would miss even Jan 2025 (+17.4% → 0.055, a `data/peek` look-ahead). KS p-values flag every month at ~190k rows | A judgement call; Jan 2025's preview sits just above it |
| 27 | **Monitoring = experiment `taxi-demand-monitoring`, one run per check-up**: params (month, reference, champion, settings), metrics at step = months since 2024-01, `decision`/`reason` tags, `drift_report.html` | Spec §6 monitoring view; a month's numbers, report and decision stay together | Runs made by hand share the experiment with Airflow's (told apart by the `triggered_by` tag: Airflow run ID or `by hand`) |
| 28 | **DAG: `monitor` → `retrain_or_skip` (`@task.branch`) → `train` → `promote` → `reload_api`, or straight to `reload_api`**; `reload_api` trigger rule `none_failed_min_one_success`; DAG param `force_retrain`; the image compiles bytecode | The API needs the new forecast rows every month; the branch refuses unexpected monitor output rather than guessing; operators need an override; compiled bytecode keeps an Evidently SyntaxWarning out of task logs | Image 6.4 GB (was 5.3) |
| 29 | **The performance check is skipped (not failed) when the champion trained on the month; MLflow-down errors point to `docker compose start mlflow` first; only "not found" means no champion (other registry errors raise)** | Re-running an old month would flatter the champion; the old advice would start a second server on `mlflow.db`; a registry outage must not trigger an uncompared retrain or promotion | A re-run month can only retrain on drift or force |

**Deferred (minor, not fixed):**

- A. `trip_sk` changes if the files' combined schema or relative path changes (e.g. when 2025 files arrive, or inside Docker). Nothing reads it yet. Fix: hash a fixed list of named, cast columns plus `source_month`.
- B. A missing month is reported only indirectly (as 44,184 lag mismatches). Fix: a "no gaps in arrived months" test that names the missing month.
- C. The `us_federal_holidays` seed has no YAML docs.
- D. (Ch3) Run names omit `min_samples_leaf`, so `--min-samples-leaf` variants share the default run's name.
- F. (Ch4) The `@champion` alias moves after the verdict tags are written; a crash in between would leave a version tagged "promoted" that isn't champion.
- G. (Ch4) If `search_runs` itself fails while finding the latest run, the message says "no training run with ID None".
- H. (Ch4) `--run-id` of a run that crashed after logging its model but before its metrics gives a KeyError traceback.
- E. (Ch3) A baseline run prints "0% less error than the baseline" (it compares with itself).
- I. (Ch7) No trip-volume (completeness) test. TLC's own September 2023 file is ~95% empty from the afternoon of 21 Sep to 24 Sep (both meter vendors). dbt zero-fills those hours, so every test passes, but it skews Sept 2023's lags, every training window that includes it, and the Sept 2024 drift reference (which drifted in all 4 columns, +28.5%). Fix: a dbt test flagging days far below their weekday norm (cf. a typical ≥95% completeness SLA).

**Carried into Chapter 5 (done):** the API resolves `@champion` to its version (never a hard-coded number) and loads that version; extend `mart_demand_features` with forecast rows for the 24 hours after the last arrived hour (decision #10); the champion's input signature is int64/bool/double (`load_features` casts).

**Carried into Chapter 4 (done):** return the logged model URI from `train.main`; filter promotion candidates on `params.model = 'hgb'` (baseline runs have no model); a `score(model, month)` helper so the champion can be re-scored on the challenger's holdout month; consider requiring `git_dirty = false` to promote.

**Carry into the Chapter 8 plan (found in Chapter 6):** monthly retrains use default settings (63 leaves) and keep losing to champion v3 (127 leaves) — retrain with the champion's hyperparameters. Promotion margin: in the June 2024 replay v11 beat v10 by 0.00007 WAPE (0.18636 vs 0.18643, ~0.04%) — decide whether `decide()` should require a minimum improvement so the champion doesn't change hands on noise.

**Carry into the Chapter 8 plan (found in Chapter 7):** the performance trigger can't tell a harder month from a worse model. July 2024 fired (+11.7%) while the baseline's error rose 31% (4th of July week), and the retrained v12 lost to the champion; consider judging the champion against the baseline on the same month instead of against its own exam score. Add the trip-volume test (deferred I) and decide how the monitor treats a broken reference month. Monitoring history starts June 2024 (by hand) / July 2024 (Airflow). January 2025's drift will be decided by the real pipeline (preview 0.055 vs threshold 0.05).

**Resolved in Chapter 6 (from the Chapter 5 review):** the dbt `external` model's warehouse view uses the relative path `../data/forecast_features.parquet` — query it only from `dbt/` (or set paths per container); `/reload` has no authentication (fine on localhost; note for Chapter 9); `tests/test_api.py` hand-copies the serving SELECT (keep in sync with `mart_forecast_features.sql`).

**Chapter 6 outcome of the earlier carry-overs:** explicit `train.main` argv — moot (tasks run CLIs in their own process); data-dir env var — moot (the bind mount keeps the same layout); passing the replay month to dbt + an "expected month arrived" test — still open (Chapter 8); incremental trips model — still open (watch build times). Original list:  pass the replay month to dbt as a variable and test that it arrived; make the data folder configurable by environment variable (for Docker); consider an incremental trips model if builds get slow (about 3× data by 2025-12).
