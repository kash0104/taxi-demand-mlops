# Chapter 3 — Train & track experiments (MLflow)

**Goal of this chapter:** train a real model on the features from Chapter 2, prove it beats a simple baseline, and record every training run, with its settings, data, code version, results and the model itself, so any result can be found, compared and reproduced later.

---

## 0. Start here: the whole chapter in plain English

### In one sentence

We **taught the computer to predict taxi demand**, checked whether its predictions are actually good, and **kept a record of every attempt**.

### Where this chapter fits

```
Chapter 1: downloaded 41 million taxi trips             (the raw facts)
Chapter 2: turned them into one row per zone per hour,  (the clues)
           e.g. "JFK, Tuesday 6pm: 367 trips;
                 same time yesterday: 299; last week: 373"
Chapter 3: used those clues to LEARN to predict trips   (the model)  ← this chapter
```

### The idea: a student and an exam

| Step | Plain English | In this project |
|---|---|---|
| 1. Split the data | Study material vs exam paper. Never let the student see the exam while studying. | Study = all of 2023. Exam = January 2024. |
| 2. Set a bar to beat | Before hiring a forecaster, check they beat the lazy answer "it'll be like last week". | The **baseline** copies last week's number. |
| 3. Train | The student studies 2023 and learns patterns: busier at 6pm, quieter at 4am, similar to yesterday… | The **model** studies 2,253,647 zone-hours in about 9 seconds. |
| 4. Mark the exam | Compare each forecast with what really happened. | Score = **WAPE**: how wrong we were, as a % of all demand. |

We *had* January's real numbers, but we **hid them from the model** during training. That's why January is called the **holdout**: data held back as an answer key, so the test is fair.

**Each January hour is predicted one day ahead,** using real data up to the day before. To predict JFK on 20 January at 6pm, the model used the trips at JFK at 6pm on 19 January (`lag_24h`) and on 13 January (`lag_168h`). So it's like replaying January day by day: *"it's the night of the 19th; predict tomorrow."* This is called a **backtest**.

### What does a model's "training" look like?

The model learns a **tree of questions** from the data, like this one:

```
Was it busy this time yesterday?  (more than 200 trips)
 ├─ yes → Is it evening?  (after 5pm)
 │         ├─ yes → guess 340
 │         └─ no  → guess 260
 └─ no  → guess 15
```

One tree is crude. **Gradient boosting** builds 300 small trees in a row, each one fixing the mistakes of the ones before:

| Tree | What it adds | Running guess (actual = 367). The numbers are illustrative |
|---|---|---|
| 1 | a rough first guess | 300 |
| 2 | "rows like this were guessed too low": add 30 | 330 |
| 3 | another small correction | 345 |
| … | … | … |
| 300 | a tiny final correction | ≈ 363 |

### Three different kinds of input (don't mix them up)

| Input | Question it answers | Our example | How to change it |
|---|---|---|---|
| **Data window** | *Which months* does it study, and which is the exam? | study Jan–Dec 2023, exam Jan 2024 | `--holdout-month` |
| **Features** | *Which clues* does it look at? | the 8 columns in `config.py` | `--drop-feature` |
| **Hyperparameters** | *How* does it learn? | 300 trees, learning rate 0.1, 63 leaves | `--max-iter`, `--learning-rate`, `--max-leaf-nodes` |

The **forecast horizon** ("one day ahead") isn't a setting. It comes from the features: every clue looks back at least 24 hours. To forecast a week ahead, you'd change the features in dbt, not a training parameter.

### What I ran, and what happened inside

The command, run from `~/Projects/taxi-demand-mlops`:
```bash
uv run python -m taxi_mlops.train
```

| # | What happens | Code | Real result |
|---|---|---|---|
| 1 | Is the MLflow server running? | [train.py:138](../../src/taxi_mlops/train.py#L138) | yes |
| 2 | Pick the exam month and the study months | [train.py:141-145](../../src/taxi_mlops/train.py#L141-L145) | exam = Jan 2024, study = Jan–Dec 2023 |
| 3 | Fetch the rows from the warehouse | [train.py:146-147](../../src/taxi_mlops/train.py#L146-L147) | 2,253,647 study rows, 195,672 exam rows |
| 4 | Open a new page in the MLflow notebook (a **run**) | [train.py:159](../../src/taxi_mlops/train.py#L159) | |
| 5 | Train: build the 300 trees | [train.py:96](../../src/taxi_mlops/train.py#L96) | 9 seconds |
| 6 | Sit the exam: predict every January zone-hour | [train.py:189](../../src/taxi_mlops/train.py#L189) | 195,672 predictions |
| 7 | Mark it, and record the scores | [train.py:203-204](../../src/taxi_mlops/train.py#L203-L204) | WAPE 0.217 (baseline 0.277) |

### How the features get to the model: five hops

1. **Defined once:** [config.py:23](../../src/taxi_mlops/config.py#L23). `FEATURES = [...]` holds the 8 column names; `TARGET = "trips"`.
2. **Optionally one is removed:** [train.py:136](../../src/taxi_mlops/train.py#L136). `features = [f for f in FEATURES if f not in args.drop_feature]`.
3. **Fetched from the warehouse:** [features.py:51-57](../../src/taxi_mlops/features.py#L51-L57). `select <those columns> from prod.mart_demand_features`.
4. **Handed to the model:**
   - Training: `model.fit(train[features], train[TARGET])`, i.e. the clue columns and the answer.
   - Exam: `model.predict(holdout[features])`.
5. **Written into MLflow:** [train.py:166](../../src/taxi_mlops/train.py#L166). `"features": ",".join(features)` is the `features` parameter you see in the UI. You don't type anything into MLflow; the code reports to it.

### What the score means: a tiny example

Imagine the exam had only 3 zone-hours:

| Zone-hour | Actual | Guessed | Miss |
|---|---|---|---|
| JFK, 6pm | 360 | 350 | 10 |
| Midtown, 9am | 100 | 120 | 20 |
| Staten Island, 3am | 0 | 1 | 1 |
| **Total** | **460** | | **31** |

- **WAPE** = total miss ÷ total actual = 31 ÷ 460 = **0.067**: "we're off by 6.7% of all demand".
- **MAE** = average miss = 31 ÷ 3 = **10.3 trips**.
- **RMSE** = √((10² + 20² + 1²) ÷ 3) = **12.9**. It's bigger than MAE because squaring makes the 20-trip miss count extra. When RMSE is much bigger than MAE, a few big misses are hiding among small ones.

### Baseline vs our model: same exam, two students

| | How it answers each question |
|---|---|
| **Baseline**, the lazy student | "Whatever happened at this exact hour last week." No learning at all. |
| **Our model**, the trained student | It studied 2023 and uses all 8 clues. |

Three real JFK questions from the exam:

| JFK, January 2024 | Real answer | Baseline's guess | Model's guess |
|---|---|---|---|
| 10 Jan, 12:00 | 137 | 166 (off by 29) | 168 (off by 31) |
| 10 Jan, 18:00 | 221 | 300 (off by 79) | **277 (off by 44)** |
| 12 Jan, 18:00 | 308 | **302 (off by 6)** | 298 (off by 10) |

The model doesn't win every question. What counts is the total over all 195,672:

| | Baseline | Our model |
|---|---|---|
| Total real trips in January | 2,952,588 | 2,952,588 |
| Total of all misses | 817,258 | **640,587** |
| **WAPE** = misses ÷ real trips | **0.277** | **0.217** |

The model missed by 176,671 fewer trips: **22% less error**. Without the baseline, "0.217" would mean nothing on its own. A score only means something compared with the simplest alternative.

### Questions people usually ask

**Q: Did each run use different features?**
No. Most runs used the same 8. Only the "without …" runs dropped one (`--drop-feature`). The others changed a *setting* (e.g. `--max-leaf-nodes 15`), or re-ran the same setup.

**Q: Why are there several runs with exactly the same name?**
They're the same settings re-run after code changes. All scored 0.217, which shows reproducibility: same data and settings give the same result. Only their `git_commit` tag differs.

**Q: Does the model compare its predictions with reality?**
No. The model only predicts. Our code (`metrics.py`) compares the predictions with the real January numbers and calculates the score.

**Q: Is it predicting next month or next year?**
Neither. It predicts **each zone, each hour, one day ahead**. January is just the month we grade it on.

**Q: Which model is it?**
scikit-learn's `HistGradientBoostingRegressor`:
- **Gradient Boosting:** many small trees, each fixing the last one's mistakes.
- **Regressor:** it predicts a number.
- **Hist:** it groups values into at most 255 buckets, for speed.

It's the same family as LightGBM and XGBoost.

The sections below go deeper into each idea.

---

## 1. Concept

### Model, training, inference

- A **model** is a function learned from data: features in, prediction out.
- **Training** is the learning step. The algorithm looks at 2.25 million past zone-hours (features plus the actual trips) and adjusts itself to predict `trips` well.
- **Inference** (or *scoring*) is using the trained model on new rows to get predictions. It's cheap and fast, and it's what the API does in Chapter 5.

### Split by time, never at random

To judge a model fairly, you test it on data it never saw while learning. The usual textbook move is a random 80/20 split. **For forecasting, that's leakage.**
- If random hours from January 2024 sat in the training set, the model would effectively have seen the future it's being tested on.
- Neighbouring hours are very similar, so its test score would flatter it.

We split **by time**, exactly like reality:

```
 2023-01 ─────────────────────────────── 2023-12 │ 2024-01
 ◄──────────── train: 12 months ───────────────► │ holdout
```

The **holdout** month is the latest month in the warehouse. The model trains on the 12 months immediately before it. `features.training_window` refuses to run if any of those 12 months is missing, so a model never silently trains on a shorter or gappy history.

### A baseline first

A **baseline** is the dumbest forecast that's still sensible. Ours is **seasonal naive**: "same zone, same hour, one week ago" (`lag_168h`). It costs nothing to compute, and it's surprisingly good, because taxi demand repeats weekly.

> **Analogy:** before hiring a forecaster, check they beat "it'll be like last week". If they can't, you don't need them.

Every model must beat the baseline on the same holdout, or it isn't worth deploying. Chapter 4 turns that into a hard promotion rule.

### Measuring error: WAPE, MAE, RMSE

| Metric | Formula, in words | Reads as | Why we log it |
|---|---|---|---|
| **WAPE** (Weighted Absolute Percentage Error) | total absolute error ÷ total actual trips | "we're off by X% of all demand" | **Primary.** Comparable across months with different volumes. Easy to say to a business person. |
| **MAE** (Mean Absolute Error) | average of \|actual − predicted\| | "off by N trips per zone-hour on average" | Intuitive units |
| **RMSE** (Root Mean Squared Error) | √(average of squared errors) | like MAE, but big misses count much more | Flags models that are mostly fine but occasionally very wrong |

Why not plain percentage error (MAPE)? 62% of zone-hours have **zero** trips, and you can't divide by zero. WAPE divides by *total* demand instead, so zeros are fine.

### The model: gradient-boosted trees

A **decision tree** asks yes/no questions ("is `lag_24h` > 120?", "is it after 6pm?") and ends in a prediction. One tree is crude. **Gradient boosting** builds hundreds of small trees in sequence, each one trained to fix the errors of all the trees before it.

> **Analogy:** a relay of forecasters. The first makes a rough guess. The second studies only where the first was wrong and corrects that. The third corrects what's still wrong, and so on. 300 small corrections add up to a sharp forecast.

We use scikit-learn's `HistGradientBoostingRegressor`, the same algorithm family as LightGBM (it "bins" each feature into at most 255 buckets to train fast). It trains on 2.25 million rows in about 9 seconds.

*Why not LightGBM itself?* On this Mac, LightGBM and XGBoost both need an extra system library (`libomp`, via `brew install libomp`), and the same again inside Docker later. scikit-learn needs nothing extra. Swapping later is a small change: install `libomp`, swap the model class, and save it with MLflow's LightGBM support instead of its scikit-learn support.

**`loss="poisson"`** tells the model the target is a **count**:
- It can never be negative.
- Small counts are noisy.
- Most values here are 0 or small.

A normal ("squared error") loss can predict −3 taxis and treats a miss of 5 trips at a quiet zone the same as at JFK. Poisson loss fits count data like ours.

### Experiment tracking: the lab notebook that writes itself

You'll train many versions: different settings, different features, different data windows. A week later, "which settings gave 0.217, and on what data?" is unanswerable unless it was written down at the time.

**Experiment tracking** records each training attempt (a **run**) automatically:

| MLflow term | What it is | In our runs |
|---|---|---|
| **Experiment** | a named folder of related runs | `taxi-demand` |
| **Run** | one training attempt | e.g. `hgb lr=0.1 trees=300 leaves=63` |
| **Parameters** | the inputs you chose | `learning_rate`, `max_leaf_nodes`, `features`, `train_start`, `holdout_month` |
| **Metrics** | the numbers you got | `holdout_wape`, `holdout_mae`, `holdout_rmse`, `baseline_holdout_wape`, `train_seconds` |
| **Tags** | labels | `git_commit`, `git_dirty` |
| **Datasets** | which data trained and tested it | `mart_demand_features 2023-01..2023-12` (training), `… 2024-01` (holdout) |
| **Artifacts** | files | `holdout_jfk.png` (chart), `feature_importance.csv` |
| **Logged model** | the trained model, saved with its **signature** (exact input columns and types) | `model` |

### How MLflow is wired: client, tracking server, stores

```
 uv run python -m taxi_mlops.train          (client: your training script)
        │  HTTP
        ▼
 MLflow tracking server  http://127.0.0.1:5050   ◄── you browse the same address
        ├── backend store:  mlflow/mlflow.db      (SQLite: runs, params, metrics, tags)
        └── artifact store: mlflow/artifacts/     (files: charts, CSVs, model files)
```

Why a server, rather than the script writing files directly?
- **Many writers, one place.** Your laptop, Airflow (Chapter 6) and a teammate all log to the same server.
- **Location-independent links.** Artifacts are addressed as `mlflow-artifacts:/…`, not `/Users/kashyap/...`. That's why Docker in Chapter 6 won't break old runs.
- **Same shape as AWS.** In SageMaker Managed MLflow, AWS runs this server for you, and the stores become a database plus S3.

### Reproducibility: could you rebuild this exact model?

Each run records everything needed to recreate it:

| Ingredient | Where it's recorded |
|---|---|
| Code | `git_commit` tag, plus `git_dirty` (`true` means there were uncommitted edits, so the code isn't exactly any commit) |
| Data | `train_start`/`train_end`/`holdout_month` params, plus `train_data_hash` / `holdout_data_hash`: a fingerprint of **every row and value** (change one number and the hash changes). MLflow's own dataset *digest* only samples the first 10,000 rows, so it can miss changes elsewhere. |
| Libraries | `uv.lock` pins every library used for training. The saved model lists exactly the four it needs to load: scikit-learn, skops, numpy and pandas, with versions (`MODEL_REQUIREMENTS` in `train.py`). |
| Randomness | `random_state=42` in code: same inputs, same model |
| Settings | parameters |

### Model files are code, so they're saved safely

Python's usual way to save objects (*pickle*) can run arbitrary code when a file is loaded, so a malicious model file could take over the machine that loads it. MLflow 3.17 saves scikit-learn models with **skops** instead, which only rebuilds types it's told to trust. That's why `train.py` declares `skops_trusted_types` for the one tree type our model uses. We built the model, so we trust it. Never trust a model file from someone you don't.

---

## 2. Code walkthrough

### `src/taxi_mlops/metrics.py`

Three formulas, plus `evaluate()`, which returns all three as a dict. `wape` raises an error if total actual demand is zero, because "percentage of nothing" is undefined.

### `src/taxi_mlops/features.py`

- `available_months()` lists months that have actual trips. Rows with `trips` null will be future hours awaiting a forecast (Chapter 5), never training data.
- `training_window(holdout, available)` returns the 12 months before the holdout, or an error naming the first missing month.
- `load_features(months)` opens the warehouse **read-only**, reads the rows, and **always closes it** (the `finally` block). Remember DuckDB's one-writer-or-many-readers rule from Chapter 2. If dbt is building, you get a clear message instead of a lock traceback.

Rows without a full week of history (`rolling_mean_7d` null, the first 8 days of 2023) are left out, so every feature is always filled. Whole-number columns are converted from DuckDB's 32-bit to 64-bit integers, the type plain Python and JSON use, so the model's input contract matches what the API will send.

### `src/taxi_mlops/train.py`

`main()` reads top to bottom:

1. **Check the server** is up (`GET /health`). If not, print the exact command to start it.
2. **Pick the window:** holdout = latest month (or `--holdout-month`), plus the 12 months before it.
3. **Load** training and holdout rows.
4. **Open a run** (`with mlflow.start_run()`). Everything inside is recorded. If the code crashes, the run is marked *failed*, not lost.
5. **Log** tags, params and both datasets.
6. **Train** (`fit_model`) or, for `--model baseline`, just use `lag_168h`.
7. **Evaluate on the holdout** and log the metrics, always including `baseline_holdout_wape`, so every run carries its own yardstick.
8. **Log artifacts:**
   - `feature_importance.csv`
   - the JFK chart
   - the model, with its signature and an input example

`fit_model` sets `early_stopping=False`. Otherwise scikit-learn quietly holds out a random 10% of training rows and may stop before `--max-iter` trees, so the parameter wouldn't mean what it says.

`feature_importance` uses **permutation importance**. It shuffles one feature's column in the holdout and measures how much worse the error gets. If shuffling a feature hurts a lot, the model relies on it.

### `tests/test_train.py`

Each test runs the full CLI against a small synthetic warehouse (3 zones × 13 months, built in `tests/conftest.py` with the same window SQL as dbt) and a throwaway SQLite MLflow store. It checks:
- what gets logged
- that the model reloads and predicts
- that two identical runs give identical metrics
- the error messages

---

## 3. What the runs showed

Holdout **January 2024** (195,672 zone-hours). Training **Jan–Dec 2023** (2,253,647 zone-hours).

| Run | WAPE | MAE (trips) | RMSE | vs baseline |
|---|---|---|---|---|
| **baseline** (same hour last week) | 0.277 | 4.18 | 15.82 | — |
| **hgb, default** (lr 0.1, 300 trees, 63 leaves) | **0.217** | **3.27** | **11.93** | **22% less error** |
| hgb, 15 leaves (simpler trees) | 0.230 | 3.47 | 12.75 | 17% less |
| hgb without `lag_168h` | 0.220 | 3.32 | 12.15 | 20% less |
| hgb without `rolling_mean_7d` | 0.221 | 3.34 | 12.07 | 20% less |
| hgb without `pickup_zone_id` | 0.227 | 3.43 | 12.78 | 18% less |

**Permutation importance** (default model; how much MAE rises when the feature is shuffled):

| Feature | MAE increase |
|---|---|
| `lag_24h` | 10.05 |
| `rolling_mean_7d` | 7.58 |
| `lag_168h` | 2.28 |
| `hour_of_day` | 1.11 |
| `day_of_week` | 0.71 |
| `pickup_zone_id` | 0.34 |
| `is_weekend` | 0.17 |
| `is_holiday` | 0.17 |

What this tells us:
- **The model clearly beats the baseline:** 22% less error.
- **Yesterday matters most.** `lag_24h` dominates, so the model reacts **one day later** when demand shifts. You can see this in the chart below.
  - On **9 January** demand suddenly fell well below the week before. Neither forecast saw it coming: both are made a day ahead, from data up to the previous midnight.
  - On **10 January** the model (blue) had seen the drop through `lag_24h` and forecast much lower, close to reality, while the baseline (orange, dashed) still repeated last week.

  That one-day delay *is* the day-ahead rule in action.
- **Shuffling a feature is not the same as removing it.** Shuffling `lag_168h` hurts (2.28), but retraining *without* it barely changes WAPE (0.217 → 0.220). The other lags carry overlapping information, so a retrained model compensates. Permutation importance asks "how much does *this* model rely on it?", not "do we need it at all?". That's a classic interview question.
- **Bigger trees helped.** 15 leaves (0.230) vs 63 (0.217).

![JFK, 8–14 January 2024: actual vs model vs baseline](../images/ch3-holdout-jfk.png)

Training takes about 9 seconds and a whole run about 20 seconds on your M5.

---

## 4. Hands-on

You need **two terminals**, both in `~/Projects/taxi-demand-mlops`.

**Terminal 1: start the tracking server and leave it running:**
```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5050
```
It's ready when it prints `Application startup complete`. Port 5050, not MLflow's usual 5000, because macOS uses 5000 for AirPlay.

**Terminal 2: train.**
```bash
uv run python -m taxi_mlops.train --model baseline
```
```bash
uv run python -m taxi_mlops.train
```
Each prints its WAPE against the baseline. You'll also see a warning starting `Hint: Inferred schema contains integer column(s)`. MLflow is pointing out that the model's **signature** (its contract for inputs) now insists on whole numbers, which can't hold missing values. Our serving rows never have missing lags, so we're fine. Types matter here, though: `load_features` turns DuckDB's 32-bit integers into 64-bit ones, because that's what plain Python and JSON send. A model signed for 32-bit integers would reject the API's requests in Chapter 5. You may also see `Failed to resolve installed pip version`, which is harmless: uv environments don't include pip.

**Open the UI:** go to http://127.0.0.1:5050.
1. Click **Model training** (top left). MLflow 3 opens on its GenAI view by default.
2. You're on **Runs**. You'll see the runs from building this chapter plus yours.
3. In the search box, try `params.model = "hgb"`, then `metrics.holdout_wape < 0.22`.
4. **Columns** → add `holdout_wape` and `baseline_holdout_wape`, then sort by WAPE.
5. Tick two or more runs → **Compare**: parameters side by side, plus charts.
6. Click a run:
   - **Overview:** metrics, parameters, the logged model, **Datasets** (training and holdout) and **Tags** (find `git_commit` and `git_dirty`). Under *About this run*, MLflow also records the source file, branch and commit by itself.
   - **Artifacts** tab: the JFK chart and `feature_importance.csv`
7. The **Models** tab (left) lists logged models, each linked to the run that made it. **Model registry** is Chapter 4.

### Try this

1. **Tune and compare.** Run two variants, then compare all three in the UI:
   ```bash
   uv run python -m taxi_mlops.train --learning-rate 0.05 --max-iter 600
   uv run python -m taxi_mlops.train --max-leaf-nodes 127
   ```
   Which is best? Is the improvement worth the extra training time (`train_seconds`)?

   **A catch worth knowing:** if you pick settings by their January score, January is no longer an honest test, because you've tuned *to* it. Properly, you'd tune on a separate *validation* month and keep the test month untouched. We only have 13 months, so we can't spare one yet. From Chapter 6 on, each newly arriving month is a fresh, untouched test, and that's the honest score.
2. **Drop a feature.**
   ```bash
   uv run python -m taxi_mlops.train --drop-feature lag_24h
   ```
   `lag_24h` is the most important feature. How much worse does WAPE get? Compare that with the small change from dropping `lag_168h` (0.217 → 0.220), and explain the difference using "shuffling is not removing".
3. **Break the setup on purpose.**
   - Stop the server in terminal 1 (Ctrl-C) and train again. You get `error: no MLflow server at http://127.0.0.1:5050. Start one in another terminal:` followed by the exact command. Restart the server.
   - Then ask for an impossible window:
     ```bash
     uv run python -m taxi_mlops.train --holdout-month 2023-12
     ```
     You get `error: Training needs the 12 months before 2023-12, but 2022-12 is not in the warehouse`.
4. **Spot a "dirty" run.** Change something trivial in `train.py` (for example the `SHOWCASE_ZONE` comment), train, and look at the new run's `git_dirty` tag. Why shouldn't a dirty run ever be promoted to production? Undo the change with `git checkout -- src/taxi_mlops/train.py`.

---

## 5. Check yourself

<details>
<summary>1. Why can't we split training and test data randomly here?</summary>

Random splitting puts hours from the test period into training, so the model has effectively seen the future and neighbouring near-identical hours, and its score is flattering. Forecasts must be tested on a period strictly after the training data, like real life.
</details>

<details>
<summary>2. What is a baseline, and why must every model beat it?</summary>

The simplest sensible forecast (here: same hour last week). If a model can't beat it, its complexity buys nothing. Our model has 22% less error (WAPE 0.217 vs 0.277).
</details>

<details>
<summary>3. Why WAPE rather than MAPE?</summary>

MAPE divides by each actual value, which breaks on zeros (62% of our zone-hours). WAPE divides total error by total demand, which handles zeros and compares fairly across busy and quiet months.
</details>

<details>
<summary>4. What does <code>loss="poisson"</code> change?</summary>

It tells the model the target is a non-negative count where small values are noisy, so it never predicts negative taxis and treats errors relative to the expected level, which suits demand data full of zeros.
</details>

<details>
<summary>5. What does a run record, and which parts make it reproducible?</summary>

Params, metrics, tags, datasets, artifacts and the model. Reproducibility comes from the git commit (plus <code>git_dirty</code>), the data window and the full-data hashes (<code>train_data_hash</code>, <code>holdout_data_hash</code>), <code>uv.lock</code>, and the fixed <code>random_state</code>.
</details>

<details>
<summary>6. Shuffling <code>lag_168h</code> hurts the model, but removing it barely changes WAPE. How can both be true?</summary>

Permutation importance measures how much <em>this trained model</em> relies on the feature. When you retrain without it, the model leans on correlated features (<code>lag_24h</code>, <code>rolling_mean_7d</code>) instead. So "important to this model" doesn't mean "irreplaceable".
</details>

<details>
<summary>7. Why run a tracking server instead of writing runs to local files?</summary>

Many writers (laptop, Airflow, teammates) share one record; artifacts get location-independent URIs (<code>mlflow-artifacts:/</code>), so moving to Docker doesn't break old runs; and it mirrors managed services like SageMaker Managed MLflow.
</details>

<details>
<summary>8. You tried 10 settings and picked the one with the best January WAPE. Why is that January WAPE now too optimistic?</summary>

Because January was used to choose the settings, so it's partly been "trained on". The honest method: choose settings on a validation month, then report on a separate month nobody looked at. Here, each new month arriving in Chapter 6 plays that role.
</details>

---

**Next:** Chapter 4 — Version & promote models (MLflow Registry)
