# Chapter 7 — Detect drift (Evidently)

## In one sentence

Every month now starts with a **check-up** before any training happens. The check-up asks two questions:
1. **Is the live model still as accurate as when it was tested?**
2. **Does this month's demand look different from the same month last year?**

Both answers, plus an Evidently drift report, are saved in MLflow. **The system retrains only when one of the answers says so.**

---

## 1. The story, in plain English

### Where we are

| Chapter | What happened each month |
|---|---|
| 6 | download → features → **train a new model, always** → promote if it wins → refresh the API |
| **7** | download → features → **check-up** → train and promote **only if the check-up finds a reason** → refresh the API |

Chapter 6 retrained every month, whether or not anything had changed. That's like servicing a car every week whether it needs it or not:
- it costs time and money;
- in real teams every retrain gets reviewed, so pointless ones waste people's attention;
- you lose the most useful signal of all: **when** something actually changed.

Chapter 7 puts a check-up in front of training.

### Two checks, two analogies

**1. The performance check is a thermometer.** It measures the patient directly.
- When a month ends we know the real pickups. So the monitor gives the champion the same exam as in Chapter 3, on the month that just ended. The score is WAPE: the total size of the mistakes divided by the total real pickups. Lower is better.
- It compares that score with the one the champion got **when it was tested**, just before it was promoted.
- **Rule: more than 10% worse → retrain.**
- *Real example:* v11 was tested on June 2024 and scored 0.18636. On July it scored 0.20817, which is 11.7% worse, so the monitor said retrain.

**2. The drift check is a smoke alarm.** It doesn't look at the model at all. It notices that **the data** looks different. "Drift" means this month's data no longer looks like the data the model learned from.
- **Compared with what?** The **same month last year**: July 2024 against July 2023. Comparing July with January would always look different (summer against winter), so the alarm would ring every month and mean nothing.
- **Which data?** The four columns that carry demand:
  - `trips`, the answer;
  - the three clues built from past trips: `lag_24h`, `lag_168h` and `rolling_mean_7d`.
- **How?** Evidently measures how far apart each column's two months are (the "sand piles" below).
- **Rule:** a column has drifted when its score is **0.05 or more**. If at least **2 of the 4** have drifted, that's "dataset drift", so retrain.

**3. The decision: retrain or skip.**
- **Any reason found:** train → promote → refresh the API. Promotion is unchanged from Chapter 4: the new model must still beat the champion and the baseline on the same month.
- **No reason:** skip straight to refreshing the API. The API still needs tomorrow's rows.
- **Operator override:** `force_retrain` makes it retrain anyway, for example after you've fixed a bug in the features.

> **Retraining is not replacing.** A retrain only produces a *challenger*, which still has to win the Chapter 4 head-to-head. In July the check-up said "retrain"; the new model then lost by 0.001, and the champion stayed. That's the system working, not a contradiction.

### How Evidently measures drift: two sand piles

Picture every zone-hour of a month as one grain of sand, placed on a ruler at its number of pickups. Hours with no trips sit at 0; JFK at rush hour sits far to the right. Do that for July 2024 and for July 2023, and you have two sand piles.

The **Wasserstein distance** (also called the *earth mover's distance*) answers one question: how much sand would you have to shovel, and how far, to turn last year's pile into this year's? Evidently then divides by how spread out last year's pile is ("normed"), so the score is in "standard deviations". That makes it comparable between columns and months.

What the score means in real terms, measured on our data:

| Month vs the same month a year earlier | Pickups | Drift score for `trips` |
|---|---|---|
| Feb 2024 | +4.2% | 0.009 |
| Mar 2024 | +5.9% | 0.019 |
| Apr 2024 | +7.7% | 0.025 |
| May 2024 | +6.8% | 0.022 |
| Jun 2024 | +7.8% | 0.025 |
| Jul 2024 | +6.6% | 0.021 |
| Aug 2024 | +6.2% | 0.020 |
| Sep 2024 | +28.5% | 0.087 |

**Rule of thumb for `trips`: score ≈ 0.003 × the % change in demand.**
- So for `trips`, our alarm at **0.05** means "demand moved by about 15%". That's roughly double a normal year's movement (+4% to +8%). Evidently's own default of 0.1 would mean about 30%.
- The three clue columns are noisier, and the smoothed ones react more strongly. In the normal months (February to August 2024) they peaked at 0.026 (`lag_24h`), 0.031 (`lag_168h`) and 0.037 (`rolling_mean_7d`), against 0.025 for `trips`.
- Because 2 of the 4 columns must cross 0.05, dataset drift can fire at a somewhat smaller shift than 15%: roughly 11–15%, judging from those months. That's still well above a normal year.

### The new monthly cycle

```
 a new month "arrives" (logical date, e.g. 2024-08-01)
        │
 1. ingest_month     download yellow_tripdata_2024-08.parquet
        ▼
 2. dbt_build        rebuild features (now including August) + tomorrow's rows + 48 checks
        ▼
 3. monitor          NEW  champion's error on August vs when it was tested
        │                 drift: August 2024 vs August 2023 (Evidently)
        │                 both saved to MLflow; last printed line: "retrain" or "skip"
        ▼
 4. retrain_or_skip  NEW  the fork in the road
        ├── retrain ──► 5. train ──► 6. promote ──┐
        │                                         ▼
        └── skip ─────────────────────────► 7. reload_api   (runs on both paths)
                      (train and promote are marked "skipped")
```

If any step fails, nothing after it runs, as in Chapter 6.

---

## 2. What I ran, from where, and what happened

Everything ran from `~/Projects/taxi-demand-mlops`.

### Step 1: Evidently refused to load, so pandas was pinned

The first try, in a throwaway environment that changes nothing in the project:
```bash
uv run --with evidently==0.7.23 python -c "import evidently"
```
```
ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'
```
**Why:** Evidently's latest release (0.7.23, September 2026) uses a pandas function that **pandas 3 removed**. Evidently's package still says "any pandas from 1.3.5", so the installer happily paired it with our pandas 3.1, and it broke on import.

**The fix:** pin pandas to `>=2.3.3,<3` in [pyproject.toml](../../pyproject.toml), the same idea as the dbt pin in Chapter 0, with a comment saying why.

I checked that nothing else moved:
- **Tests:** all 119 old tests pass on pandas 2.3.3.
- **Data fingerprints:** the training-data fingerprint for June 2024 is `851cd7a2c9c9d642` under **both** versions, so runs before and after the pin stay comparable.
- **Old models:** models trained before today record "pandas==3.1.0". When MLflow loads one, it prints `WARNING … Detected one or more mismatches … pandas (current: 2.3.3, required: pandas==3.1.0)`. That's harmless: the model itself (scikit-learn trees) doesn't use pandas.

### Step 2: measure before deciding

Before writing any rule, I ran Evidently on every month we had, against the same month a year earlier. These were throwaway scripts; nothing was saved. Three findings shaped the design.

**Finding 1: Evidently's default settings would never raise the alarm here.** Its default threshold is 0.1, and every 2024 month scored between 0.009 and 0.025 on `trips`, and no column went above 0.037. To test the one real shift we know about, I compared **January 2025** (congestion pricing started on 5 January) with January 2024:
- pickups rose **+17.4%**;
- the share of zone-hours with no trips at all fell from 61% to 51%;
- the score was only **0.055**, so the default would not have rung.

> Honesty note: January 2025 hasn't "arrived" in the replay yet. I computed it from `data/peek/`, the Chapter 1 look-ahead folder that the pipeline never reads. The threshold of 0.05 comes from the normal months: about double the biggest `trips` score (0.025), and a third above the biggest score on any column (0.037, `rolling_mean_7d` in April). January 2025 happens to land just above it. When the replay reaches January 2025 (Chapter 8), the real pipeline decides, not this preview.

**Finding 2: tests based on "p-values" cry wolf.** The classic alternative is the KS (Kolmogorov–Smirnov) test. It asks "could these two months come from exactly the same distribution?" and answers with a p-value; a small p-value means "no".

| Month | Change | KS p-value |
|---|---|---|
| Feb 2024 | +4.2% | 2.5 × 10⁻⁹⁹ |
| Mar–Jun 2024 | +6% to +8% | 0 (too small to print) |

With about 190,000 rows a month, the answer is always "no, not the same", even for a 4% change. **Statistically significant isn't the same as important.** So we use a distance (how *far* apart), not a p-value (whether they're *exactly* equal).

**Finding 3: calendar columns aren't evidence.**
- `day_of_week` scored 0.059–0.060 in March to June, and `is_weekend` scored up to 0.051.
- At our 0.05 threshold that would count as "drift". But it's only the calendar: March 2024 had five Fridays, Saturdays and Sundays, while March 2023 had five Wednesdays, Thursdays and Fridays.
- `pickup_zone_id` and `hour_of_day` scored 0.0, because every month contains every zone and every hour.
- None of these can show a change in the world. Also, with all 9 columns, "half the columns drifted" would need a calendar column to drift.

So the check uses **only the 4 demand columns**.

### Step 3: build and test

- [src/taxi_mlops/monitor.py](../../src/taxi_mlops/monitor.py) is new: the drift measurement, the retrain rule and the command you can run.
- [src/taxi_mlops/config.py](../../src/taxi_mlops/config.py) holds the settings: the columns, the threshold and the 10% limit.
- [tests/test_monitor.py](../../tests/test_monitor.py) adds 23 tests:
  - every rule;
  - an exact tie at the limit;
  - doubled demand drifts in every column, and Evidently's own count agrees with ours;
  - a missing reference month;
  - MLflow being down;
  - the last printed line being exactly `retrain` or `skip`.

`uv run pytest` → **142 passed**.

### Step 4: the monitor by hand, on June 2024

```bash
uv run python -m taxi_mlops.monitor --month 2024-06
```
```
Monitoring 2024-06 against 2023-06, champion version 11
  champion error 0.18636, was 0.18636 when it was tested (+0.0%; retrain above +10%)
  baseline error 0.23864
  drift: trips 0.025, lag_24h 0.026, lag_168h 0.019, rolling_mean_7d 0.034 (a column drifts at 0.05)
  decision: SKIP — the champion's error moved +0% (0.18636 when it was tested, 0.18636 now), within the 10% limit; 0 of 4 demand columns drifted (dataset drift needs 50%)
skip
```
June was v11's own exam month, so **+0.0% is exactly right**: the same model on the same month gets the same score. That's a built-in sanity check. The run took 5 seconds and created the MLflow experiment `taxi-demand-monitoring`.

### Step 5: rebuild the image

New libraries mean a new image:
```bash
docker compose up -d --build
```
- It took **129 seconds**, and the image grew from 5.3 GB to 6.4 GB.
- The Dockerfile now also sets `UV_COMPILE_BYTECODE=1`. The libraries are compiled once at build time instead of on a task's first run, which also keeps one of Evidently's harmless warnings out of the task logs (see the FAQ).

### Step 6: July 2024 — the alarm rings, the champion survives

```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-07-01 --to-date 2024-07-01 --max-active-runs 1 --reprocess-behavior failed
```

All seven tasks succeeded in 169 seconds: `ingest_month` 11 s, `dbt_build` 93 s, `monitor` 8 s, `retrain_or_skip` 0.1 s, `train` 39 s, `promote` 4 s, `reload_api` 0.3 s.

The `monitor` log:
```
Monitoring 2024-07 against 2023-07, champion version 11
  champion error 0.20817, was 0.18636 when it was tested (+11.7%; retrain above +10%)
  baseline error 0.31212
  drift: trips 0.021, lag_24h 0.018, lag_168h 0.031, rolling_mean_7d 0.031 (a column drifts at 0.05)
  decision: RETRAIN — the champion's error rose 12% (0.18636 when it was tested, 0.20817 now), more than the 10% limit
retrain
```
("12%" in the decision is 11.7% rounded.) The `retrain_or_skip` log says `Following branch {'train'}`. Then promote:
```
exam month 2024-07: challenger 0.20921 | champion version 11 scored 0.20817 | baseline 0.31212
decision: REJECTED — not better than the champion (version 11): 0.20921 vs 0.20817
```

**What really happened: July was a harder month, and the model hadn't gone stale.**
- The baseline ("same hour last week") also got much worse: 0.239 in June, **0.312** in July (+31%).
- The 4th of July is the reason. On 4 July the baseline's mistakes added up to **119%** of the actual pickups. The days around it ran 40–70%, and the following week stayed high too (24–56%), because "last week" then means the holiday week. Mid-July it settles near 20%.
- The champion's error rose only 11.7%. It handled the hard month far better than the baseline did.
- A freshly trained model (v12) did no better, so promote kept v11.

**Lesson.** The spec's performance rule can't tell "the model got worse" from "the month got harder". One idea for Chapter 8: compare the champion with the baseline on the same month (does it still beat the baseline by as much as before?), rather than with its own old score.

### Step 7: August 2024 — the quiet path

Same command, with `2024-08-01`. It finished in 144 seconds.
```
Monitoring 2024-08 against 2023-08, champion version 11
  champion error 0.19571, was 0.18636 when it was tested (+5.0%; retrain above +10%)
  baseline error 0.23124
  drift: trips 0.020, lag_24h 0.023, lag_168h 0.016, rolling_mean_7d 0.023 (a column drifts at 0.05)
  decision: SKIP — the champion's error moved +5% (0.18636 when it was tested, 0.19571 now), within the 10% limit; 0 of 4 demand columns drifted (dataset drift needs 50%)
skip
```

| Task | State |
|---|---|
| `retrain_or_skip` | success: `Following branch {'reload_api'}`, `Skipping tasks [('train', -1)]` |
| `train`, `promote` | **skipped** |
| `reload_api` | **success**: the API kept v11, and "tomorrow" moved to **1 September 2024** |

The refresh on a skip month matters. Without it, the API would keep serving the old "tomorrow".

### Step 8: September 2024 — drift, a forced retrain, and a hole in last year's data

This time I also tried the **operator override**:
```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-09-01 --to-date 2024-09-01 --max-active-runs 1 --reprocess-behavior failed --dag-run-conf '{"force_retrain": true}'
```
The `monitor` log shows the override arriving as `--force-retrain`:
```
Running command: … -m taxi_mlops.monitor --month 2024-09 --force-retrain
Monitoring 2024-09 against 2023-09, champion version 11
  champion error 0.18795, was 0.18636 when it was tested (+0.9%; retrain above +10%)
  baseline error 0.24225
  drift: trips 0.087, lag_24h 0.088, lag_168h 0.073, rolling_mean_7d 0.109 (a column drifts at 0.05)
  decision: RETRAIN — 4 of 4 demand columns drifted from the same month last year (trips, lag_24h, lag_168h, rolling_mean_7d); a retrain was forced by the operator
retrain
```
The surprise: **the drift alarm fired by itself.** All 4 columns scored above 0.05, so the override wasn't even needed. Both reasons are recorded. Promote then said:
```
exam month 2024-09: challenger 0.18662 | champion version 11 scored 0.18795 | baseline 0.24225
decision: PROMOTED — beats the champion (version 11): 0.18662 vs 0.18795, and the baseline's 0.24225
champion is now: version 13 -> models:/taxi-demand@champion
```
The run took 200 seconds. The API now serves **v13**, and tomorrow is **1 October 2024**.

**Why did September drift?** A score of 0.087 means about a 28% shift, and September 2024 really had **28.5%** more pickups than September 2023. Every other 2024 month was between −2% and +8%. Looking day by day found the cause:

| Day | Sept 2023 | Sept 2024 |
|---|---|---|
| 20th | 107,237 | 135,068 |
| **21st** | **41,437** | 137,510 |
| **22nd** | **4,614** | 116,398 |
| **23rd** | **5,726** | 111,295 |
| **24th** | **4,804** | 115,926 |
| 25th | 90,478 | 123,763 |

About three and a half days of **September 2023** are nearly empty, and this is in TLC's own file, not in our pipeline:
- Our filters removed only 32 trips from the whole month.
- In the raw file, pickups fall from about 5,000 an hour to 150–300 an hour at 1 p.m. on 21 September.
- They recover on the 25th.
- **Both** meter companies' records drop by about 95% at the same moment.

That pattern looks like a gap in the published records rather than New Yorkers staying home, though the data alone can't prove why.

**Lessons:**
1. **The smoke was in last year's kitchen.** The alarm compared September 2024 against a broken reference. Drift is a reason to **look**, not proof that the world changed. The Evidently report, plus a quick query, showed the cause in minutes.
2. **The model coped anyway** (+0.9%). Its clues are recent pickups, so it adjusts as demand moves.
3. **Our own checks never noticed the hole.** dbt fills missing hours with zero trips, so every test passed. A trip-volume (completeness) check is on the Chapter 8 list.

### Step 9: September again, by hand, at Evidently's default threshold

```bash
uv run python -m taxi_mlops.monitor --month 2024-09 --drift-threshold 0.1
```
```
Monitoring 2024-09 against 2023-09, champion version 13
  champion error 0.18662, was 0.18662 when it was tested (+0.0%; retrain above +10%)
  …
  drift: trips 0.087, lag_24h 0.088, lag_168h 0.073, rolling_mean_7d 0.109 (a column drifts at 0.1)
  decision: SKIP — … 1 of 4 demand columns drifted (dataset drift needs 50%)
skip
```
With the default threshold, only `rolling_mean_7d` counts as drifted, so September would have been a skip. The champion is now v13, tested on September itself, which is why its change is +0.0%. A run by hand never trains anything; it only records a check-up, with its settings, in MLflow.

### Step 10: a misleading error message, fixed

I stopped MLflow (`docker compose stop mlflow`) and ran the monitor. It failed cleanly with exit code 1 and logged nothing. But the message said to start a *local* MLflow server. That advice dates from Chapter 3, and since Chapter 6 following it would put two MLflow servers on the same database. Train, promote and monitor now say this (the API's own error message gives the same advice):
```
error: no MLflow server at http://127.0.0.1:5050. Start one in another terminal:
  docker compose start mlflow   (or, without Docker: uv run mlflow server …)
```

### Step 11: where to see it

**MLflow** (http://127.0.0.1:5050): switch to **Model training**, then open **Experiments → taxi-demand-monitoring**. One run per check-up:

| Run | Who ran it | Champion | Settings | Decision |
|---|---|---|---|---|
| monitor 2024-06 | me, by hand | v11 | 0.05 | skip |
| monitor 2024-07 | Airflow | v11 | 0.05 | retrain |
| monitor 2024-08 | Airflow | v11 | 0.05 | skip |
| monitor 2024-09 | Airflow (forced) | v11 | 0.05, force | retrain |
| monitor 2024-09 | me, by hand | v13 | 0.1 | skip |

Inside each run:
- **Parameters:** the month, its reference month, the champion version and the settings.
- **Metrics:** `champion_wape`, `champion_exam_wape` and `champion_wape_change` (only when the champion was scored), `baseline_wape`, `drift_share`, and one `drift_<column>` per column. All of them are logged at **step = months since January 2024** (June = 5 … September = 8), so they line up in month order.
- **Tags:** `decision`, `reason` and `triggered_by`: the Airflow run ID (e.g. `backfill__2024-07-01T00:00:00+00:00`) or `by hand`. The review added this tag after these five check-ups had run, so I tagged them afterwards from the logs above. From October on, the monitor writes it itself.
- **Artifacts → `drift_report.html`** (3.8 MB): Evidently's report. It shows a summary ("Dataset Drift is NOT detected … 4 Columns, 0 Drifted Columns") and, per column, last year's and this year's distributions side by side. It displays inside MLflow; for full screen, use the download arrow and open the file in your browser.

**Airflow** (http://127.0.0.1:8080): August's run shows `train` and `promote` as **skipped**. Each task's log shows exactly what it printed (as quoted above).

---

## 3. How it fits together

```
                 warehouse (DuckDB, read-only for the monitor)
                     │ this month + same month last year
                     ▼
 Airflow ──► monitor ──────────────┬──► MLflow  taxi-demand-monitoring   (check-up: numbers, report, decision)
               │  reads @champion  └──► MLflow  Model Registry           (which model is champion; its tested score)
               │  last line: retrain | skip
               ▼
          retrain_or_skip ──► train ──► promote ──► reload_api ──► API serves @champion, tomorrow's rows
                     └────────────────────────────►┘
```

| Who | Reads | Writes |
|---|---|---|
| `monitor` | the warehouse (2 months), the champion from MLflow | one run in `taxi-demand-monitoring` |
| `retrain_or_skip` | `monitor`'s last line (Airflow hands it over, via XCom, as in Chapter 6) | nothing; it only picks a path |
| `train`, `promote` | unchanged from Chapters 3–6 | unchanged |
| `reload_api` | — | the API reloads the champion and `forecast_features.parquet` |

---

## 4. Where every piece of code is

| What | Where |
|---|---|
| The settings: which columns, the method, 0.05, half the columns, 10% | [config.py:40-45](../../src/taxi_mlops/config.py#L40-L45) |
| The monitoring experiment's name | [config.py:23](../../src/taxi_mlops/config.py#L23) |
| `Drift`: which columns drifted, and the share | [monitor.py:33-44](../../src/taxi_mlops/monitor.py#L33-L44) |
| Running Evidently (`DataDriftPreset`) | [monitor.py:53-64](../../src/taxi_mlops/monitor.py#L53-L64) |
| The retrain rule, `decide()` | [monitor.py:67-100](../../src/taxi_mlops/monitor.py#L67-L100) |
| … no champion → retrain | [monitor.py:79](../../src/taxi_mlops/monitor.py#L79) |
| … champion trained on this month → performance check skipped | [monitor.py:81](../../src/taxi_mlops/monitor.py#L81) |
| … error more than 10% worse → retrain | [monitor.py:86](../../src/taxi_mlops/monitor.py#L86) |
| … half the columns drifted → retrain | [monitor.py:94](../../src/taxi_mlops/monitor.py#L94) |
| … forced → retrain | [monitor.py:98](../../src/taxi_mlops/monitor.py#L98) |
| Which month, and its reference (12 months earlier) | [monitor.py:125-126](../../src/taxi_mlops/monitor.py#L125-L126) |
| Scoring the champion (reuses promote's `score`) | [monitor.py:144](../../src/taxi_mlops/monitor.py#L144) |
| Saving to MLflow: metrics at the month's step, the decision, who ran it, the report | [monitor.py:176-183](../../src/taxi_mlops/monitor.py#L176-L183) |
| The last line Airflow reads | [monitor.py:200](../../src/taxi_mlops/monitor.py#L200) |
| DAG: the `force_retrain` setting | [taxi_monthly_cycle.py:26](../../airflow/dags/taxi_monthly_cycle.py#L26) |
| DAG: the `monitor` task | [taxi_monthly_cycle.py:41](../../airflow/dags/taxi_monthly_cycle.py#L41) |
| DAG: the fork (`retrain_or_skip`) | [taxi_monthly_cycle.py:48-53](../../airflow/dags/taxi_monthly_cycle.py#L48-L53) |
| DAG: why `reload_api` runs on both paths | [taxi_monthly_cycle.py:74](../../airflow/dags/taxi_monthly_cycle.py#L74) |
| DAG: the wiring | [taxi_monthly_cycle.py:77-79](../../airflow/dags/taxi_monthly_cycle.py#L77-L79) |
| The tests | [tests/test_monitor.py](../../tests/test_monitor.py) |

---

## 5. Questions you might have

**Is drift a bug?**
No. Drift means the data changed. The cause can be real (congestion pricing), the calendar (where holidays fall) or broken data (September 2023). The alarm doesn't know which; a person reads the report and finds out.

**Which check matters more?**
Performance. It measures what we actually care about, and we get the real answers every month, so we can measure it directly. (Many systems can't. A loan model may wait years to learn who repaid, so they lean on drift.) Drift is the early warning and the explanation.

**Does drift mean the model will be wrong?**
Not necessarily. Our model's clues are recent pickups (yesterday, last week, the last 7 days), so it adjusts when demand moves. In September demand looked 28% different, yet the champion's error moved only 0.9%.

**Why compare with the same month last year, not last month?**
Seasons. August against July would differ every year (holidays, summer), so the alarm would ring constantly and teach nothing. Last year's August has the same season, so what's left is real change (or broken data).

**Why only 4 columns?**
The other 5 come from the calendar (hour, weekday, weekend, holiday) or are the zone list. They "differ" only by how the weekdays fall, which says nothing about the world. Including them would also make "half the columns drifted" nearly impossible.

**Why 0.05 and not Evidently's 0.1?**
For `trips`, a score of 0.1 means about a 30% change in demand, which is too big to wait for, and 0.05 means about 15%, roughly double a normal year's movement. The smoothed clue columns react more strongly, so in practice dataset drift (2 of 4) can fire from roughly an 11–15% shift. That's still well clear of a normal year: no normal month scored above 0.037 on any column. It's a judgement call, and the hands-on below lets you move it and watch the decisions change.

**Wasn't 0.05 chosen to catch January 2025?**
It's a fair suspicion, because January 2025's preview scored 0.055, just above it. The threshold came from the normal-year numbers: double the biggest `trips` score (0.025), and a third above the biggest on any column (0.037). But I did see January 2025 first, which is why the guide says so. The real test comes in Chapter 8.

**Why not a statistical test with p-values?**
With 190,000 rows, p-values call even a 4% change "different" (Step 2). We want to know *how big* the change is, so we use a distance.

**July said "retrain" but the champion stayed. Isn't that a contradiction?**
No. The monitor decides whether it's worth *trying* a new model. Promote decides whether the new model is *better*. July was hard for every model, so the new one didn't beat the old one.

**If we skip for many months, does the model go stale?**
The check-up runs every month. As soon as the champion's error is more than 10% worse than when it was tested, or demand shifts, it retrains. Skipping is a decision made every month, not a holiday from checking.

**What does `force_retrain` do, and when would I use it?**
It tells the monitor to say "retrain" whatever it finds, and the reason records "forced by the operator". Use it after you fix something the checks can't see, such as a bug in a feature or new training settings. You pass it as run config: `--dag-run-conf '{"force_retrain": true}'`.

**What's a "branch" in Airflow, and what's a trigger rule?**
- A **branch** task returns the name of the task to run next. `retrain_or_skip` returns `train` or `reload_api`, and Airflow marks the path not taken as **skipped**.
- A task's **trigger rule** says when it may start. By default a task needs all the tasks before it to succeed. `reload_api` uses `none_failed_min_one_success` instead, meaning "nothing before me failed, and at least one succeeded". So it runs after `promote` *or* straight after the branch, but never after a failure.

**What if the monitor crashes, or prints something unexpected?**
- If it crashes, the task fails and nothing after it runs. The next month still downloads and builds its features, then waits at `monitor` until you fix the problem and clear the failed month. Each step waits for the same step of the previous month (`depends_on_past`, from Chapter 6).
- If `train` or `promote` fails instead, the next month gets as far as its own check-up. Then it waits: at `train` if it decided to retrain, at `reload_api` if it decided to skip. Either way it can't finish until the failed month is fixed.
- If its last line isn't exactly `retrain` or `skip`, the branch raises an error instead of guessing. Silently skipping a retrain would be the worst outcome.

**What if I re-run an old month after a newer champion trained on it?**
Scoring a model on a month it learned from would flatter it. So the monitor skips the performance check, says so in the reason, and still checks drift.

**How can I tell a check-up Airflow ran from one I ran by hand?**
The `triggered_by` tag: Airflow gives every task its run ID (`AIRFLOW_CTX_DAG_RUN_ID`), and the monitor records it; anything else says `by hand`. Hand runs are useful for experiments (hands-on 3), but Chapter 8's month-by-month chart should use only Airflow's.

**Why does MLflow print a pandas warning when it loads v11?**
v11 was saved when the project used pandas 3.1. Since the pin (Step 1) we run 2.3.3. The model's trees don't use pandas, so it's harmless. Models trained from now on record 2.3.3.

**Why do I see `SyntaxWarning: invalid escape sequence '\d'` when I run the monitor on my Mac?**
It comes from a docstring inside Evidently's own code, not ours, and it's harmless. Your Mac's shell sets `PYTHONDONTWRITEBYTECODE=1`, which stops Python from saving compiled files, so it recompiles Evidently, and warns, on every run. The Docker image compiles everything once at build time, so the Airflow logs don't show it.

**Why is each report 3.8 MB?**
The page carries its own charting library (Plotly), so it opens offline with nothing else needed. 24 months come to about 90 MB, which is fine for a laptop.

**Does Evidently send our data anywhere?**
No. Evidently has optional usage telemetry, but only in its separate server programs (its web UI and its data collector), which we don't run. The report is built in memory and saved to MLflow.

**The monitor and promote both score the champion. Isn't that wasteful?**
A little: about 5 seconds a month. The monitor has to know before deciding to train, and promote must judge on the challenger's exam month. Each step stays simple and self-contained.

---

## 6. Hands-on

Start the stack if it isn't running (`open -a Docker`, then `docker compose up -d`). While a replay is running, don't run anything from this section on your Mac: one writer at a time.

### 1. Read the check-ups in MLflow
Open http://127.0.0.1:5050 → **Model training** → **Experiments → taxi-demand-monitoring**.
- Compare `monitor 2024-07` and `monitor 2024-08`: which number made the difference?
- Open `drift_report.html` in `monitor 2024-09`. Find the column with the highest score (`rolling_mean_7d`, 0.109) and compare last year's and this year's distributions.

### 2. Replay October 2024 yourself
**Predict first.** The champion is v13, tested on September (0.18662). October 2023 has no hole (its quietest day had 84,634 trips). Retrain or skip?
```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-10-01 --to-date 2024-10-01 --max-active-runs 1 --reprocess-behavior failed
```
Then check:
- the `monitor` log: the numbers, and which rule decided;
- the Grid: which path ran, and what was skipped;
- `curl http://127.0.0.1:8000/model-info`: tomorrow should be **1 November 2024**.

### 3. Move the alarm, by hand
Runs by hand never train anything. They only record a check-up, with your settings, in MLflow.
```bash
uv run python -m taxi_mlops.monitor --month 2024-09 --drift-threshold 0.1
```
Expect **skip**: only 1 of 4 columns reaches 0.1 (Step 9). Now pick your own `--drift-threshold` or `--max-wape-increase` value. **Predict** the decision from the printed scores, then run it.

### 4. Find last year's hole yourself
```bash
uv run python -m taxi_mlops.duckdb_ui
```
Open http://localhost:4213 and run:
```sql
select cast(pickup_hour_at as date) as day, sum(trips) as trips
from warehouse.prod.fct_zone_hour_demand
where month = '2023-09'
group by day
order by day;
```
Find the 21st–24th. Close the UI (Ctrl+C) before any replay: it holds the warehouse open.

### 5. Optional: force a retrain
This uses up one month of the replay, so only do it if you want to see the override in action:
```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-11-01 --to-date 2024-11-01 --max-active-runs 1 --reprocess-behavior failed --dag-run-conf '{"force_retrain": true}'
```
The monitor's log should show `--force-retrain` and "a retrain was forced by the operator".

### 6. Break it on purpose: MLflow down
```bash
docker compose stop mlflow
uv run python -m taxi_mlops.monitor
docker compose start mlflow
```
Expect `error: no MLflow server … docker compose start mlflow …` and nothing logged. Wait until `docker compose ps` shows mlflow **healthy** before you replay anything.

---

## 7. Check yourself

<details><summary>1. What's the difference between the performance check and the drift check? Which one can tell you the model is wrong?</summary>

The performance check scores the champion on the month that just ended, against the real pickups. It measures the model directly, so it's the one that can say the model is doing worse. The drift check compares the data with the same month last year. It can say the world (or the data) changed, but not whether the model suffers: September drifted strongly while the champion's error moved only 0.9%.
</details>

<details><summary>2. Why is the drift reference the same month last year?</summary>

To cancel out seasons. Any month compared with a different month differs every year (holidays, summer, winter), so the alarm would ring every month. The same month last year has the same season, so what remains is real change or broken data.
</details>

<details><summary>3. A colleague suggests a KS test with "drift if p < 0.05". What would happen on our data, and why?</summary>

It would flag drift every single month. With about 190,000 rows, even a 4% change gives p ≈ 10⁻⁹⁹. A p-value asks "are these exactly the same?", not "is the difference big enough to matter?". A distance with a threshold tied to a business-sized change (about 15% here) answers the right question.
</details>

<details><summary>4. In July the monitor said "retrain" and promote said "keep the champion". Contradiction?</summary>

No. Two different questions. The monitor asks "is it worth trying a new model?" (the champion's error rose 11.7%, over the 10% limit). Promote asks "is the new model better?" (0.20921 vs 0.20817, so no). July was hard for every model: the baseline's error rose 31% because of the 4th of July.
</details>

<details><summary>5. On a skip month, why does reload_api still run, and what makes Airflow run it?</summary>

dbt has just built tomorrow's forecast rows, so the API must reload to serve the new "tomorrow", even with the same champion. Its trigger rule, `none_failed_min_one_success`, lets it run when promote was skipped (as long as nothing failed), instead of the default "everything before me succeeded".
</details>

<details><summary>6. September 2024 drifted in all 4 columns. What was the cause, and what does that teach you?</summary>

September 2023, the reference, is missing most of its trips from the afternoon of the 21st to the 24th. TLC's own file shows a ~95% drop across both meter companies. Against a broken reference, September 2024 looked 28.5% busier. Lesson: a drift alarm is a reason to look, not proof the world changed. Also, our pipeline needs a trip-volume (completeness) check, because zero-filled hours passed every test.
</details>
