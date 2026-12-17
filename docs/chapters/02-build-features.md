# Chapter 2 — Build features (dbt)

**Goal of this chapter:** turn 41 million raw trips into one tested, documented table the model can learn from: a row for every zone and every hour, with the clues needed to forecast it.

---

## 1. Concept

### What is a feature?

A **feature** is one input the model uses to make a prediction. The **target** is the thing it predicts.

> **Analogy:** a human dispatcher planning tomorrow at JFK would ask: *How busy was JFK at this hour yesterday? This hour last week? What's normal for JFK lately? Is tomorrow a holiday? Is it a weekend?* Each question is a feature. The answer they're trying to guess, *how many pickups will there be?*, is the target.

Our table, `mart_demand_features`:

| Column | Feature or target | The dispatcher's question |
|---|---|---|
| `trips` | **target** | How many pickups happened? |
| `lag_24h` | feature | How many at this hour yesterday? |
| `lag_168h` | feature | How many at this hour last week? (168 hours = 7 days) |
| `rolling_mean_7d` | feature | What's been normal for this zone over the past week? |
| `hour_of_day`, `day_of_week`, `is_weekend` | feature | When is it? (Chapter 1 showed commute peaks and weekend nights) |
| `is_holiday` | feature | Is it a holiday? |
| `pickup_zone_id` | feature | Where is it? JFK behaves nothing like Staten Island. |

### A feature pipeline is a data pipeline

Turning raw data into features is the biggest, least glamorous part of most ML projects, and it's pure data engineering: joins, window functions, data quality, tests. That's why we use **dbt**, the tool you already know.

In large companies this layer is often called a **feature store**: one place that computes features once and serves the *same* values to training and to the live API. If training and serving compute a feature differently, the model behaves differently in production than in testing. That failure is called **training/serving skew**. Our `mart_demand_features` model plays the feature-store role: Chapter 3 trains from it, and in Chapter 5 the same model also produces the rows for the hours being forecast, so the API uses identical feature logic.

### The layers

We follow your `raw → clean → prod` layering, with the team's model naming convention:

```
data/raw/*.parquet ──► raw    (sources: files read in place, never copied)
                         │
                         ▼
                       clean  stg_tlc__yellow_trips   rename, cast, de-duplicate
                              stg_tlc__taxi_zones     (no business logic)
                         │
                         ▼
                       prod   fct_zone_hour_demand    zone × hour demand (ground truth)
                              mart_demand_features    features + target for the model
```

| Prefix | Meaning |
|---|---|
| `stg_<source>__<table>` | staging: one cleaned copy of a source table |
| `fct_` | fact: measured events at a defined grain (here: trips per zone per hour) |
| `mart_` | published, ready-to-use table (here: for the model) |

### Reading files in place

There's no "load" step. The dbt sources point DuckDB at `read_parquet('../data/raw/yellow_tripdata_*.parquet')`, so whatever files are in `data/raw/` *are* the source. It's the same idea as Redshift Spectrum or Athena over S3. Drop a new month's file in, rebuild, and it's included. That's exactly how the monthly replay will work in Chapter 6.

### The spine: why zero-demand hours matter

**62% of zone-hours have zero trips.** 184 of the 263 zones average less than one trip an hour.

If we simply counted trips with a `group by`, those empty hours would have **no row at all**. Then this:

```sql
lag(trips, 24) over (partition by zone order by hour)
```

would mean "24 **rows** back", not "24 **hours** back". In a quiet zone, 24 rows back might be three days ago. The feature would be silently wrong, with no error.

The fix is a **spine**: a complete grid of every zone × every hour, to which the trip counts are left-joined, filling gaps with 0.

> **Analogy:** a calendar with every day printed on it, even the days nothing happened. You can't count back "7 days" on a calendar that skips empty days.

```
without spine                       with spine
zone 5, 09:00 → 2 trips             zone 5, 09:00 → 2
zone 5, 14:00 → 1 trip              zone 5, 10:00 → 0
                                    zone 5, 11:00 → 0
"1 row back" from 14:00 = 09:00 ✗   ...
                                    zone 5, 14:00 → 1   "1 row back" = 13:00 ✓
```

### Lags and the day-ahead rule (avoiding leakage)

We're forecasting **a day ahead**, so every feature uses only hours that **started at least 24 hours before** the hour being forecast. In practice: a forecast made at midnight, once the previous day is complete, can cover every hour of the coming day.

Be precise about it, because this is a classic interview question. `lag_24h` for 18:00 today is the 18:00–18:59 hour *yesterday*, which **started** 24 hours earlier but only **finished** 23 hours earlier. So the honest statement is "started at least 24 hours before", not "known 24 hours before". Midnight forecasts work because every hour of yesterday is complete by then.

That's why there's no `lag_1h`, even though "how busy was the last hour?" would be a fantastic predictor.

If we included it, the model would score brilliantly in testing and then be unusable, because when you forecast tomorrow at 18:00 you don't yet know tomorrow at 17:00. That's **data leakage** (Chapter 1) in its most common form: a feature from the future.

`rolling_mean_7d` follows the same rule. It averages the 168 hours from 191 to 24 hours before the target hour (counting by start time), not the 168 hours right before it.

### The baseline is already here

`lag_168h` ("same hour last week") is also the **seasonal-naive baseline**: the simplest sensible forecast. In Chapter 3 every model must beat it, or it isn't worth deploying.

### Tests: generic and singular

| Kind | What it is | Examples here |
|---|---|---|
| **Generic** | Reusable, declared in YAML | `unique`, `not_null`, `relationships` (foreign key), `accepted_values` |
| **Singular** | One SQL file in `dbt/tests/` that **returns the rows that break a rule**; zero rows = pass | `assert_spine_complete`, `assert_lags_match_history` |

The most important singular test is `assert_lags_match_history`. It checks `lag_24h` by joining on **time** (`pickup_hour_at - interval 24 hour`) instead of row position. It's a second, independent way of computing the same thing. If the two disagree, something is wrong.

### Why there's no source freshness check

Your standard is source freshness on every ingested table. Freshness asks "how old is the newest data, compared with now?", but our data is from 2023 and is *replayed*, so it would always say "two years stale". The test `assert_every_arrived_month_has_demand` replaces it with the question that actually matters here: did every month that has arrived produce demand?

### Daylight saving time: a real-data surprise

The single busiest zone-hour in the whole dataset is **East Village, 1am, 5 November 2023, with 1,106 trips**. That's the night clocks go back, so **1am happened twice**, and both hours' trips land in one row. The spring-forward night has the opposite: a 2am hour that never existed, with 0 trips. TLC timestamps are local clock time with no time zone.

We leave it as is. It's 2 hours a year, and the model will see them as noise. But it's a good reminder that real data has quirks you only find by looking.

---

## 2. Code walkthrough

All dbt files live in `dbt/`. **Always run dbt from inside that folder**, because the paths to `../data/` are relative.

### Project setup

- `dbt_project.yml`: project name, and per-layer defaults (`clean` → views in schema `clean`, `prod` → tables in schema `prod`, seeds → schema `raw`).
- `profiles.yml`: connection settings. One DuckDB file, `../data/warehouse.duckdb`. It lives in the repo (not `~/.dbt/`) because there are no secrets in it.
- `macros/generate_schema_name.sql`: dbt normally names custom schemas `main_clean`, `main_prod`. This macro makes them plain `clean` and `prod`.

### `models/raw/_tlc__sources.yml`

Declares two sources, `tlc.yellow_trips` and `tlc.taxi_zones`, each with an `external_location` that tells dbt-duckdb to read the files directly. `union_by_name = true` copes with columns changing between years. `filename = true` adds the file name, which becomes `source_month`.

### `models/clean/stg_tlc__yellow_trips.sql`

1. `select distinct *`: drops exact duplicate records. The full record is compared, so two genuinely different trips are never merged.
2. `md5(cast(source as varchar)) as trip_sk`: TLC has no trip ID, so we make a **surrogate key** by hashing the whole raw record.
3. Renames (`PULocationID` → `pickup_zone_id`) and casts. That's all. No filtering here.

It's materialised as a **table**, not a view. Hashing and de-duplicating 41M rows takes about 25 seconds; as a view, that work would repeat for every model and test that reads it.

`stg_tlc__taxi_zones` is a table too, for a different reason: as a view it would keep the relative path `../data/raw/taxi_zone_lookup.csv` and only work when queried from inside `dbt/`.

### `models/prod/fct_zone_hour_demand.sql`

Read it top to bottom, one CTE (Common Table Expression, a named `with` block) at a time:

| CTE | Job |
|---|---|
| `zones` | the 263 real zones (drops 264 Unknown / 265 Outside NYC) |
| `arrived_months` | which monthly files exist |
| `hours` | every hour of each arrived month, via `range(month_start, month_start + 1 month, 1 hour)` |
| `spine` | zones × hours: the complete calendar |
| `hourly_trips` | counts per zone-hour, **dropping stray-dated trips** (`strftime(pickup_at, '%Y-%m') = source_month`) |
| final select | spine left join counts, `coalesce(trips, 0)`, plus the surrogate key `zone_hour_sk` |

Hours are generated **per arrived month**. If a month's file is missing, its hours are missing too, rather than silently filled with zeros. A zero-filled month would look like "nobody took a taxi in June", which is false.

### `models/prod/mart_demand_features.sql`

One `window zone_history as (partition by pickup_zone_id order by pickup_hour_at)`, reused by every lag. Named windows keep the feature definitions short and consistent.

- `lag(trips, 24) over zone_history`: correct *because* the spine guarantees one row per hour.
- `avg(trips) over (zone_history rows between 191 preceding and 24 preceding)`: the 168 hours from 191 to 24 hours before the target hour. The `case when row_number() > 191` makes it null until a full week of history exists, so it's never a misleading partial average.
- `is_holiday`: a left join to the `us_federal_holidays` **seed**, a small CSV checked into the repo and loaded by `dbt seed`.

### YAML docs and tests

- `models/clean/_clean__models.yml` and `models/prod/_prod__models.yml` describe every model and every column, and declare the generic tests.
- `dbt/tests/*.sql` holds the 5 singular tests. Each one starts with a comment saying what rule it protects.

---

## 3. What the build produced

`dbt build` creates 4 models and 1 seed, and runs 35 tests, all passing, in about 27 seconds on your M5.

| Check | Result |
|---|---|
| Rows in `fct_zone_hour_demand` | **2,499,552** = 263 zones × 9,504 hours (13 months) ✓ |
| Stray-dated trips dropped | **748**, exactly the total `explore` found in Chapter 1 ✓ |
| Zone-hours with zero trips | **62.2%** |
| Zones averaging < 1 trip/hour | **184** of 263 (2 zones had no pickups at all) |
| Nulls in `lag_24h` / `lag_168h` / `rolling_mean_7d` | 263 × 24 / 263 × 168 / 263 × 191, the first day / week of history, as designed ✓ |
| Holiday days flagged | 15 (2023 plus 1 Jan and 15 Jan 2024) ✓ |

A slice of JFK on 4 July 2023 (a holiday):

| Hour | trips | lag_24h | lag_168h | rolling_mean_7d |
|---|---|---|---|---|
| 16:00 | 467 | 356 | 412 | 235.4 |
| 17:00 | 350 | 282 | 349 | 234.3 |
| 18:00 | 367 | 299 | 373 | 233.5 |

"Last week" (`lag_168h`) is already a decent guess. Chapter 3 finds out whether a model can do better.

---

## 4. Hands-on

```bash
cd ~/Projects/taxi-demand-mlops/dbt
uv run dbt build
```
Expect `PASS=40` (4 models, 1 seed, 35 tests).

**Browse the documentation dbt generates from your YAML:**
```bash
uv run dbt docs generate
uv run dbt docs serve
```
It opens in your browser. Click `mart_demand_features`, then the lineage graph button (bottom right) to see raw → clean → prod. Press Ctrl-C in the terminal to stop it.

**Query the features.** From the project root, start `uv run python`:
```python
import duckdb
con = duckdb.connect("data/warehouse.duckdb", read_only=True)

con.sql("""
    select pickup_hour_at, trips, lag_24h, lag_168h, round(rolling_mean_7d, 1) as rolling_mean_7d, is_holiday
    from prod.mart_demand_features
    where pickup_zone_id = 132
      and pickup_hour_at between '2023-07-03 16:00' and '2023-07-04 19:00'
""").show()

con.close()
```
Always `con.close()` (or exit Python) before running dbt again. See experiment 3.

### Browse it in the DuckDB UI

DuckDB has a web UI for clicking through tables and running SQL. From the project root:

```bash
uv run python -m taxi_mlops.duckdb_ui
```

Your browser opens http://localhost:4213. In the left panel, under **Attached databases → warehouse**, you'll find `raw` (the holiday seed), `clean` (`stg_*`) and `prod` (`fct_zone_hour_demand`, `mart_demand_features`). Click a table to preview it, or start a notebook (**+** next to *Notebooks*) and run SQL. Use full names like `warehouse.prod.mart_demand_features`.

- The warehouse is attached **read-only**, so nothing you do in the UI can change it.
- The UI's web page is downloaded from DuckDB's site, but your queries run on your laptop. You don't need to sign in to MotherDuck.
- While the UI is open, `dbt build` fails with the lock error (experiment 3 below). Press **Ctrl-C** in its terminal first.

### Try this

1. **Break a lag.** In `models/prod/mart_demand_features.sql`, change `lag(demand.trips, 24)` to `lag(demand.trips, 23)`. Run:
   ```bash
   uv run dbt build --select mart_demand_features+
   ```
   `assert_lags_match_history` fails with about **1 million** bad rows, while every generic test still passes. Only the test that knows what the feature *means* catches it. Change it back.

2. **Lose a month.** From the project root:
   ```bash
   mkdir data/aside && mv data/raw/yellow_tripdata_2023-06.parquet data/aside/
   cd dbt && uv run dbt build
   ```
   Two tests fail:
   - `assert_lags_match_history`, with **44,184** rows (263 zones × the 168 hours of early July that look back across the hole)
   - `assert_rolling_mean_matches_history`

   `assert_spine_complete` still **passes**, because every month that's present is complete. Why does that matter? Put it back:
   ```bash
   cd .. && mv data/aside/yellow_tripdata_2023-06.parquet data/raw/ && rmdir data/aside
   cd dbt && uv run dbt build
   ```

3. **Fight over the database file.** Leave a Python shell open with `duckdb.connect("data/warehouse.duckdb", read_only=True)`, then run `uv run dbt build` in another terminal. You get `Could not set lock on file`.
   - **The rule:** DuckDB allows **one process that writes, or several that only read, never both at once**. Even a read-only connection blocks dbt. Close the shell and dbt works again.
   - **Why it matters later:** in Chapter 5 the API must not hold the database open while Airflow rebuilds it.

### Gotchas we hit building this

- **Tests "missing" from `dbt build`?** dbt caches what it parsed. If YAML was written before its model's `.sql` file existed, run once with `uv run dbt build --no-partial-parse`.
- **The warehouse file is large (about 3 GB)** and never shrinks: DuckDB reuses freed space but keeps the file size. It's completely derived from `data/raw/`, so it's safe to delete `data/warehouse.duckdb` and run `dbt build` to recreate it.

---

## 5. Check yourself

<details>
<summary>1. What's the difference between a feature and the target? Give one of each from this project.</summary>

The target is what the model predicts (<code>trips</code>). A feature is an input it uses to predict (for example <code>lag_168h</code>, trips in the same zone and hour a week ago).
</details>

<details>
<summary>2. Why does the table need a row for hours with zero trips?</summary>

Lags are computed by row position. Without zero rows, "24 rows back" isn't "24 hours back", so every lag in quiet zones would be silently wrong. Also, zero is a real, important value to predict: 62% of zone-hours are zero.
</details>

<details>
<summary>3. Why is there no <code>lag_1h</code> feature, even though it would predict well?</summary>

We forecast a day ahead, so a feature may only use hours that started 24+ hours before the target hour (a midnight forecast covers the whole next day). The previous hour isn't known yet when tomorrow's forecast is made; using it is data leakage: great test scores, unusable in production.
</details>

<details>
<summary>4. What is training/serving skew, and how does this design avoid it?</summary>

The model sees features computed one way in training and another way in production. Here training (Ch3) and serving (Ch5) both get their features from the same dbt model, <code>mart_demand_features</code>, so there's only one definition of each feature.
</details>

<details>
<summary>5. A colleague changes a lag from 24 to 23. Which test catches it and why do the generic tests miss it?</summary>

<code>assert_lags_match_history</code>, because it recomputes the lag independently by joining on time. Generic tests check shape (unique, not null, valid values), and a wrong-but-valid number passes all of them.
</details>

<details>
<summary>6. Why are hours generated per arrived month instead of from the first to the last date?</summary>

So a missing month stays visibly missing. Filling it with zeros would invent "no demand" for a whole month, and the model would learn something false.
</details>

---

**Next:** Chapter 3 — Train & track experiments (MLflow)
