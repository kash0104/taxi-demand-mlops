# Chapter 1 — Get the data, explore it

**Goal of this chapter:** download real NYC taxi data, understand what's in it, and find out what the data can (and can't) tell us before we build anything on top of it.

---

## 1. Concept

### The dataset

NYC's **TLC** (Taxi & Limousine Commission) publishes every yellow-cab trip, one file per month, about 2 months after the month ends. Each row is one trip:

| Column | Meaning | Do we use it? |
|---|---|---|
| `tpep_pickup_datetime` | when the meter started | ✅ — this defines *which hour* a trip belongs to |
| `PULocationID` | pickup **taxi zone** (1–263) | ✅ — this defines *where* |
| `tpep_dropoff_datetime`, `DOLocationID` | when/where the trip ended | not for demand |
| `fare_amount`, `total_amount`, `trip_distance` | money and distance | not for demand |
| `cbd_congestion_fee` | Manhattan congestion charge — **only exists from Jan 2025** | for the congestion check only |

NYC is split into **263 taxi zones** (plus 264 "Unknown" and 265 "Outside NYC"). `taxi_zone_lookup.csv` maps each zone ID to a borough, a zone name, and a **service zone**:

- **Yellow Zone** — Manhattan's core, where most yellow-cab pickups happen
- **Boro Zone** — the outer boroughs and upper Manhattan
- **Airports** — JFK and LaGuardia
- **EWR** — Newark Airport

Our forecasting target is simply: **count of pickups per zone per hour.**

### Parquet: why the files are in this format

A CSV stores data **row by row**. Parquet stores it **column by column**, compressed.

> **Analogy:** a CSV is a stack of filled-in forms — to find every pickup time you flip through every whole form. Parquet is a filing cabinet with one drawer per question — open the "pickup time" drawer and the "zone" drawer, ignore the other 17.

Our queries only need 2 of the 19 columns, so Parquet lets DuckDB skip roughly 90% of the file. This is the same reason Redshift, Athena and Snowflake store data in columns.

### DuckDB: a warehouse on your laptop

**DuckDB** is an analytical database that runs *inside* your Python process — no server, no install beyond `pip`. Think of it as "SQLite for analytics" or a laptop-sized Redshift.

Its superpower here: it can query Parquet files **where they sit**, with `read_parquet('data/raw/*.parquet')`. No load step. If you've used Redshift Spectrum or Athena over S3, it's the same idea.

### EDA: look before you model

**EDA** (Exploratory Data Analysis) means poking at the data before building anything. We want three answers:

1. **Is the data what we think it is?** (row counts, date ranges)
2. **Is anything broken?** (data quality problems)
3. **What does the target look like?** (patterns the model should learn)

Skipping EDA is how teams spend a week tuning a model on broken data.

### Data quality: stray-dated trips

The file `yellow_tripdata_2024-01.parquet` *should* contain only January 2024 trips. It doesn't — it contains a handful of trips dated in other months, sometimes other years (meter clock errors, late uploads). If we counted those, we'd invent demand in hours that never had any data. In Chapter 2, dbt filters them out.

### Data leakage: why `data/peek/` exists

**Data leakage** is when a model, during training or testing, sees information it wouldn't have at prediction time. It produces brilliant offline scores and disappointing real-world results.

> **Analogy:** a student who has seen the exam answers. Great mark, learned nothing.

Our pipeline pretends it's living through 2024–2025 one month at a time. So it must only ever see months that have "arrived". The folder `data/raw/` *is* "what has arrived so far" — dbt reads everything in it.

For the congestion check below we need to peek at January 2025 *now*. That file goes in `data/peek/`, which the pipeline never reads. The folder name says what it is: a deliberate, contained look at the future, for human eyes only.

### Why check congestion pricing now?

On **5 January 2025** New York started charging vehicles entering Manhattan below 60th Street. That's a real-world change that *might* shift taxi demand — exactly what drift detection (Chapter 7) is meant to catch.

But our model only sees **pickup counts**. If the charge barely moved pickup counts, there's no drift to detect, and we'd rather know that now than in Chapter 8.

---

## 2. Code walkthrough

### `src/taxi_mlops/months.py`

Two tiny helpers. `parse_month("2024-03")` turns text into a date and rejects anything that isn't a real `YYYY-MM`. `month_range("2023-11", "2024-02")` lists every month in between. Every script that takes a month uses these, so bad input fails the same way everywhere.

### `src/taxi_mlops/ingest.py`

The downloader. Three design choices worth knowing — they're standard data-engineering habits:

1. **Atomic writes.** It downloads to `yellow_tripdata_2024-01.parquet.part` and renames to the real name only when the download completes. A rename is instant and all-or-nothing. Before renaming, it checks the file is complete: the byte count must match what the server promised (`Content-Length`), and a Parquet file must start and end with the marker bytes `PAR1`. That second check catches a Wi-Fi login page saved by mistake. If anything is wrong, or the download fails or is interrupted with Ctrl-C, the `.part` file is deleted, so a broken file can never sit in `data/raw/` being skipped as "already present".
2. **Idempotent.** If the file already exists, it's skipped. Running the same command twice gives the same result and does no extra work. Every step in an MLOps pipeline should be safe to re-run, because schedulers retry things.
3. **Clear failures.** Asking for a month TLC hasn't published yet gives `HTTP 403` from their server; the code turns that into a message that says which URL failed and why that probably happened.

### `src/taxi_mlops/explore.py`

Each function is one SQL query, returned as a DuckDB **relation** (a query you can `.show()` or `.fetchall()`):

- `_trips()` builds the `read_parquet(...)` call with two options:
  - `union_by_name = true` — line up columns by name, so a 2025 file (which has `cbd_congestion_fee`) and a 2024 file (which doesn't) can be read together
  - `filename = true` — adds a `filename` column, so we know which monthly file each row came from
- `FILE_MONTH` — a regex that pulls `2024-01` out of the file name
- `trips_per_month`, `stray_trips`, `busiest_zones`, `hourly_profile` — the EDA queries
- `congestion_check` — pickups per service zone, before vs after, with % change
- `cbd_fee_share` — what fraction of Jan 2025 trips paid the congestion fee

### Tests

`tests/test_explore.py` builds tiny fake Parquet files (3–5 trips) and checks each query returns exactly the right numbers. This is how we know the SQL is right without needing 700 MB of real data.

---

## 3. What the real data showed

These are the real numbers from `uv run python -m taxi_mlops.explore`, run on 2023-01 → 2024-01.

### Volume and seasonality

**41.3 million trips** across 13 files, between 2.8M and 3.5M per month.

| Month | Trips | | Month | Trips |
|---|---|---|---|---|
| 2023-01 | 3,066,766 | | 2023-07 | 2,907,108 |
| 2023-02 | 2,913,955 | | 2023-08 | 2,824,209 |
| 2023-03 | 3,403,766 | | 2023-09 | 2,846,722 |
| 2023-04 | 3,288,250 | | 2023-10 | 3,522,285 |
| 2023-05 | 3,513,649 | | 2023-11 | 3,339,715 |
| 2023-06 | 3,307,234 | | 2023-12 | 3,376,567 |
| | | | 2024-01 | 2,964,624 |

There's a summer dip (July–September) and peaks in May and October. That's **seasonality**: a pattern that repeats every year.

It matters later. If Chapter 7 compared August with an average of the whole year, it would shout "drift!" every summer. That's why drift checks compare a month with **the same month last year**.

### Stray-dated trips

Every file has some trips from outside its own month: between 18 and 189 per file. That's under 0.01% of trips, but real. We already fixed one query because of them: `hourly_profile` was counting each stray trip as an hour with a single trip, which dragged the averages down. The test `test_hourly_profile_splits_weekday_and_weekend_and_ignores_strays` now pins that fix. In Chapter 2, dbt drops stray trips for the whole pipeline.

### Where demand is

| Rank | Zone | Borough | Trips (13 months) |
|---|---|---|---|
| 1 | JFK Airport | Queens | 2,137,544 |
| 2 | Upper East Side South | Manhattan | 1,934,503 |
| 3 | Midtown Center | Manhattan | 1,909,512 |
| 4 | Upper East Side North | Manhattan | 1,733,049 |
| 5 | Midtown East | Manhattan | 1,460,470 |
| 7 | LaGuardia Airport | Queens | 1,394,792 |

Yellow-cab demand is concentrated in Manhattan and at the airports. Most of the 263 zones are far quieter. In Chapter 2 you'll see how many zone-hours have zero trips, and why that shapes the model choice in Chapter 3.

### When demand happens

Average city-wide trips per clock hour:

| Hour | Weekday | Weekend |
|---|---|---|
| 00:00 | 2,055 | **5,185** |
| 03:00 | 377 | 2,104 |
| 04:00 | **372** (quietest) | 1,141 |
| 08:00 | 4,735 | 1,975 |
| 12:00 | 5,741 | 5,581 |
| 18:00 | **7,848** (busiest) | 6,160 |
| 22:00 | 5,644 | 4,784 |

- **Weekdays** follow commuters: demand ramps up from 6am, and the evening peak around 6pm is the busiest hour of the week.
- **Weekends** follow nightlife: midnight has 2.5× weekday demand, and 3am has 5–6×, while mornings are quiet.

So **hour of day × day of week** carries a lot of signal. Those become features in Chapter 2.

### The congestion-pricing check

To judge whether 2025 is unusual, compare it with a normal year:

| Pickups by service zone | Jan 2023 → Jan 2024 (normal year) | Jan 2024 → Jan 2025 (congestion pricing starts) |
|---|---|---|
| **Total** | 3.07M → 2.96M (**−3%**) | 2.96M → 3.48M (**+17%**) |
| Yellow Zone (Manhattan core) | −2.6% | **+16.2%** |
| Boro Zone (outer boroughs) | +8.8% | **+72.7%** |
| Airports | −5.8% | +0.4% |

**65%** of January 2025 trips paid the congestion fee.

**What this tells us:** 2025 is a genuine break. A normal year moves a few percent; this one moved 17% overall, and very unevenly: outer boroughs up 73%, airports flat. A model trained on 2024 will under-forecast many zones in 2025. That is exactly what the performance and drift checks in Chapters 7–8 should catch.

**What it doesn't tell us:** *why*. You might expect a congestion charge to *reduce* Manhattan taxi pickups, and it didn't. Possible reasons include faster traffic, or taxis becoming relatively cheaper than app-based rides, but one before/after comparison can't separate causes. That's fine for MLOps: the system's job is to **detect the change and adapt**, not to explain it.

> **Lesson:** never assume the direction of drift. Measure it.

The `N/A` row is zones 264/265 (unknown or outside NYC). Chapter 2 drops them.

---

## 4. Hands-on

From the project folder (`~/Projects/taxi-demand-mlops`):

```bash
uv run python -m taxi_mlops.ingest 2023-01 2024-01
```
Every line should say `already present` — the files are already downloaded. That's idempotency.

```bash
uv run python -m taxi_mlops.explore
```
Prints trips per month, stray trips, busiest zones, and the hourly profile.

```bash
uv run python -m taxi_mlops.explore --congestion
```
Prints the January 2024 vs January 2025 comparison. It needs the January 2025 file in `data/peek/`; on a fresh copy of the project, fetch it first with `uv run python -m taxi_mlops.ingest 2025-01 --dest data/peek`.

### Query the data yourself

Open a Python shell with `uv run python`, then:

```python
import duckdb
duckdb.sql("select count(*) from 'data/raw/yellow_tripdata_2023-07.parquet'")
```

Try these:

```python
# Busiest hour of the whole week (day 0 = Sunday)
duckdb.sql("""
    select dayofweek(tpep_pickup_datetime) as dow, hour(tpep_pickup_datetime) as hr, count(*) as trips
    from 'data/raw/*.parquet'
    group by all order by trips desc limit 5
""")

# JFK (zone 132) vs LaGuardia (zone 138), trips per month
duckdb.sql("""
    select strftime(tpep_pickup_datetime, '%Y-%m') as month,
           count(*) filter (where PULocationID = 132) as jfk,
           count(*) filter (where PULocationID = 138) as lga
    from 'data/raw/*.parquet'
    where tpep_pickup_datetime >= '2023-01-01' and tpep_pickup_datetime < '2024-02-01'
    group by month order by month
""")

# What columns does a file have?
duckdb.sql("describe select * from 'data/peek/yellow_tripdata_2025-01.parquet'")
```

### Try this

1. **Interrupt a download.** Download one more month and press **Ctrl-C** halfway:
   ```bash
   uv run python -m taxi_mlops.ingest 2024-02 --dest data/scratch
   ```
   Then `ls data/scratch`. There's no half-written `.parquet` file and no `.part` file — that's the atomic write at work. Clean up with `rm -rf data/scratch`.
2. **Ask for the future.** `uv run python -m taxi_mlops.ingest 2030-01 --dest data/scratch` — read the error message. Then try a typo: `uv run python -m taxi_mlops.ingest 2024-13`.
3. **See schema drift.** Run `describe` on `data/raw/yellow_tripdata_2023-01.parquet` and on the 2025 peek file, and compare the last few columns. You'll find two differences: `airport_fee` became `Airport_fee` (from February 2023 on), and 2025 adds `cbd_congestion_fee`. Real data sources change shape without warning, which is why `union_by_name = true` matters when one query reads both.

---

## 5. Check yourself

<details>
<summary>1. Why is Parquet faster than CSV for our queries?</summary>

Parquet stores data by column. Our queries read 2 of 19 columns, so DuckDB skips most of each file. CSV forces reading every row in full.
</details>

<details>
<summary>2. What does "idempotent" mean, and why does an MLOps pipeline need it?</summary>

Running it twice gives the same result as running it once. Schedulers like Airflow retry failed tasks, and backfills re-run old dates — every step must be safe to repeat.
</details>

<details>
<summary>3. How does the downloader guarantee no half-written files?</summary>

It writes to a <code>.part</code> file, checks the byte count against the server's <code>Content-Length</code> and the <code>PAR1</code> markers, and only then renames it. A rename is atomic; on any error or check failure (including Ctrl-C) the <code>.part</code> file is deleted. The size check matters because Python doesn't raise an error when a server closes the connection early.
</details>

<details>
<summary>4. What is data leakage? Give an example from this project.</summary>

The model seeing information it wouldn't have at prediction time. Example: if January 2025 data sat in <code>data/raw/</code> while we "replay" 2024, features and evaluation would use future data and look better than they really are. That's why it lives in <code>data/peek/</code>.
</details>

<details>
<summary>5. What are stray-dated trips, and what would happen if we kept them?</summary>

Trips inside a monthly file whose pickup time is in a different month or year. Kept as-is, they'd create demand in hours outside the months we actually have data for, and break the hourly time series the model learns from.
</details>

<details>
<summary>6. Why check the congestion-pricing effect before building drift detection?</summary>

Because the project's "drift story" depends on it. If pickup counts had barely changed, there would be little drift to detect, and it's better to know that now than in Chapter 8. (The check found a big, uneven shift: +17% overall and +73% in the outer boroughs, against −3% in a normal year.)
</details>

---

**Next:** [Chapter 2 — Build features (dbt)](02-build-features.md)
