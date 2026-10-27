# Chapters 0–2: Data Foundation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A runnable repo that downloads NYC yellow-taxi data, explores it, and builds a tested zone × hour feature table with dbt on DuckDB — plus the Chapter 0, 1 and 2 learning guides.

**Architecture:** A `uv` Python project (`src/taxi_mlops`) holds paths, month helpers, the downloader and exploration queries. Raw monthly Parquet files land in `data/raw/` — that folder *is* "what has arrived so far." A dbt project in `dbt/` reads those files in place (no load step) and builds `raw → clean → prod` in `data/warehouse.duckdb`.

**Tech Stack:** Python 3.12, uv, DuckDB, dbt-core + dbt-duckdb, pytest. Pin latest stable versions via `uv.lock`.

**Spec:** `docs/superpowers/specs/2026-10-27-taxi-demand-mlops-design.md`

Later plans: Chapters 3–5 (MLflow, registry, FastAPI), Chapters 6–8 (Airflow, Evidently, closed loop), Chapter 9 (AWS mapping). Each is written after the previous chapters land.

## Global Constraints

- Python **3.12** (`requires-python = ">=3.12,<3.13"`), managed by **uv**.
- dbt layers named **`raw` → `clean` → `prod`**. `clean` = rename, cast, deduplicate only — no filtering, no business logic.
- `unique` + `not_null` tests on every primary key. Composite keys become one surrogate column (no `dbt_utils`).
- YAML docs for every `prod` model and every `prod` column.
- Source freshness is replaced by singular tests (spec §8): every arrived month has demand rows, and no rows fall outside arrived months.
- No code comments unless the *why* is non-obvious. The chapter guides carry the explanation.
- No abstractions beyond what a chapter needs. Plain, linear code.
- Every chapter guide follows the spec §2 template: **Concept → Code walkthrough → Hands-on → Check yourself** (4–6 questions, answers in `<details>`). Plain English, acronyms defined on first use, at least one analogy.
- Neutral pronouns (they/them) for Kashyap in all docs.
- Small, focused commits, conventional commit messages, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Downloading TLC data needs Kashyap's explicit OK in chat** before the first real download.

## Review Focus

1. **Interrupted download** (Ctrl-C, Wi-Fi drop) must not leave a half-written Parquet file in `data/raw/`; a later dbt glob would choke on it. Expected: write to `<name>.part`, rename only on success. → test in Task 2.
2. **Month not yet published or mistyped** (`2030-01`, `2024-13`) must fail with a message naming the URL or the bad input, not a bare traceback or an empty file. → tests in Task 2.
3. **Stray-dated trips** (TLC files contain pickups from other months/years) must not create phantom hours or months. → `assert_no_hours_outside_arrived_months` in Task 5.
4. **Schema changes across years** (2025 files add `cbd_congestion_fee`) must read alongside older files. Expected: `union_by_name`; the column is null before 2025. → congestion check in Task 3 reads a 2024 file and a 2025 file together.
5. **Re-running anything** (ingest, explore, `dbt build`) must be safe and give the same result. → `test_download_skips_existing_file` in Task 2; dbt tables are fully rebuilt each run.

---

## File Structure

```
.
├── README.md                         # Portfolio front page (skeleton now, filled in Ch8)
├── pyproject.toml / uv.lock / .python-version
├── .gitignore                        # data/, .venv/, dbt/target/, dbt/logs/, .dashboard/
├── src/taxi_mlops/
│   ├── __init__.py
│   ├── config.py                     # every path, URL and date window — one place
│   ├── months.py                     # "YYYY-MM" parsing and ranges
│   ├── ingest.py                     # downloads TLC files (CLI)
│   └── explore.py                    # Ch1 exploration + congestion check (CLI)
├── tests/
│   ├── test_config.py
│   ├── test_months.py
│   ├── test_ingest.py
│   └── test_explore.py
├── dbt/
│   ├── dbt_project.yml / profiles.yml
│   ├── macros/generate_schema_name.sql
│   ├── seeds/us_federal_holidays.csv
│   ├── models/raw/_raw__sources.yml
│   ├── models/clean/clean_yellow_trips.sql, clean_taxi_zones.sql, _clean__models.yml
│   ├── models/prod/zone_hour_demand.sql, demand_features.sql, _prod__models.yml
│   └── tests/assert_*.sql            # singular tests
├── data/                             # git-ignored: raw/, peek/, warehouse.duckdb
└── docs/chapters/00-project-setup.md, 01-get-the-data.md, 02-build-features.md
```

---

### Task 1: Project skeleton (Chapter 0)

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `README.md`, `src/taxi_mlops/__init__.py`, `src/taxi_mlops/config.py`
- Test: `tests/test_config.py`
- Create: `docs/chapters/00-project-setup.md`

**Interfaces:**
- Produces (`taxi_mlops.config`):
  - `PROJECT_ROOT: Path`: repo root, resolved from `__file__`
  - `DATA_DIR = PROJECT_ROOT / "data"`, `RAW_DIR = DATA_DIR / "raw"`, `PEEK_DIR = DATA_DIR / "peek"`, `WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"`
  - `TRIP_URL_TEMPLATE = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"`
  - `ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"`
  - `HISTORY_START, HISTORY_END = "2023-01", "2023-12"`; `REPLAY_START, REPLAY_END = "2024-01", "2025-12"`

- [ ] **Step 1:** `git init`. Run `uv init --package --name taxi-demand-mlops --python 3.12`, then set `[tool.uv.build-backend] module-name = "taxi_mlops"` and move the generated package to `src/taxi_mlops/`. Run `uv add duckdb dbt-core dbt-duckdb` and `uv add --dev pytest`.
- [ ] **Step 2: Write the failing test** `tests/test_config.py`:

```python
from taxi_mlops import config

def test_project_root_contains_pyproject():
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()

def test_data_paths_live_under_data_dir():
    for p in (config.RAW_DIR, config.PEEK_DIR, config.WAREHOUSE_PATH):
        assert config.DATA_DIR in p.parents

def test_trip_url_template_formats_month():
    assert config.TRIP_URL_TEMPLATE.format(month="2024-01").endswith("/yellow_tripdata_2024-01.parquet")
```

- [ ] **Step 3:** Run `uv run pytest tests/test_config.py -v`. Expected: FAIL (`ImportError` / missing attributes).
- [ ] **Step 4:** Write `config.py` with exactly the constants above.
- [ ] **Step 5:** Run `uv run pytest -v`. Expected: 3 passed.
- [ ] **Step 6:** Write `.gitignore` (`data/`, `.venv/`, `__pycache__/`, `dbt/target/`, `dbt/logs/`, `dbt/.user.yml`, `.dashboard/`, `*.part`). Write the `README.md` skeleton: title, one-paragraph pitch, chapter table linking to `docs/chapters/`, and a "How to run" placeholder.
- [ ] **Step 7:** Write `docs/chapters/00-project-setup.md`. Cover: what MLOps is (analogy: DevOps where the *data* changes under you too); the closed loop from spec §6 as a diagram; the tool map (spec §6 table) with one line on *why* each tool; uv and lockfiles (reproducibility is an MLOps principle); repo layout; why `config.py` is the one place for paths. Hands-on: `uv sync`, `uv run pytest`, `uv run python -c "from taxi_mlops import config; print(config.RAW_DIR)"`, then delete `.venv` and recreate it with `uv sync` to see reproducibility. Check yourself: 4–6 questions.
- [ ] **Step 8: Commit** spec, plan, skeleton and guide: `chore: project skeleton and chapter 0 guide`.

---

### Task 2: Month helpers and downloader (Chapter 1 code)

**Files:**
- Create: `src/taxi_mlops/months.py`, `src/taxi_mlops/ingest.py`
- Test: `tests/test_months.py`, `tests/test_ingest.py`

**Interfaces:**
- Consumes: `config.RAW_DIR`, `config.TRIP_URL_TEMPLATE`, `config.ZONES_URL`
- Produces:
  - `months.parse_month(text: str) -> datetime.date`: first day of the month. `ValueError` mentioning the input for anything other than a valid `YYYY-MM`.
  - `months.month_range(start: str, end: str) -> list[str]`: inclusive. `ValueError` if `start > end`.
  - `ingest.trip_url(month: str) -> str`
  - `ingest.download(url: str, dest: Path) -> Path`: skips the download if `dest` exists; streams to `dest` + `".part"` and renames on success; on `HTTPError` deletes the `.part` file and raises `RuntimeError` containing the URL, the HTTP code, and the hint that TLC publishes about 2 months late.
  - `ingest.download_month(month: str, dest_dir: Path = RAW_DIR) -> Path`: `dest_dir / f"yellow_tripdata_{month}.parquet"`
  - `ingest.download_zones(dest_dir: Path = RAW_DIR) -> Path`: `dest_dir / "taxi_zone_lookup.csv"`
  - `ingest.main(argv: list[str] | None = None) -> None`: CLI `python -m taxi_mlops.ingest START [END] [--dest DIR]`. Downloads zones plus every month in range. Prints one line per file (`downloaded` / `already present`).
  - The HTTP call goes through `urllib.request.urlopen(Request(url, headers={"User-Agent": "taxi-demand-mlops"}))`, imported into the `ingest` module namespace so tests can monkeypatch `taxi_mlops.ingest.urlopen`.

- [ ] **Step 1: Write the failing tests** `tests/test_months.py`:

```python
import datetime, pytest
from taxi_mlops.months import parse_month, month_range

def test_parse_month():
    assert parse_month("2024-03") == datetime.date(2024, 3, 1)

@pytest.mark.parametrize("bad", ["2024-13", "2024-1", "24-01", "2024/01", ""])
def test_parse_month_rejects_bad_input(bad):
    with pytest.raises(ValueError, match="YYYY-MM"):
        parse_month(bad)

def test_month_range_crosses_year():
    assert month_range("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]

def test_month_range_single():
    assert month_range("2024-01", "2024-01") == ["2024-01"]

def test_month_range_rejects_reversed():
    with pytest.raises(ValueError):
        month_range("2024-02", "2024-01")
```

`tests/test_ingest.py`. Use a fake `urlopen` that returns `io.BytesIO(b"data")`, one that raises `HTTPError(url, 403, ...)`, and one whose `.read` raises `OSError` partway through:

```python
def test_trip_url():
    assert trip_url("2024-01") == "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"

def test_download_writes_file(tmp_path, monkeypatch): ...      # dest exists, content == b"data", no .part left
def test_download_skips_existing_file(tmp_path, monkeypatch): ...  # pre-existing file untouched; fake urlopen never called
def test_download_http_error_is_clear(tmp_path, monkeypatch): ...  # RuntimeError matching "403" and the URL; dest and .part absent
def test_interrupted_download_leaves_no_file(tmp_path, monkeypatch): ...  # OSError propagates; dest absent
def test_main_downloads_zones_and_each_month(tmp_path, monkeypatch): ...  # main(["2023-12","2024-01","--dest",str(tmp_path)]) → 3 files
```

- [ ] **Step 2:** Run `uv run pytest tests/test_months.py tests/test_ingest.py -v`. Expected: FAIL (modules missing).
- [ ] **Step 3:** Implement `months.py`: use `re.fullmatch(r"\d{4}-\d{2}", text)` plus a month in 1–12.
- [ ] **Step 4:** Implement `ingest.py`: stream with `shutil.copyfileobj`; in `try/except`, delete the `.part` file on any exception, then re-raise (or wrap if it's an `HTTPError`).
- [ ] **Step 5:** Run `uv run pytest -v`. Expected: all pass.
- [ ] **Step 6: Commit:** `feat: month helpers and TLC downloader`.

---

### Task 3: Download, explore, congestion check (Chapter 1)

**Files:**
- Create: `src/taxi_mlops/explore.py`
- Test: `tests/test_explore.py`
- Create: `docs/chapters/01-get-the-data.md`

**Interfaces:**
- Consumes: `config.RAW_DIR`, `config.PEEK_DIR`
- Produces (`taxi_mlops.explore`). Each function takes an open `duckdb.DuckDBPyConnection` and returns a `duckdb.DuckDBPyRelation`; `main` calls `.show()`:
  - `trips_per_month(con, raw_dir: Path) -> rel` columns `(file_month: str, trips: int)`, where `file_month` comes from the file name (`filename = true`)
  - `stray_trips(con, raw_dir: Path) -> rel` columns `(file_month, stray_trips)`: rows whose `tpep_pickup_datetime` falls outside the file's month
  - `busiest_zones(con, raw_dir: Path, limit: int = 10) -> rel` columns `(zone_id, borough, zone, trips)`
  - `hourly_profile(con, raw_dir: Path) -> rel` columns `(hour, avg_trips_weekday, avg_trips_weekend)`: average trips per clock-hour across the city
  - `congestion_check(con, before: Path, after: Path, zones: Path) -> rel` columns `(service_zone, trips_before, trips_after, pct_change)`, `pct_change` rounded to 1 decimal
  - `cbd_fee_share(con, after: Path) -> rel` one row `(share_paying_cbd_fee: float)`, where `cbd_congestion_fee > 0`
  - `main(argv=None)`: CLI `python -m taxi_mlops.explore [--congestion]`. Without the flag it prints the first four. With it, it compares `RAW_DIR/…2024-01` vs `PEEK_DIR/…2025-01`.
  - All Parquet reads use `read_parquet(..., union_by_name = true, filename = true)`.

- [ ] **Step 1: Write the failing tests.** A fixture writes tiny Parquet files into `tmp_path` with `duckdb COPY (SELECT ...) TO '...parquet'`, using the real TLC column names (`tpep_pickup_datetime`, `PULocationID`, and `cbd_congestion_fee` only in the "after" file), plus a 3-row zones CSV (`LocationID,Borough,Zone,service_zone`):

```python
def test_trips_per_month_counts_by_file(...):   # 2024-01 file with 3 rows → ("2024-01", 3)
def test_stray_trips_found(...):                # one 2023-12-31 pickup in the 2024-01 file → ("2024-01", 1)
def test_congestion_check_pct_change(...):      # Yellow Zone 4 → 3 trips gives pct_change == -25.0
def test_cbd_fee_share(...):                    # 2 of 4 after-trips with fee > 0 → 0.5
def test_before_file_without_fee_column_reads(...):  # congestion_check runs when only "after" has cbd_congestion_fee
```

- [ ] **Step 2:** Run `uv run pytest tests/test_explore.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `explore.py` as plain SQL strings, one per function.
- [ ] **Step 4:** Run `uv run pytest -v`. Expected: all pass.
- [ ] **Step 5 (needs Kashyap's OK):** Run `uv run python -m taxi_mlops.ingest 2023-01 2024-01` (13 months + zones into `data/raw/`), then `uv run python -m taxi_mlops.ingest 2025-01 --dest data/peek`. Expected: 14 Parquet files plus 1 CSV, no `.part` files left.
- [ ] **Step 6:** Run `uv run python -m taxi_mlops.explore` and `... --congestion`. Record the real numbers: trips per month, stray counts, top zones, the congestion result. If Yellow Zone `pct_change` isn't clearly below the other service zones, note "flat" in the spec §11 open questions.
- [ ] **Step 7:** Write `docs/chapters/01-get-the-data.md` using the real numbers from Step 6. Cover:
  - what TLC trip records are
  - Parquet and why columnar storage suits analytics (analogy: a library shelved by topic vs by date)
  - DuckDB as a laptop-sized Redshift that reads files in place
  - the columns that matter
  - stray-dated trips and why they matter later
  - demand shape (rush hours, weekend nights)
  - the congestion check and what it does and doesn't tell us
  - **why `data/peek/` exists**: the pipeline must never see the future. This is a first look at *data leakage*.

  Hands-on: the two commands above, then three queries to try in `uv run python` with `duckdb.sql(...)`. Experiment: rerun ingest and see "already present." Check yourself: 4–6 questions.
- [ ] **Step 8: Commit:** `feat: data exploration and chapter 1 guide`.

---

### Task 4: dbt project, sources, clean layer, holidays seed (Chapter 2a)

**Files:**
- Create: `dbt/dbt_project.yml`, `dbt/profiles.yml`, `dbt/macros/generate_schema_name.sql`, `dbt/seeds/us_federal_holidays.csv`, `dbt/models/raw/_raw__sources.yml`, `dbt/models/clean/clean_yellow_trips.sql`, `dbt/models/clean/clean_taxi_zones.sql`, `dbt/models/clean/_clean__models.yml`

**Interfaces:**
- Consumes: Parquet + CSV in `data/raw/` (Task 3)
- Produces (all dbt commands run from inside `dbt/`, so `../data/...` paths resolve):
  - Project `taxi_demand`, profile `taxi_demand`, target `dev`, DuckDB `path: ../data/warehouse.duckdb`.
  - `generate_schema_name` returns the custom schema as-is, so models land in schemas `raw` (seeds), `clean` and `prod`, not `main_clean`.
  - Sources `raw.yellow_trips` → `read_parquet('../data/raw/yellow_tripdata_*.parquet', union_by_name = true, filename = true)`, and `raw.taxi_zones` → `read_csv('../data/raw/taxi_zone_lookup.csv', header = true)`, set via dbt-duckdb's `external_location`.
  - `clean.clean_yellow_trips` (view): `trip_id` (md5 over all output columns, after `select distinct`), `source_month` (date from file name), `pickup_at`, `dropoff_at` (timestamp), `pickup_zone_id`, `dropoff_zone_id` (int), `passenger_count` (int), `trip_distance_miles`, `fare_amount`, `total_amount`, `cbd_congestion_fee` (double; null before 2025).
  - `clean.clean_taxi_zones` (view): `zone_id` (int), `borough`, `zone_name`, `service_zone`.
  - Seed `raw.us_federal_holidays`: `(holiday_date date, holiday_name varchar)`.

- [ ] **Step 1:** Write the YAML tests first in `_clean__models.yml`: `trip_id` unique + not_null; `pickup_at`, `pickup_zone_id`, `source_month` not_null; `clean_taxi_zones.zone_id` unique + not_null.
- [ ] **Step 2:** `cd dbt && uv run dbt build`. Expected: FAIL (models missing).
- [ ] **Step 3:** Write the project files, profile, macro, sources and both clean models. Clean models only rename, cast and `select distinct`. **No filtering.**
- [ ] **Step 4:** Write the seed with these dates (actual date plus observed date where they differ):
  - **2023:** 01-01, 01-02 (observed), 01-16, 02-20, 05-29, 06-19, 07-04, 09-04, 10-09, 11-10 (observed), 11-11, 11-23, 12-25
  - **2024:** 01-01, 01-15, 02-19, 05-27, 06-19, 07-04, 09-02, 10-14, 11-11, 11-28, 12-25
  - **2025:** 01-01, 01-20, 02-17, 05-26, 06-19, 07-04, 09-01, 10-13, 11-11, 11-27, 12-25
- [ ] **Step 5:** `uv run dbt build`. Expected: seed loaded, 2 views, all tests PASS.
- [ ] **Step 6: Commit:** `feat(dbt): sources, clean layer and holiday seed`.

---

### Task 5: prod layer — demand and features (Chapter 2b)

**Files:**
- Create: `dbt/models/prod/zone_hour_demand.sql`, `dbt/models/prod/demand_features.sql`, `dbt/models/prod/_prod__models.yml`
- Create: `dbt/tests/assert_spine_complete.sql`, `assert_lags_match_history.sql`, `assert_every_arrived_month_has_demand.sql`, `assert_no_hours_outside_arrived_months.sql`
- Create: `docs/chapters/02-build-features.md`

**Interfaces:**
- Consumes: `clean_yellow_trips`, `clean_taxi_zones`, seed `us_federal_holidays`
- Produces (later chapters read these):
  - `prod.zone_hour_demand` (table). Grain: zone × hour, zones `1–263` only (264/265 are Unknown/Outside NYC), every hour of every arrived month, **zero-filled**.
    - Columns: `zone_hour_id` (varchar `"{zone_id}|{YYYY-MM-DD HH}"`, PK), `pickup_zone_id`, `pickup_hour` (timestamp), `month` (`'YYYY-MM'`), `borough`, `service_zone`, `trips` (int ≥ 0).
    - Only trips whose `date_trunc('month', pickup_at) = source_month` are counted.
    - The spine is generated per arrived `source_month`, so gaps between months are never filled.
  - `prod.demand_features` (table): one row per `zone_hour_demand` row.
    - Columns: `zone_hour_id` (PK), `pickup_zone_id`, `pickup_hour`, `month`, `hour_of_day`, `day_of_week` (DuckDB `dayofweek`, Sunday = 0), `is_weekend`, `is_holiday`, `lag_24h`, `lag_168h`, `rolling_mean_7d`, `trips` (target).
    - `lag_*` use `lag(trips, n) over (partition by pickup_zone_id order by pickup_hour)`.
    - `rolling_mean_7d` = `avg(trips)` over `rows between 191 preceding and 24 preceding`. It is null until a full 192-row history exists.
    - Every feature is known ≥ 24h before `pickup_hour` (day-ahead rule, spec §4). `lag_168h` doubles as the seasonal-naive baseline.

- [ ] **Step 1: Write the singular tests first.** Each returns failing rows:
  - `assert_spine_complete`: per `(pickup_zone_id, month)`, row count ≠ hours in that month.
  - `assert_lags_match_history`: self-join `demand_features` to `zone_hour_demand` at `pickup_hour - interval 24 hour` and `- interval 168 hour`. Fail where a lag is distinct from the joined `trips` (only where the earlier hour exists).
  - `assert_every_arrived_month_has_demand`: any `source_month` in `clean_yellow_trips` with `sum(trips) = 0` (or no rows) in `zone_hour_demand`.
  - `assert_no_hours_outside_arrived_months`: any `zone_hour_demand.month` not among the arrived `source_month`s.
- [ ] **Step 2:** Write `_prod__models.yml`: a description for both models and **every column**, plus `zone_hour_id` unique + not_null on both models.
- [ ] **Step 3:** `uv run dbt build`. Expected: FAIL (models missing).
- [ ] **Step 4:** Implement `zone_hour_demand.sql`: CTEs `zones`, `arrived_months`, `hours` (from `generate_series` per month), `spine`, `counts`, then the final left join with `coalesce(trips, 0)`. Then implement `demand_features.sql`.
- [ ] **Step 5:** `uv run dbt build`. Expected: all models built, all tests PASS. Sanity check: `zone_hour_demand` rows = 263 × hours in the 13 arrived months (263 × 9,504 = 2,499,552).
- [ ] **Step 6:** Write `docs/chapters/02-build-features.md`. Cover:
  - what a feature is (analogy: the clues a forecaster looks at)
  - dbt as the feature pipeline, and the `raw/clean/prod` layers
  - sources reading Parquet in place (compare with Redshift Spectrum)
  - **the spine and why zero-demand hours matter** (row-based lags silently misalign without it)
  - lags and the day-ahead rule (**leakage**)
  - surrogate keys
  - singular tests vs generic tests
  - why freshness is replaced here
  - the custom-schema macro

  Hands-on: `uv run dbt build`; `uv run dbt docs generate && uv run dbt docs serve`; query JFK (zone 132) features read-only via `duckdb.connect("../data/warehouse.duckdb", read_only=True)`.

  Experiments:
  1. Change `lag(trips, 24)` to 23 and watch `assert_lags_match_history` fail.
  2. Move a middle month's file out of `data/raw/`, rebuild, see which tests catch it, then move it back.
  3. Keep a write connection open and run `dbt build` to see the lock error. Explain read-only connections.

  Check yourself: 4–6 questions.
- [ ] **Step 7: Commit:** `feat(dbt): zone-hour demand, features, tests and chapter 2 guide`.
