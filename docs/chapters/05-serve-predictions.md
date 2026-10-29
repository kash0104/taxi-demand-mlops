# Chapter 5 — Serve predictions (FastAPI)

## In one sentence

We built a small **web service** (an **API**) that anyone or any program can ask *"how many taxis will zone X need at hour Y tomorrow?"*. It answers using whichever model currently holds the `@champion` badge, and it switches to a newly promoted model **without being restarted**.

---

## 1. The story, in plain English

### Where we are

| Chapter | What it gave us |
|---|---|
| 2 | a feature table: the clues for every zone and hour |
| 3 | trained models, each scored on an exam |
| 4 | a registry that says which model is champion (now **v3**) |
| **5** | **a way for the outside world to actually use the champion** |

Until now, only *we* could get a forecast, by writing Python. A dispatcher's dashboard, a mobile app or another team's system needs a simple, stable way to ask. That's what an API is.

### An analogy: a restaurant

| In a restaurant | In our API |
|---|---|
| The **menu**: what you're allowed to order | the **endpoints**: `/forecast`, `/model-info`, `/health`, `/reload` |
| You order: "table 7, soup of the day" | a **request**: `/forecast?zone_id=132&hour=2024-02-01T18:00` |
| The **waiter** takes the order to the kitchen and brings back the dish | **FastAPI** receives the request, asks the model, sends back the answer |
| The **head chef**, the one cooking today | the **`@champion`** model |
| The **prep station**: ingredients chopped in advance | the **forecast features file**: tomorrow's clues, prepared by dbt |
| "Sorry, we don't serve that" | an error such as **404**: unknown zone, or an hour we have no forecast for |
| A new head chef starts. The kitchen carries on, no rebuilding needed. | `POST /reload`: the API switches to the new champion while still running |

### What "tomorrow" means here

Our data runs to **31 January 2024, 23:00**. So the API forecasts the **next 24 hours, 1 February 2024 from 00:00 to 23:00**, for all 263 zones. That's the day-ahead forecast this project has been building towards since Chapter 2. In Chapter 6 new months will arrive, and "tomorrow" will move forward with them: dbt rebuilds tomorrow's clues, and the API picks them up on its next reload.

### Three design decisions, explained

**1. The clues for tomorrow come from dbt, not from the API.**
To forecast 1 February at 18:00, the model needs that hour's clues: yesterday's trips, last week's, the 7-day average, and so on. We extended the Chapter 2 feature model to also build **forecast rows**: the 24 future hours, with no answer yet (`trips` empty). Those rows go through **exactly the same SQL** as the training rows.

> Why it matters: if the API calculated its clues in its own code, any small difference from dbt's version (an off-by-one hour, a different average) would make the model behave differently in production than in testing. This is called **training/serving skew**, and it's one of the most common ways ML systems quietly go wrong. One definition of each clue, used in both places, rules it out.

**2. The API reads a file, not the database.**
dbt writes tomorrow's rows to a small file, `data/forecast_features.parquet`. *Parquet* is the compact table-in-a-file format from Chapter 1 (6,312 rows: 263 zones × 24 hours). The API reads that file and **never opens the warehouse**. Remember Chapter 2's rule: DuckDB allows *one writer or many readers, never both*. If the API held the warehouse open, every `dbt build` would fail with a lock error. I tested it: a full `dbt build` (47/47 passed) ran while the API was serving.

**3. The API asks for the champion by badge, not by number.**
It asks MLflow "which version holds `@champion`?" and loads that version. Promote a better model, or roll back, then call `POST /reload`, and the API switches with no code change and no restart.

---

## 2. What I ran, from where, and what happened

**Where:** `~/Projects/taxi-demand-mlops`, with the MLflow server running in another terminal (Chapter 3).

### Step 1: build tomorrow's clues
```bash
cd dbt && uv run dbt build && cd ..
```
dbt now builds two extra things, and passes 48 checks (it was 40):
- **forecast rows** inside `mart_demand_features`: 6,312 of them, with `is_forecast = true`
- the **serving file** `data/forecast_features.parquet` (model `mart_forecast_features`)

A new check, `assert_forecast_rows_cover_the_next_day`, makes sure that:
- there are exactly 263 × 24 forecast rows
- all of them fall within the 24 hours after the last real hour
- none of them already has an answer
- every clue is filled in

Another new check, `assert_holiday_list_covers_the_data`, fails if any year in the data has no holidays listed. Without it, 1 January 2026 (New Year's Day) would be treated as an ordinary Thursday once Chapter 6 reaches the end of 2025.

### Step 2: start the API (this terminal stays busy while it runs)
```bash
uv run uvicorn taxi_mlops.api:app --port 8000
```
```
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```
**Behind the scenes, at startup:**
1. It asked MLflow which version holds `@champion`. The answer was **v3**.
2. It loaded v3's model files.
3. It read the forecast file into memory: 6,312 rows.
4. Only then did it start answering requests.

### Step 3: ask it things, from a second terminal

`curl` is a command-line tool that sends a web request and prints the answer, like a browser without the window.

**Is it alive?**
```bash
curl http://127.0.0.1:8000/health
```
```json
{"status":"ok"}
```

**Which model is it using?**
```bash
curl http://127.0.0.1:8000/model-info
```
```json
{
  "model_name": "taxi-demand", "alias": "champion", "version": "3",
  "run_id": "ac9133a4b2c746f7b0d87dbcbe2b72f7",
  "holdout_month": "2024-01", "holdout_wape": 0.2124,
  "forecast_window": {"start": "2024-02-01T00:00:00", "end": "2024-02-01T23:00:00"}
}
```

**How many taxis at JFK at 6pm tomorrow?**
```bash
curl "http://127.0.0.1:8000/forecast?zone_id=132&hour=2024-02-01T18:00"
```
```json
{"zone_id": 132, "zone_name": "JFK Airport", "borough": "Queens",
 "hour": "2024-02-01T18:00:00", "forecast_trips": 275.6, "model_version": "3"}
```
About **276 pickups** expected at JFK between 18:00 and 18:59.

**The whole day at JFK:**
```bash
curl http://127.0.0.1:8000/forecast/132
```
Returns 24 hours. For example: 00:00 → 155.7, 01:00 → 32.9, 02:00 → 13.0 … 22:00 → 274.6, 23:00 → 254.6. That's the familiar daily rhythm: quiet before dawn, busy in the evening.

### Step 4: things that should be refused

| Request | Answer | Why |
|---|---|---|
| `zone_id=999` | **404** "No forecasts for zone 999. NYC taxi zones are numbered 1 to 263." | no such zone |
| `hour=2024-03-01T10:00` | **404** "No forecast for 2024-03-01T10:00. Forecasts cover 2024-02-01T00:00 to 2024-02-01T23:00, the 24 hours after the latest data." | we only forecast tomorrow |
| `hour=2024-02-01T18:00Z` | **422** "Give the hour without a timezone: all times are New York local time." | the data has no timezone; guessing would be wrong |
| `hour=tomorrow` | **422** (FastAPI explains the expected date format) | not a date |
| `hour=2024-02-01T18:30` | the 18:00 forecast | 18:30 falls in the 18:00–18:59 hour |

### Step 5: switch the champion while the API is running
```bash
uv run python -m taxi_mlops.promote --rollback-to 1      # Chapter 4's command
curl http://127.0.0.1:8000/model-info                     # → still "version": "3"
curl -X POST http://127.0.0.1:8000/reload                 # → "version": "1"
curl "http://127.0.0.1:8000/forecast?zone_id=132&hour=2024-02-01T18:00"
```
The real results:

| | Champion | JFK at 6pm |
|---|---|---|
| Before | v3 | 275.6 |
| After rollback, before reload | v1 in the registry, but the **API still serves v3** | 275.6 |
| After `POST /reload` | v1 | **255.9** |
| Rolled forward to v3, reloaded again | v3 | 275.6 |

The API never stopped. Note that **promotion and reload are two separate steps**: the registry changes first, and the API picks it up when told. In Chapter 6, Airflow will run *dbt build → train → promote → reload* every month. The reload happens **every time**, even if the champion didn't change, because the API keeps tomorrow's clues in memory and needs to pick up the new ones.

### Step 6: rebuild the data while the API is running
```bash
cd dbt && uv run dbt build
```
Result: `Done. PASS=47` at the time (48 now, after the holiday check was added), and the API stayed up throughout. No lock error, because the API only reads its own file.

### Step 7: the automatic documentation page

Open **http://127.0.0.1:8000/docs** in a browser. FastAPI generates this page from the code: every endpoint, its inputs and its answer format, each with a **Try it out** button. You can make forecasts there without `curl`.

---

## 3. How it works inside: the flow

```
 STARTUP  (uv run uvicorn taxi_mlops.api:app --port 8000)
   lifespan() ─► load()
                  ├─ load_champion():  is MLflow reachable? (no → "start it" message)
                  │                    "who is @champion?" → v3 → load models:/taxi-demand/3
                  ├─ load_forecast_features():  read data/forecast_features.parquet (6,312 rows)
                  ├─ check they fit:  every model column is in the file + one test forecast
                  └─ state["current"] = Served(model, version, columns, features, loaded_at)
                     (one frozen bundle: each request reads it once, so it never mixes old and new)

 REQUEST  GET /forecast?zone_id=132&hour=2024-02-01T18:00
   forecast()
     ├─ hour has a timezone?              → 422
     ├─ round down to the hour            (18:30 → 18:00)
     ├─ zone_rows(132)                    → no rows? 404 "zones are 1 to 263"
     ├─ pick the 18:00 row                → none? 404 "forecasts cover … to …"
     ├─ predict(row)  = model.predict(row[the model's own input columns])
     └─ return {zone, name, borough, hour, forecast_trips: 275.6, model_version: "3"}

 RELOAD   POST /reload
   reload() ─► (one reload at a time) ─► load() again
     ├─ success → new bundle (e.g. v1), return /model-info
     └─ any failure (MLflow down, no champion, file missing/corrupt/wrong columns)
                → 503 "still serving version 3", old bundle kept
```

## 4. Where every piece of code is

| What | File and line | Plain English |
|---|---|---|
| Forecast rows in dbt | [mart_demand_features.sql:8-28](../../dbt/models/prod/mart_demand_features.sql#L8-L28) | `next_day`: the 24 hours after the last real hour, per zone; `demand`: real rows + future rows, then the same window as before |
| The serving file | [mart_forecast_features.sql](../../dbt/models/prod/mart_forecast_features.sql) | `materialized='external'`: dbt writes the forecast rows to `data/forecast_features.parquet` |
| The new dbt check | [assert_forecast_rows_cover_the_next_day.sql](../../dbt/tests/assert_forecast_rows_cover_the_next_day.sql) | 263 × 24 rows, the right hours, no answers yet, all clues present |
| Where the API looks for the file | [config.py:10](../../src/taxi_mlops/config.py#L10) | `SERVING_FEATURES_PATH` |
| Load the champion | [api.py:68](../../src/taxi_mlops/api.py#L68) `load_champion()` | checks MLflow is reachable, asks for `@champion`, then loads that exact version |
| Load the file | [api.py:85](../../src/taxi_mlops/api.py#L85) `load_forecast_features()` | missing file → "Build them: cd dbt && uv run dbt build" |
| Build the app | [api.py:91](../../src/taxi_mlops/api.py#L91) `create_app()` | creates the endpoints; loading happens at startup (`lifespan`, line 106) |
| Swap state safely | [api.py:95-103](../../src/taxi_mlops/api.py#L95-L103) `load()`, `Served` (line 57) | loads both, checks they fit, then replaces the whole bundle in one step |
| Predict | [api.py:122](../../src/taxi_mlops/api.py#L122) `predict()` | `model.predict(rows[the model's input columns])`, rounded to 1 decimal |
| The endpoints | [api.py:143-205](../../src/taxi_mlops/api.py#L143) | `/health`, `/model-info`, `/forecast`, `/forecast/{zone_id}`, `/reload` |
| Answer shapes | [api.py:18-53](../../src/taxi_mlops/api.py#L18-L53) | `Forecast`, `DayForecast`, `ModelInfo`… These also drive the `/docs` page. |
| Tests | `tests/test_api.py` | 16 tests: every endpoint, the API's forecast equals the model's own answer, reload, failed reload, startup errors |

---

## 5. Questions you might have

**Q: What exactly is an "API"?**
A fixed set of web addresses that programs can call to get data or ask for work, and that answer in a predictable format (JSON). Ours has five. Anything that can make a web request can use it: a browser, `curl`, Python, Excel, another team's system.

**Q: What are FastAPI and uvicorn?**
- **FastAPI** is the Python library we write the API *with*: the endpoints, the input checks, and the automatic `/docs` page.
- **uvicorn** is the web server that *runs* it: it listens on port 8000 and passes each incoming request to FastAPI.

Think of FastAPI as the waiter's training manual and uvicorn as the restaurant door.

**Q: What do 404 and 422 mean?**
They're standard web answer codes.
- **200** means OK.
- **404** means "not found": we have no forecast for that zone or hour.
- **422** means "I can't understand your request": a badly written date, or a timezone we refuse.
- **503** means "temporarily unavailable": a reload failed, so we're still serving the old model.

**Q: Why does the API need `/reload`? Why doesn't it notice promotions by itself?**
Explicit is safer. You decide when the switch happens, and you can check `/model-info` before and after. Checking MLflow on every request would slow every forecast down and make the API depend on MLflow being up all the time. Reload after **every** `dbt build` and every promotion: the API keeps both the model and tomorrow's clues in memory, so it sees neither change until it reloads. In Chapter 6, Airflow does this as the last step of every month.

**Q: What if a reload goes wrong?**
The API keeps serving the model it had and answers **503** "Reload failed; still serving version 3". It loads the new model and file *first*, checks that they fit together (every column the model needs is in the file, and one test forecast works), and only then swaps them in. Some example failures: MLflow not running, a corrupt or missing file, a file missing a column. If MLflow isn't running at all, the message says so and tells you how to start it.

**Q: Why are the forecasts decimals, like 275.6? You can't have 0.6 of a taxi.**
The model predicts the *expected* number: on average, about 276 pickups in that hour. In practice it will be some whole number near that. Rounding to one decimal keeps the information without pretending to more precision than we have.

**Q: Why can't I ask for March?**
We only have clues for the next 24 hours. A forecast for March would need March's "yesterday" and "last week", which we don't have yet. That's the day-ahead rule from Chapter 2. As new months arrive (Chapter 6), the window moves forward.

**Q: Is this how real companies serve models?**
Yes, in miniature:
- Loading by alias, reading pre-computed features, and an explicit reload are common production patterns.
- At larger scale, the features file becomes a **feature store**, and the API runs on several servers behind a load balancer.
- On AWS, the same shape could be **SageMaker endpoints**, or containers on **ECS/Fargate** behind an **ALB** (Application Load Balancer). Chapter 9 maps this.

**Q: Does the API change anything in MLflow or the warehouse?**
No. It only *reads*: the champion from MLflow, and the Parquet file. That's also why dbt can rebuild while it's running.

---

## 6. Hands-on

You need **three terminals**, all in `~/Projects/taxi-demand-mlops`:

| Terminal | Command | Leave it running? |
|---|---|---|
| 1 | MLflow server: `uv run mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5050` | yes |
| 2 | API: `uv run uvicorn taxi_mlops.api:app --port 8000` | yes |
| 3 | your requests: `curl …` or the browser | — |

1. **Try the docs page.** Open http://127.0.0.1:8000/docs, click `GET /forecast` → **Try it out**, enter zone `161` (Midtown Center) and hour `2024-02-01T08:00`, then **Execute**. You should get about **149** trips.
2. **Compare zones.** Ask for the whole day at JFK (`/forecast/132`) and at a quiet zone such as `/forecast/5`. How different are the numbers? Zone 5 is Arden Heights, Staten Island, and the model forecasts **0** for every hour there. Recall Chapter 2: 62% of zone-hours have zero trips.
3. **Switch models live.**
   ```bash
   uv run python -m taxi_mlops.promote --rollback-to 1
   curl -X POST http://127.0.0.1:8000/reload
   curl "http://127.0.0.1:8000/forecast?zone_id=132&hour=2024-02-01T18:00"
   uv run python -m taxi_mlops.promote --rollback-to 3
   curl -X POST http://127.0.0.1:8000/reload
   ```
   Watch `model_version` and `forecast_trips` change.
4. **Break it on purpose.** Ask for zone 0, an hour in March, and a time ending in `Z`. Read each error message.
5. **Prove the lock problem is gone.** With the API running, run `cd dbt && uv run dbt build`. It passes, and `curl http://127.0.0.1:8000/health` still answers.

Stop the API with **Ctrl-C** in terminal 2.

---

## 7. Check yourself

<details>
<summary>1. In one sentence, what does this chapter add?</summary>

A web API that lets any program ask for a day-ahead forecast for a zone and hour, answered by whichever model holds <code>@champion</code>, and that switches models without a restart.
</details>

<details>
<summary>2. Why are tomorrow's clues built in dbt instead of in the API?</summary>

So each clue has one definition, used for both training and serving. Two separate implementations could drift apart: that's training/serving skew.
</details>

<details>
<summary>3. Why does the API read a Parquet file instead of the DuckDB warehouse?</summary>

DuckDB allows one writer or many readers, never both. If the API held the warehouse open, <code>dbt build</code> would fail with a lock error. The file decouples them.
</details>

<details>
<summary>4. You promote a new champion. What else must happen before the API uses it?</summary>

<code>POST /reload</code>. Promotion changes the registry; the API only re-reads it when told. The same goes for a <code>dbt build</code>: tomorrow's clues are kept in memory until a reload. In Chapter 6, Airflow reloads at the end of every month.
</details>

<details>
<summary>5. What happens if <code>/reload</code> fails?</summary>

The API answers 503 and keeps serving the model it already had. It loads the new model and file first, checks they fit together with a test forecast, and swaps them in only if everything worked.
</details>

<details>
<summary>6. Someone asks for a forecast for next March. Why can't the API give one?</summary>

It only has the clues for the next 24 hours (the day-ahead rule). A March forecast would need March's yesterday and last-week numbers, which don't exist yet.
</details>

---

**Next:** Chapter 6 — Schedule the monthly cycle (Airflow + Docker Compose): replay 2024–2025 month by month, with train → promote → reload running on their own.
