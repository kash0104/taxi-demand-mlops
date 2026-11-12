# Chapter 6 — Schedule the monthly cycle (Airflow + Docker Compose)

## In one sentence

We packed the whole system into **containers** that start with one command, and built an **Airflow** workflow that, for every month you ask it to replay, runs the full cycle in order with no further help: **download the month → rebuild the features → train a new model → promote it only if it wins → refresh the API.**

---

## 1. The story, in plain English

### Where we are

| Chapter | What it gave us | Who ran it |
|---|---|---|
| 1–2 | data and features | you, by hand |
| 3 | training | you, by hand |
| 4 | promotion by rule | you, by hand |
| 5 | an API serving the champion | you, by hand |
| **6** | **all of it, every month, automatically** | **Airflow** |

Until now every step was a command typed in the right order, in the right terminal. Real systems can't depend on someone remembering to do that every month. Chapter 6 takes the routine off your hands: **you choose which months to replay, and Airflow does every step of every month.**

One thing to be clear about: our months are all in the past (2024–2025), so Airflow never starts a run *on its own*. You start a replay with a backfill (below). In a live system with fresh data arriving, the same DAG would run automatically on the 1st of each month.

### Three new ideas, three analogies

**1. Docker: lunchboxes instead of cooking at each desk.**
Each program (MLflow, the API, Airflow) used to need the right Python, the right libraries and the right command, on *your* Mac. A **container** is a sealed lunchbox holding a program together with everything it needs, so it runs the same anywhere.
- An **image** is the recipe for the lunchbox.
- A **container** is one lunchbox made from that recipe, running.
- We built one image, `taxi-mlops`, and run three containers from it.

**2. Docker Compose: one switch for the whole kitchen.**
`docker-compose.yml` lists the three containers: which ports they use, which folders they can see, and which must start before which. `docker compose up -d` starts all of them in the right order. `docker compose down` stops them.

**3. Airflow: a foreman with a calendar and a checklist.**
- A **DAG** (Directed Acyclic Graph) is the checklist: steps in a fixed order, no loops. Ours is `taxi_monthly_cycle`.
- A **task** is one step on the checklist, e.g. `dbt_build`.
- A **run** is one go through the whole checklist, for one month.
- The **logical date** says *which* month a run is about. The run dated 1 March 2024 replays March 2024.
- A **backfill** means "go back and do these past months", one run per month, in order. **Replaying 2024–2025 is literally an Airflow backfill.**

### The monthly cycle

```
 a new month "arrives"  (logical date, e.g. 2024-03-01)
        │
        ▼
 1. ingest_month  ── download yellow_tripdata_2024-03.parquet into data/raw/
        ▼
 2. dbt_build     ── rebuild features (now including March) + tomorrow's rows (1 April) + 48 checks
        ▼
 3. train         ── new model: study Mar 2023–Feb 2024, exam = March 2024
        ▼
 4. promote       ── the Chapter 4 rule: committed code? fair? beats baseline? beats the champion on March?
        ▼
 5. reload_api    ── the API picks up the (possibly new) champion and tomorrow's clues
```

If any step fails, the steps after it don't run. You'll never get a model trained on half-built features.

---

## 2. What I ran, from where, and what happened

All from `~/Projects/taxi-demand-mlops`. While building I used other ports (5150 / 8100 / 8180) because your own MLflow and API were already running on 5050 / 8000. The commands below use the normal ports.

### Step 1: build the image (one time, about 1.5 minutes)
```bash
docker compose build
```
It takes the official Airflow 3.3.2 image and adds a separate Python environment, `/opt/taxi-venv`, holding *our* libraries (dbt, MLflow, scikit-learn…). Airflow keeps its own Python. They never touch each other, so they can't fight over library versions.

**You only rebuild when the *libraries* change** (`pyproject.toml` / `uv.lock`). Your code isn't inside the image: it's mounted from your Mac (see Q&A), so code and docs edits never need a rebuild.

A lesson from your first try: the original Dockerfile also copied `README.md` into the library-install step. Docker reruns a step whenever a file copied into it changes, so a doc edit triggered a full ~300 MB re-download, which timed out on a slow connection (`Failed to download … network timeout`). The Dockerfile now:
- copies only the dependency files
- gives each download 5 minutes (`UV_HTTP_TIMEOUT=300`)
- keeps downloaded libraries in a Docker build cache, so an interrupted build resumes instead of starting over

### Step 2: start MLflow and the API in containers
```bash
docker compose up -d mlflow api
```
First result: **the API refused to start.** Its log said `Invalid Host header - possible DNS rebinding`. MLflow 3.17 protects itself by only answering requests addressed to names it trusts. Inside Docker, the API calls it `mlflow:5050`, which wasn't on the list. I added `--allowed-hosts "localhost:*,127.0.0.1:*,mlflow:*"`. The `*` matches any port.

Second result:
```
API in Docker serving v3   forecast_window 2024-02-01 → 2024-02-01 23:00
{"zone_name":"JFK Airport", ..., "forecast_trips":275.6, "model_version":"3"}
```
The containers found **all the old models and runs** with no copying, because the project folder is *mounted* into them (see Q&A).

### Step 3: start Airflow
```bash
docker compose up -d airflow
```
Its health check reported the metadata database, scheduler, triggerer and DAG processor all **healthy**. `airflow dags list-import-errors` showed none, and the DAG's five tasks were found.

### Step 4: replay February 2024, and two real problems along the way
```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-02-01 --to-date 2024-02-01
```

| Attempt | What happened | Why | Fix |
|---|---|---|---|
| 1 | `ingest_month` ✅ (downloaded February), then **`dbt_build` ❌ "return code -9"** | **Out of memory.** Docker had ~8 GB shared by MLflow, the API and Airflow, and DuckDB tries to use 80% of what it sees, so the system killed it. | Capped DuckDB at 3 GB in Docker (`DUCKDB_MEMORY_LIMIT`); above that it uses disk instead. MLflow runs one worker instead of several. |
| 2 | all 5 tasks ✅, but **promote: REJECTED, "the code that trained it wasn't committed (git_dirty=true)"** | I'd edited two config files and not committed them yet. Chapter 4's first rule did its job. | Committed, then cleared (re-ran) the month. |
| 3 | all 5 tasks ✅, **promote: REJECTED, "not better than the champion (version 3): 0.198 vs 0.197"** | A fair loss: the new model scored 0.198 on February; champion v3, re-tested on February, scored 0.197. | Nothing to fix. This is the system working. |

### Step 5: replay March 2024, a month never seen before
```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-03-01 --to-date 2024-03-01
```
All five tasks ✅ in **3 min 34 s**:

| Task | Real result |
|---|---|
| `ingest_month` | downloaded `yellow_tripdata_2024-03.parquet` (60 MB) |
| `dbt_build` | `Done. PASS=48` |
| `train` | `holdout 2024-03: WAPE 0.187 vs baseline 0.219 (15% less error than the baseline)` |
| `promote` | `challenger 0.187 \| champion version 3 scored 0.185` → **REJECTED** (not better than the champion) |
| `reload_api` | API still on v3, but **tomorrow is now 1 April 2024** |

> **Something worth noticing:** in February and March, the old champion v3 (trained on 2023) narrowly beat each new monthly model. v3 uses more detailed trees (127 leaves), while the monthly job retrains with the default 63. Keep reading: by April that changes (Step 7).

### Step 6: what the independent review changed

A reviewer checked Chapter 6 before you saw it. No critical problems, but five fixes that matter before replaying many months:

| Problem it found | Fix |
|---|---|
| The containers' ports were open to **your whole Wi-Fi network**, so anyone nearby could reach MLflow, or Airflow with full admin rights | Every port is bound to `127.0.0.1`: this Mac only |
| `promote` took "the latest model run", so if you trained something by hand during a replay, it could have judged *your* experiment instead of the month's model | `train` now prints its run ID as its last line; Airflow passes it to `promote --run-id …` (this "pass a value to the next task" feature is called **XCom**) |
| A month that failed was silently skipped by the next month | `depends_on_past=True`: a month only runs if the previous month's same step succeeded |
| Airflow wouldn't start unless the API was healthy, but on a fresh setup the API can't start until Airflow has made a first champion | Airflow waits only for MLflow; all services restart if they crash |
| Not yet proven that multi-month replays run one month at a time | Backfills now always use `--max-active-runs 1`, tested for real in Step 7 |

Because each month now depends on the previous one, Airflow also insists that a backfill states what to do with months that already ran. We use `--reprocess-behavior failed`: run missing months, re-run failed ones, leave successful ones alone.

### Step 7: two months in one go: April and May 2024
```bash
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-04-01 --to-date 2024-05-01 --max-active-runs 1 --reprocess-behavior failed
```

| Month | Ran (UTC) | New model | Champion re-tested on the month | Verdict |
|---|---|---|---|---|
| April 2024 | 15:27:59 → 15:32:30 | 0.181 | v3: 0.183 | ✅ **promoted**, and v9 becomes champion |
| May 2024 | 15:32:31 → 15:35:27 | 0.180 | v9: 0.181 | ✅ **promoted**, and v10 becomes champion |

- **One at a time, confirmed:** May started one second after April finished.
- **Exact handoff, confirmed:** April's promote log shows `promote --run-id 892a72503b884199abca2f859b3450ef`, the run that April's `train` had just created.
- **The old champion finally lost.** Trained on 2023, v3 held on through February and March. By April, a model trained on fresher months beat it, despite its weaker settings. **Old models fall behind as the world moves on**, which is the whole reason the loop retrains every month.
- **The API is now on v10**, and "tomorrow" is 1 June 2024.

### Step 7b: June 2024, and a win too small to see
I ran June from the project folder on the Mac, after a restart:
```bash
docker compose up -d
docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-06-01 --to-date 2024-06-01 --max-active-runs 1 --reprocess-behavior failed
```
All five tasks went green in **134 seconds**:

| Task | Took | What it reported |
|---|---|---|
| `ingest_month` | 25 s | `downloaded yellow_tripdata_2024-06.parquet` |
| `dbt_build` | 68 s | `PASS=48 WARN=0 ERROR=0` |
| `train` | 29 s | June WAPE 0.186 vs baseline 0.239 (22% less error) |
| `promote` | 3 s | v11 **promoted** |
| `reload_api` | under 1 s | the API now serves v11, and "tomorrow" is **1 July 2024** |

The promote log said:
```
exam month 2024-06: challenger 0.186 | champion version 10 scored 0.186 | baseline 0.239
decision: PROMOTED — beats the champion (version 10): 0.186 vs 0.186, and the baseline's 0.239
```
**That looks like a tie, and a tie keeps the champion. So was it a bug?** No. The rule was right, but the printout was misleading. The exact numbers, from the decision's record in MLflow's `taxi-demand-promotions` experiment:

| | June 2024 WAPE |
|---|---|
| v11 (new) | 0.18636 |
| v10 (champion) | 0.18643 |
| baseline | 0.23864 |

v11 won by **0.00007**, about 0.04%. Rounded to three decimals, both scores become 0.186. `promote` now prints five decimals (`0.18636 vs 0.18643`), and a test reproduces this exact case ([test_promote.py](../../tests/test_promote.py)).

**The bigger lesson.** A 0.04% difference is noise: rerun with a different random seed and it could flip. The rule promotes on *any* improvement, so the champion can change hands over noise. Real teams often require a minimum margin, such as "must beat the champion by at least 1%". We haven't added one. That's a decision for Chapter 8, once more months show how often it happens.

### Step 8: a month that isn't published yet
I asked the download step for December 2026 as a one-off test (`airflow tasks test …`, which records nothing):
```
error: Could not download …/yellow_tripdata_2026-12.parquet: HTTP 403. NYC TLC publishes each month about 2 months late, so check that the month exists.
Task failed
```
The task fails with Chapter 1's clear message, and no half-file is left in `data/raw/`.

### Step 9: the Airflow screens

Open the Airflow UI (http://127.0.0.1:8080 with the normal ports) and click `taxi_monthly_cycle`. You'll see:
- the schedule `0 0 1 * *` (midnight on the 1st of every month)
- the latest run, and both runs green
- the five tasks in order
- tabs for **Runs**, **Tasks**, **Calendar**, **Backfills**, **Code** and more

The **Trigger** button offers **Single Run** or **Backfill**.
- **Use Backfill.** Its form asks for the **Date Range**, the **Reprocess Behavior** (choose **Missing and Errored Runs**) and **Max Active Runs** (set **1**), then **Run Backfill**.
- **Don't use Single Run.** It defaults to *today's* date (November 2026), whose month isn't published, so it fails at `ingest_month`.

Times are shown in your timezone (+05:30), so the March run appears as 05:30 on 1 March.

---

## 3. How it fits together

```
                       your Mac:  ~/Projects/taxi-demand-mlops   (code, data/, mlflow/, dbt/)
                                         │  mounted into every container as /opt/project
          ┌──────────────────────────────┼──────────────────────────────┐
          ▼                              ▼                              ▼
   container: mlflow              container: api                 container: airflow
   MLflow server :5050            uvicorn :8000                  scheduler + UI :8080
   mlflow/mlflow.db + artifacts   reads data/forecast_*.parquet  runs the DAG's 5 tasks with
          ▲                       asks mlflow for @champion      /opt/taxi-venv/bin/python …
          │                              ▲                              │
          └──── "mlflow:5050" ───────────┴────── "api:8000/reload" ─────┘
                        (containers find each other by service name)
```

## 4. Where every piece of code is

| What | File and line | Plain English |
|---|---|---|
| The image recipe | [Dockerfile](../../Dockerfile) | start from Airflow 3.3.2, add our libraries in `/opt/taxi-venv` |
| What not to send to Docker | [.dockerignore](../../.dockerignore) | skip `data/` (GBs), `mlflow/`, `.git/`, `.venv/`… so builds are small and fast |
| The three services | [docker-compose.yml](../../docker-compose.yml): `mlflow` (line 20), `api` (38), `airflow` (54) | what each runs, its port, what it waits for |
| Shared folder | [docker-compose.yml:7](../../docker-compose.yml#L7) | `.:/opt/project`: the containers see your project folder |
| Git inside containers | [docker-compose.yml:15-17](../../docker-compose.yml#L15-L17) | lets git read the mounted repo, so `git_commit`/`git_dirty` and the commit rule still work |
| MLflow's trusted names | [docker-compose.yml:28](../../docker-compose.yml#L28) | `--allowed-hosts "localhost:*,127.0.0.1:*,mlflow:*"` |
| DuckDB memory cap | [profiles.yml:11](../../dbt/profiles.yml#L11) + [docker-compose.yml:60](../../docker-compose.yml#L60) | 4 GB by default, 3 GB in Docker |
| **The DAG** | [taxi_monthly_cycle.py](../../airflow/dags/taxi_monthly_cycle.py) | below |
| …which month | [line 8](../../airflow/dags/taxi_monthly_cycle.py#L8) | `MONTH = "{{ logical_date.strftime('%Y-%m') }}"` |
| …the calendar | [lines 13–22](../../airflow/dags/taxi_monthly_cycle.py#L13-L22) | monthly, 2024-02 to 2025-12, `catchup=False`, one run at a time, each month waits for the previous one (`depends_on_past`) |
| …the five tasks | [lines 25–54](../../airflow/dags/taxi_monthly_cycle.py#L25-L54) | each one runs a command you already know from earlier chapters |
| …train's run ID handed to promote | [line 46](../../airflow/dags/taxi_monthly_cycle.py#L46) | `--run-id {{ ti.xcom_pull(task_ids='train') }}` |
| …the order | [line 56](../../airflow/dags/taxi_monthly_cycle.py#L56) | `ingest_month >> dbt_build >> train >> promote >> reload_api` |

The DAG adds **no new logic**. Every task is a command from Chapters 1–5. That's deliberate: if a task fails, you can run the same command by hand to debug it.

---

## 5. Questions you might have

**Q: What's the difference between an image and a container?**
An image is a frozen recipe. A container is a running program made from it. One image (`taxi-mlops`) gives us three containers, each started with a different command.

**Q: If the code runs inside containers, how do they see my data and old models?**
The project folder is **mounted**: the containers look straight into `~/Projects/taxi-demand-mlops` on your Mac rather than at a copy. When the DAG downloads March into `data/raw/`, the file appears on your Mac immediately, and when it trains, the run appears in the same `mlflow/mlflow.db` you've been using.

**Q: Why does Airflow use a separate Python environment?**
Airflow depends on hundreds of libraries with pinned versions, and so does our project (dbt, MLflow…). Putting both in one environment invites version clashes. Two environments in one image avoid that completely.

**Q: Why `catchup=False`? Doesn't the spec say to replay with catch-up?**
With catch-up on, Airflow would immediately run *all 23 missing months* the moment you switch the DAG on. We want to replay on purpose, choosing the range, so we use a **backfill** instead. The result is the same, under your control.

**Q: Why only one run at a time (`max_active_runs=1`)?**
March's challenger is compared with whoever was champion *after* February. If two months ran at once, they'd compete with a champion that's about to change, and the dbt builds would fight over the warehouse.

**Q: Why must I commit before running?**
Every training run records its git commit. Promotion rejects models built from uncommitted code (Chapter 4, rule 1). This happened for real in attempt 2 above. Commit first, then run.

**Q: What does "return code -9" mean?**
The operating system force-killed the program. Inside Docker this almost always means it ran out of memory. Our fix caps DuckDB's memory. If you see it again, give Docker Desktop more memory (Settings → Resources), or lower `DUCKDB_MEMORY_LIMIT`.

**Q: What if the API isn't running when `reload_api` runs?**
That task fails, so the run shows red. But promotion has already happened in the registry. Start the API (`docker compose up -d api`) and it loads the current champion at startup. Or clear just that task in Airflow to retry it.

**Q: Where are a task's logs?**
In the Airflow UI: click a run, then a task, then **Logs**. They're also inside the Airflow container under `/opt/airflow/logs/`, which is a Docker volume, so they survive restarts.

**Q: How do I re-run a month?**
In the UI, select the run and choose **Clear**, or run `airflow tasks clear taxi_monthly_cycle --start-date 2024-02-01 --end-date 2024-02-01 --yes`. Re-running is safe:
- the download says "already present"
- dbt rebuilds the same tables
- promotion registers the new run and decides again

One caveat: if later months have already arrived, dbt rebuilds with *all* of them, and the API's "tomorrow" follows the latest month, not the one you re-ran. Re-running an old month mainly re-checks that month's model.

**Q: Why must months be replayed in order?**
Each month's steps wait for the previous month's (`depends_on_past`). If you ask for a month whose previous month never ran, it waits forever. Replay forward, starting from the first month you haven't done.

**Q: Can I run things on my Mac while the containers are running?**
Reading is fine: the MLflow UI, the API, `curl`. But **never run a second MLflow server**, and **don't run `dbt build`, `train`, `promote` or the DuckDB UI on your Mac while a replay is running.** The containers and your Mac share the *same* database files (`mlflow/mlflow.db` and `data/warehouse.duckdb`). Two writers at once can cause "database is locked" errors, or even damage the files, because file locks aren't reliably shared between Docker and your Mac. The port overrides (`MLFLOW_PORT` etc.) let both *start*, but they don't make it safe.

**Q: How do I check the DAG file is valid after editing it?**
`docker compose exec airflow airflow dags list-import-errors` should say "No data found". Any typo shows up there, with the line number.

**Q: Does this work the same on Linux?**
This setup assumes a Mac. On Linux, files the containers write would belong to a different user ID; you'd add a `user:` line to `docker-compose.yml`.

---

## 6. Hands-on

### 1. Switch from your own servers to the containers

The containers use ports **5050**, **8000** and **8080**. Stop anything of yours on them first:
- **Ctrl-C** in your MLflow window and your API window.
- `dbt docs serve` has been holding 8080 since Chapter 2. Press Ctrl-C in its window if it's open; otherwise:
  ```bash
  kill $(lsof -ti tcp:8080)
  ```

Check all three ports are free. No output means free:
```bash
lsof -nP -iTCP:5050 -iTCP:8000 -iTCP:8080 -sTCP:LISTEN
```

If a port is still taken, `docker compose up` fails with "port is already allocated".

### 2. Start everything
```bash
cd ~/Projects/taxi-demand-mlops
docker compose up -d
docker compose ps
```
Add `--build` (`docker compose up -d --build`) only the first time, or after `pyproject.toml` / `uv.lock` change. If a build fails with "network timeout", just run it again: already-downloaded libraries are reused.
Wait until all three show **healthy** or **running** (about a minute). Then open:
- **Airflow:** http://127.0.0.1:8080
- **MLflow:** http://127.0.0.1:5050 (switch to *Model training*)
- **API docs:** http://127.0.0.1:8000/docs

### 3. Replay July 2024 yourself

February to June are done. The next month to replay is **July 2024**.

1. In Airflow, open `taxi_monthly_cycle` → **Trigger** → **Backfill**.
   - **Date Range:** 2024-07-01 → 2024-07-01
   - **Reprocess Behavior:** Missing and Errored Runs
   - **Max Active Runs:** 1
   - then **Run Backfill**

   Or, from a terminal:
   ```bash
   docker compose exec airflow airflow backfill create --dag-id taxi_monthly_cycle --from-date 2024-07-01 --to-date 2024-07-01 --max-active-runs 1 --reprocess-behavior failed
   ```
2. Watch the five tasks turn green (about 2–4 minutes; June took 134 seconds).
3. Then check:
   - the new run in MLflow, with exam month 2024-07
   - the promote task's log: promoted or rejected, and why. Now with five decimals, so a narrow win shows as one.
   - `curl http://127.0.0.1:8000/model-info`: tomorrow should now be **1 August 2024**

A backfill for a month that already succeeded does nothing. Pick the next month, or **Clear** the old one.

### 4. Break it on purpose
- **Uncommitted code:** add a blank line to `src/taxi_mlops/train.py`, don't commit, replay the next month, and read the promote log. Then run `git checkout -- src/taxi_mlops/train.py` and **Clear** that month, so it's retrained from committed code. (The rejected version keeps its "uncommitted" verdict forever. That's the audit trail working.)
- **API down:** run `docker compose stop api`, replay a month, and watch `reload_api` fail. Then run `docker compose start api`.

### 5. Stop everything
```bash
docker compose down
```
This stops the containers. Your data, MLflow history and Airflow history are all kept.

---

## 7. Check yourself

<details>
<summary>1. In one sentence, what does Airflow add?</summary>

For every month you replay, it runs the cycle (ingest → dbt build → train → promote → reload) in order, one month at a time. A failed step stops that month, and the next month waits for it.
</details>

<details>
<summary>2. What is a backfill, and why do we use one instead of catch-up?</summary>

A backfill runs the DAG for a chosen range of past dates, one run per date. We choose when and how many months to replay; catch-up would run every missing month the moment the DAG is switched on.
</details>

<details>
<summary>3. How does the run dated 2024-03-01 know to process March?</summary>

Its logical date is 2024-03-01, and the DAG turns that into <code>MONTH = 2024-03</code>, which every task receives (download March, exam = March).
</details>

<details>
<summary>4. Why did the first February attempt fail with "return code -9", and how was it fixed?</summary>

dbt (DuckDB) ran out of memory inside Docker, where the containers share ~8 GB, and the system killed it. The fix capped DuckDB's memory (it spills to disk beyond the cap) and made MLflow use one worker.
</details>

<details>
<summary>5. The containers run in Docker. How do they see your downloaded data and earlier MLflow runs?</summary>

The project folder is mounted into every container at <code>/opt/project</code>, so they read and write the same files as your Mac. And MLflow's artifact addresses (<code>mlflow-artifacts:/…</code>) don't depend on folder paths (Chapter 3), so old runs and models work unchanged.
</details>

<details>
<summary>6. v3 (trained on 2023) beat the monthly models in February and March, then lost in April. What does that tell you?</summary>

At first its better settings (127 leaves vs 63) outweighed the newer models' fresher data. As months passed, v3's knowledge aged, and a model trained on more recent months won. Old models fall behind as the world changes, which is why the loop retrains every month. (Chapter 8 also makes retraining reuse the champion's settings.)
</details>

<details>
<summary>7. Why does <code>promote</code> receive the run ID from <code>train</code> instead of taking "the latest run"?</summary>

So it judges exactly this month's model. "The latest run" could be an experiment you started by hand during the replay. Airflow passes train's last printed line (its run ID) to promote; this feature is called XCom.
</details>

---

**Next:** Chapter 7 — Detect drift (Evidently): measure how each new month differs from the same month last year, and use that as a second reason to retrain.
