# Chapter 4 — Version & promote models (the Model Registry)

## In one sentence

We give every trained model a **numbered version**, and a written **rule** decides which single version is the **champion**: the one the forecasting system will actually use (from Chapter 5). A new model takes over only when it's **proven better**, every decision is **written down with its reason**, and any decision can be **undone**.

---

## 1. The story, in plain English

### The problem Chapter 3 left us with

In Chapter 3 we trained several models and gave each the same exam (January 2024). We now have a pile of trained models in MLflow. Four questions follow:

1. **Which one should the real system use?**
2. **Who decides,** and by what rule?
3. **If a new model turns out badly, can we go back?**
4. **Six months from now, can we prove *why* a model was chosen?**

The **Model Registry** answers all four.

### An analogy: hiring the official forecaster

Think of a company that employs **one official forecaster**. Everyone asks that person for tomorrow's numbers.

| In the analogy | In MLflow | In our project |
|---|---|---|
| A candidate who did an audition | a **run** that trained a model (Chapter 3) | e.g. "hgb lr=0.1 trees=300 leaves=63" |
| The candidate's HR file, with a staff number | a **registered model version** | `taxi-demand` version 1, 2, 3… |
| The badge "Official Forecaster" | the **`@champion` alias** | currently on version 3 |
| The badge "Newest candidate" | the **`@challenger` alias** | the last version evaluated |
| The hiring rules | the **promotion rule** | `decide()` in `promote.py` |
| The note in the file saying why they were hired or turned down | **version tags** | `decision`, `reason` |
| The HR history book, which is never rewritten | the **promotion log** | experiment `taxi-demand-promotions` |
| Re-hiring the previous forecaster | a **rollback** | `promote --rollback-to 1` |

### The hiring rules, in order

A new candidate (the **challenger**) only gets the badge if it passes **all** of these, checked in this order:

| # | Rule | Why |
|---|---|---|
| 1 | **Its code must be committed** (`git_dirty = false`) | If the code was mid-edit, nobody can say exactly what built the model, so it can't be reproduced or audited. |
| 2 | **The test must be fair.** The champion must not have *studied* the exam month. | Comparing on a month one model trained on is like letting one candidate see the answers. |
| 3 | **It must beat the lazy baseline** ("copy last week") | If even the lazy answer is better, the model isn't worth deploying. |
| 4 | **If there's no champion yet**, it becomes champion | First hire. |
| 5 | **It must beat the current champion on the same exam month** (a tie keeps the champion) | Only replace what works if the new one is genuinely better. |

"The same exam month" matters. We don't trust the champion's old score. We **re-test the champion** on the challenger's exam month, so both are marked on exactly the same questions.

---

## 2. What actually happened: the real story

This is the real sequence I ran on your MLflow server, with real numbers. The exam month is January 2024 throughout, and the baseline scores **0.277**. WAPE is the error rate, so lower is better.

| Step | Candidate | Its WAPE | Champion at the time (re-tested) | Verdict | Champion afterwards |
|---|---|---|---|---|---|
| 1 | **v1**: default settings | 0.217 | none yet | ✅ **promoted**: first model, beats the baseline | **v1** |
| 2 | **v2**: simpler trees (15 leaves) | 0.230 | v1: 0.217 | ❌ rejected: worse than the champion | v1 |
| 3 | **v3**: more detailed trees (127 leaves) | **0.212** | v1: 0.217 | ✅ **promoted**: beats the champion | **v3** |
| 4 | **v4**: slower learning (lr 0.05, 600 trees) | 0.215 | v3: 0.212 | ❌ rejected: better than v1, but **not better than v3** | v3 |
| 5 | **v5**: same as v3, but trained with **uncommitted code** | 0.212 | v3: 0.212 | ❌ rejected: code not committed | v3 |
| 6 | Rollback test: made v1 champion, then v3 again | — | — | 🔁 manual | **v3** |

Who held the "champion" badge over time:

```
 v1 ████████████ (promoted)
 v3             ████████████████████ (promoted, beat v1)  ── rollback to v1 ── back to v3 ──► now
 v2, v4, v5: never champion (rejected, each with a written reason)
```

Things to notice:
- **v4 was better than the original champion, but still rejected.** A candidate is compared with **whoever holds the badge now** (v3), not with history.
- **v5 had the same score as the champion, but was rejected for a different reason:** its code wasn't committed. Rule 1 comes first, regardless of score.
- **Nothing was deleted.** Rejected versions stay in the registry with their reasons. That's the audit trail.

---

## 3. What I ran, from where, step by step

**Where:** the project folder `~/Projects/taxi-demand-mlops`.

**Terminal 1** was already running the MLflow server, as in Chapter 3:
```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5050
```
Everything below ran in **Terminal 2**.

### Step 1: train a model (Chapter 3's command, unchanged)
```bash
uv run python -m taxi_mlops.train
```
Output:
```
Run 07b73d269465463f8a8045fbad242513 (hgb lr=0.1 trees=300 leaves=63) logged to experiment 'taxi-demand'
  holdout 2024-01: WAPE 0.217 vs baseline 0.277 (22% less error than the baseline)
```
**New in this chapter:** the run now also gets a tag `model_uri`, the exact address of the model it saved, so the promotion step knows which model to register.

### Step 2: try to promote it
```bash
uv run python -m taxi_mlops.promote
```
Output:
```
Run 07b73d26 (hgb lr=0.1 trees=300 leaves=63) is taxi-demand version 1 (@challenger)
  exam month 2024-01: challenger 0.217 | champion none yet | baseline 0.277
  decision: PROMOTED — first model, and it beats the baseline (0.217 vs 0.277)
  champion is now: version 1 -> models:/taxi-demand@champion
```
**What happened behind the scenes:**
1. It found the **latest training run that has a model** (baseline runs have none).
2. It **registered** that model as version 1 of `taxi-demand` and gave it the `@challenger` badge.
3. It looked for a current champion. There was none.
4. It applied the rules: the code is committed, and 0.217 beats the baseline's 0.277, so **promote**.
5. It moved the `@champion` badge to version 1.
6. It wrote the verdict and reason onto version 1 as **tags**, and added an entry to the **promotion log**.

### Step 3: a weaker candidate
```bash
uv run python -m taxi_mlops.train --max-leaf-nodes 15
uv run python -m taxi_mlops.promote
```
```
Run 08bb7533 (hgb lr=0.1 trees=300 leaves=15) is taxi-demand version 2 (@challenger)
  exam month 2024-01: challenger 0.230 | champion version 1 scored 0.217 | baseline 0.277
  decision: REJECTED — not better than the champion (version 1): 0.230 vs 0.217
  champion is now: version 1 -> models:/taxi-demand@champion
```
"champion version 1 scored 0.217" is the **re-test**: the champion re-sat the challenger's exam month.

### Step 4: a stronger candidate, then one in between
```bash
uv run python -m taxi_mlops.train --max-leaf-nodes 127
uv run python -m taxi_mlops.promote
```
```
  exam month 2024-01: challenger 0.212 | champion version 1 scored 0.217 | baseline 0.277
  decision: PROMOTED — beats the champion (version 1): 0.212 vs 0.217, and the baseline's 0.277
  champion is now: version 3 -> models:/taxi-demand@champion
```
```bash
uv run python -m taxi_mlops.train --learning-rate 0.05 --max-iter 600
uv run python -m taxi_mlops.promote
```
```
  exam month 2024-01: challenger 0.215 | champion version 3 scored 0.212 | baseline 0.277
  decision: REJECTED — not better than the champion (version 3): 0.215 vs 0.212
```

### Step 5: promote the champion's own run again (safe to repeat)
```bash
uv run python -m taxi_mlops.promote --run-id ac9133a4b2c746f7b0d87dbcbe2b72f7
```
```
Run ac9133a4 (hgb lr=0.1 trees=300 leaves=127) is taxi-demand version 3 (@challenger)
Nothing to do: version 3 is already the champion
```
No duplicate version was created. Running the command twice does no harm.

### Step 6: try to promote a baseline run
```bash
uv run python -m taxi_mlops.promote --run-id 50dea7060baa4b5fbcd963e66d00631a
```
```
error: run 50dea7060baa4b5fbcd963e66d00631a (baseline) has no model to register. Baseline runs don't
train one, and runs from before Chapter 4 weren't tagged with their model. Train a fresh one: ...
```

### Step 7: rollback, and a mistake
```bash
uv run python -m taxi_mlops.promote --rollback-to 1
```
```
Champion is now version 1 (manually made champion, replacing version 3) -> models:/taxi-demand@champion
```
```bash
uv run python -m taxi_mlops.promote --rollback-to 3
uv run python -m taxi_mlops.promote --rollback-to 99
```
```
error: taxi-demand has no version 99; the champion is unchanged
```

### Step 8: uncommitted code
I added a throwaway line to `train.py` without committing it, trained, and promoted:
```
  exam month 2024-01: challenger 0.212 | champion version 3 scored 0.212 | baseline 0.277
  decision: REJECTED — the code that trained it wasn't committed (git_dirty=true), so nobody could say exactly which code built it
```
Then I undid the edit with `git checkout -- src/taxi_mlops/train.py`.

### Step 9: load the champion by its badge, not its number
```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5050")
model = mlflow.pyfunc.load_model("models:/taxi-demand@champion")
```
Asked about **JFK on a Tuesday at 6pm** (yesterday 299 trips, last week 373, weekly average 233.5), the champion (v3) answered **391 trips**. This line is exactly how Chapter 5's API will load the model. It never needs to know the version number.

---

## 4. A bug I found, and why it matters

During step 7, the first version of the rollback **overwrote** the version's original verdict. Version 3's note "promoted: beats the champion…" was replaced with "manual rollback". **An audit trail that can rewrite itself isn't an audit trail.**

The fix (test-first):
- **Each version's first verdict is permanent.**
  - A rollback adds separate notes (`manual_reason`, `manual_at`).
  - If the same version is evaluated again later (say, against a newer champion), the new result goes under `latest_decision` / `latest_reason`.
  - Real example: I re-evaluated version 1 against today's champion (v3). Its tags now read `decision: promoted` (its original verdict, kept) **and** `latest_decision: rejected` ("not better than the champion (version 3): 0.217 vs 0.212").
- **Every decision is also appended to a separate log:** the MLflow experiment `taxi-demand-promotions`, one run per decision, never overwritten.

I restored versions 1 and 3's original verdicts from the console output above. Their `decided_at` says the true time wasn't recorded. The promotion log starts after the fix, so it holds the later decisions:

| Log entry | Champion before → after | Reason |
|---|---|---|
| manual rollback: version 1 | 3 → 1 | manually made champion, replacing version 3 |
| manual rollback: version 3 | 1 → 3 | manually made champion, replacing version 1 |
| rejected: version 4 | 3 → 3 | not better than the champion (version 3): 0.215 vs 0.212 |
| rejected: version 1 (re-evaluated) | 3 → 3 | not better than the champion (version 3): 0.217 vs 0.212 |

---

## 5. How it works inside: the flow

```
 uv run python -m taxi_mlops.promote [--run-id ID]
          │
          ▼
 1. Is the MLflow server up?                         (else: print the start command)
 2. Which run?  --run-id, or the latest run that has a model
          │      (no model_uri tag → "has no model to register")
          ▼
 3. register()  → taxi-demand version N              (re-uses the version if this run already has one)
                  copies the run's facts onto the version as tags
                  gives it the @challenger badge
          ▼
 4. Who is champion?  (none → skip to the rule)
    score() re-tests the champion on the challenger's exam month
          ▼
 5. decide()   the 5 rules, in order → PROMOTED or REJECTED + a plain-English reason
          ▼
 6. record()   write decision + reason onto version N (tags)
    if promoted: move the @champion badge to version N
    log_decision()  append one run to the "taxi-demand-promotions" experiment
          ▼
 7. Print the summary
```

## 6. Where every piece of code is

| What | File and line | What it does |
|---|---|---|
| The registry name and log name | [config.py:20-21](../../src/taxi_mlops/config.py#L20-L21) | `MODEL_NAME = "taxi-demand"`, `PROMOTION_EXPERIMENT = "taxi-demand-promotions"` |
| The new run tag | [train.py:201](../../src/taxi_mlops/train.py#L201) | `mlflow.set_tag("model_uri", model_info.model_uri)` |
| **The rule** | [promote.py:31-55](../../src/taxi_mlops/promote.py#L31-L55) `decide()` | the 5 checks, in order, each returning a reason |
| The re-test | [promote.py:58](../../src/taxi_mlops/promote.py#L58) `score()` | loads any model, gives it a month's rows (only the columns *that* model knows), returns WAPE |
| Registering | [promote.py:80-88](../../src/taxi_mlops/promote.py#L80-L88) `register()` | one version per run; `mlflow.register_model(...)` |
| Moving a badge | [promote.py:174](../../src/taxi_mlops/promote.py#L174), [205](../../src/taxi_mlops/promote.py#L205) | `client.set_registered_model_alias(MODEL_NAME, "champion", version)` |
| Writing the verdict | [promote.py:98](../../src/taxi_mlops/promote.py#L98) `record()` | version tags + `decided_at`. The first verdict is permanent; later evaluations of the same version go under `latest_*` |
| The history log | [promote.py:108](../../src/taxi_mlops/promote.py#L108) `log_decision()` | one run per decision in `taxi-demand-promotions` |
| Rollback | [promote.py:126](../../src/taxi_mlops/promote.py#L126) `rollback()` | moves `@champion`, adds `manual_reason`, logs it |
| The whole command | [promote.py:152](../../src/taxi_mlops/promote.py#L152) `main()` | the flow above |
| Tests | `tests/test_promote.py` | 28 tests: every rule, first champion, takeover, rejection, re-running, rollback, history kept, re-test failure |

The rule itself, the heart of the chapter:

```python
if git_dirty != "false":              → reject: "code wasn't committed"
if champion_saw_month:                → reject: "comparing on a month it trained on wouldn't be fair"
if challenger_wape >= baseline_wape:  → reject: "doesn't beat the baseline"
if champion_wape is None:             → promote: "first model, and it beats the baseline"
if challenger_wape < champion_wape:   → promote: "beats the champion"
otherwise                             → reject: "not better than the champion"
```

## 7. Where things are stored

| Thing | Where it physically lives |
|---|---|
| The registry: names, versions, badges, tags | `mlflow/mlflow.db` (the SQLite database behind the MLflow server) |
| The model files themselves | unchanged, in `mlflow/artifacts/1/models/m-…/`. **Registering doesn't copy anything.** A version is a pointer: version 3's source is `models:/m-d88bf40553f14e18b1b8866a12ce1642`. |
| The promotion log | MLflow experiment `taxi-demand-promotions`, also in `mlflow/mlflow.db` |

Times in `decided_at` / `manual_at` are in UTC (`+00:00`); India is 5h30 ahead.

---

## 8. Questions you might have

**Q: What's the difference between a run, a logged model, and a registered version?**

| | What it is | Example |
|---|---|---|
| **Run** | one training attempt, with its settings and scores | `ac9133a4…` |
| **Logged model** | the model files that run produced | `models:/m-d88bf…` |
| **Registered version** | a numbered entry in the registry pointing at a logged model, with the verdict attached | `taxi-demand` version 3 |

Not every run gets registered. Only runs you put forward for promotion do.

**Q: Why not just pick the lowest WAPE by eye?**
Three reasons:
- In Chapter 6 nobody will be watching: a scheduler will train and promote every month on its own.
- A written rule decides the same way every time.
- Every decision is recorded with its reason, so you can defend it later.

**Q: Why re-test the champion instead of using its old score?**
Its old score was from *its own* exam month. Once new months arrive (Chapter 6), the challenger's exam will be a newer month. Fair comparison means the same questions for both.

**Q: If it beats the champion, why must it also beat the baseline?**
The champion could itself have gone bad, for example after the world changes (drift, Chapter 7). Beating a bad champion isn't enough. The baseline is a floor that never moves.

**Q: v5 scored the same as the champion. Why reject it for "uncommitted code" rather than "not better"?**
The rules run in order, and the code check is first. Even a brilliant model is rejected if we can't say exactly what code built it. It might not be reproducible, and it can't be reviewed.

**Q: What happens to the old champion when a new one is promoted?**
Nothing is deleted. The `@champion` badge simply moves, and the old version stays in the registry, so you can roll back to it at any time.

**Q: What's `@challenger` for?**
It marks the latest candidate, so you can load it (`models:/taxi-demand@challenger`) to inspect or test it without touching the champion.

**Q: How will the forecasting API know which model to use?**
It always loads `models:/taxi-demand@champion`. Promoting or rolling back just moves the badge, so the API picks up the new model **without any code change or redeploy**.

**Q: What happens on a tie?**
The champion stays. A newcomer must be strictly better.

**Q: I've heard of "Staging" and "Production" stages in MLflow. Where are they?**
They were MLflow's older way of doing this, now deprecated. **Aliases** (`@champion`, `@challenger`) replace them and are more flexible: you choose the names.

**Q: What if the champion can't be re-tested, for example while dbt is rebuilding the warehouse?**
Nothing is promoted. You get `error: couldn't re-test champion version 3 on 2024-01: …` followed by `Nothing was promoted.` Run it again once the warehouse is available.

**Q: What does the saved model need to run?**
Exactly four libraries, pinned to the versions it was trained with: scikit-learn, skops, numpy and pandas. They're listed in the model's `requirements.txt`. We state them explicitly (`MODEL_REQUIREMENTS` in `train.py`) rather than let MLflow guess. Guessing was slow and would have bundled every project library, dbt included.

**Q: Is promotion automatic now?**
Not yet. You run the command. In Chapter 6, Airflow runs train → promote every (simulated) month.

---

## 9. Hands-on

From `~/Projects/taxi-demand-mlops`, with the MLflow server running in Terminal 1.

**Look at the registry in the UI:**
1. Open http://127.0.0.1:5050.
2. Click **Model training** (top left), then **Model registry** (left menu), then **taxi-demand**.
3. You'll see versions 1–5. The **Aliases** column shows `@champion` on version 3, and each version's **Tags** show its `decision` and `reason`.

**See the promotion log:**
1. Go to http://127.0.0.1:5050/#/experiments, the list of all experiments.
2. Open **taxi-demand-promotions**.
3. Each run is one decision: open one to see `champion_before`, `champion_after` and the `reason` tag.

### Try this

1. **Promote a new candidate.** Train with different settings and promote it. Predict the verdict *before* you press Enter.
   ```bash
   uv run python -m taxi_mlops.train --max-leaf-nodes 255
   uv run python -m taxi_mlops.promote
   ```
2. **Roll back and forward,** then find both entries in the promotion log:
   ```bash
   uv run python -m taxi_mlops.promote --rollback-to 1
   uv run python -m taxi_mlops.promote --rollback-to 3
   ```
   Remember to roll forward to whichever version should stay champion.
3. **Load the champion yourself** with `uv run python`:
   ```python
   import mlflow, pandas as pd
   mlflow.set_tracking_uri("http://127.0.0.1:5050")
   model = mlflow.pyfunc.load_model("models:/taxi-demand@champion")
   row = {"pickup_zone_id": 132, "hour_of_day": 18, "day_of_week": 2, "is_weekend": False,
          "is_holiday": False, "lag_24h": 299, "lag_168h": 373, "rolling_mean_7d": 233.5}
   print(model.predict(pd.DataFrame([row])))
   ```
   Change `lag_24h` to 100 (a quiet yesterday). How does the forecast move?

---

## 10. Check yourself

<details>
<summary>1. In one sentence, what does the Model Registry add on top of Chapter 3's experiment tracking?</summary>

Tracking records every training attempt; the registry picks which trained model is officially in use (the champion), gives models numbered versions, records why, and lets you switch or roll back without changing code.
</details>

<details>
<summary>2. List the promotion rules in order.</summary>

(1) Code committed; (2) fair comparison: the champion didn't train on the exam month; (3) beats the baseline; (4) no champion yet → promote; (5) beats the champion on the same month (ties keep the champion).
</details>

<details>
<summary>3. v4 (0.215) beat the original champion v1 (0.217). Why wasn't it promoted?</summary>

By then the champion was v3 (0.212). A challenger is compared with the current champion, and 0.215 isn't better than 0.212.
</details>

<details>
<summary>4. Why does the API load <code>models:/taxi-demand@champion</code> instead of "version 3"?</summary>

So promotions and rollbacks only move the badge. The API automatically uses whatever is champion, with no code change or redeploy.
</details>

<details>
<summary>5. Why does a rollback write <code>manual_reason</code> instead of overwriting <code>decision</code>?</summary>

So each version keeps the verdict from its first evaluation. Overwriting it would erase history, which is exactly the bug found while building this chapter. Later re-evaluations go under <code>latest_*</code>, and the promotion log keeps the full sequence.
</details>

<details>
<summary>6. Does registering a model copy its files?</summary>

No. A registered version is a pointer to the logged model's files (<code>models:/m-…</code>), plus metadata (tags, aliases).
</details>

---

**Next:** Chapter 5 — Serve predictions (FastAPI), where an API loads `@champion` and answers "how many taxis at zone X, hour Y?"
