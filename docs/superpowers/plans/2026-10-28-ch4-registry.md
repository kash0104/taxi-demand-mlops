# Chapter 4: Version & Promote Models — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register trained models in the MLflow Model Registry as numbered versions, and move a `@champion` alias to a new version only when a written promotion rule says it's better. Every decision and its reason is recorded on the version. Rollback is supported. Ship a Chapter 4 guide a non-technical reader can follow, and retrofit Chapter 3's guide with the plain-English walkthrough from chat.

**Architecture:** One new module, `promote.py`:
- a pure `decide()` function: the rule, fully unit-tested
- `score()`: re-scores any registered model on a given month
- `register()`: idempotent; one version per run
- a CLI `main()` that registers the chosen run as `@challenger`, re-scores the current `@champion` on the challenger's holdout month, applies `decide()`, moves `@champion` if promoted, and writes the decision as version tags

`train.py` gains a `model_uri` run tag so promotion knows exactly which logged model a run produced.

**Tech Stack:** MLflow 3.17 Model Registry (versions, aliases, version tags), existing `features`/`metrics`/`train` modules.

**Spec:** `docs/superpowers/specs/2026-10-27-taxi-demand-mlops-design.md` (§6 retrain/promotion rules, §12 carry-overs)

## Global Constraints

- **Registered model name:** `taxi-demand`. Aliases are `champion` and `challenger`. No deprecated "stages".
- **Promotion rule, checked in this order.** The first failing check rejects, and every reason is plain English with the numbers:
  1. The run's `git_dirty` must be `"false"`, otherwise: code not committed or unknown.
  2. The champion must not have trained on the challenger's holdout month. If its `train_end` ≥ that month, comparing would be unfair.
  3. The challenger's WAPE must be strictly below the baseline WAPE for that month.
  4. If there's no champion yet, promote.
  5. The challenger's WAPE must be strictly below the champion's WAPE **re-scored on the challenger's holdout month**. Ties keep the champion.
- **Promote the evaluated model as-is.** No refit on the holdout month, so the champion is exactly what was tested. Record this as a spec §12 decision.
- **Re-scoring uses the model's own input columns** (`metadata.get_input_schema().input_names()`), so champions trained `--drop-feature` still score correctly.
- **Idempotent:** promoting the same run twice reuses its version and never creates a duplicate.
- **Version tags:** `holdout_month`, `train_start`, `train_end`, `holdout_wape`, `baseline_holdout_wape`, `git_commit`, `git_dirty`, plus after a decision `decision` (`promoted` / `rejected` / `manual rollback`), `reason`, `compared_with_version`, `champion_wape_on_month`.
- **Tests:** integration tests monkeypatch `train.git_state` to a clean state, so they don't depend on the developer's working tree.
- **Guides:** follow the non-technical-reader structure in `CLAUDE.md`.
- **Conventions:** the earlier plans' global constraints still apply.

## Review Focus

1. **Server down, run ID unknown, or run without a model (baseline, or a run older than the `model_uri` tag):** a clear message, not a traceback. → `test_baseline_run_cannot_be_promoted`, `test_unknown_run_is_named`
2. **Running promote twice on the same run:** no duplicate version, and the same outcome. → `test_promoting_same_run_twice_reuses_version`
3. **Unfair comparison:** a champion that trained on the comparison month. → `test_decide_refuses_when_champion_saw_the_month`
4. **A champion with a different feature set:** re-scoring must still work. → `test_score_uses_the_models_own_columns`
5. **Rollback to a version that doesn't exist:** a clear error, and the champion is unchanged. → `test_rollback_to_missing_version_is_refused`

---

### Task 1: The rule (`decide`) and `model_uri` tag

**Files:** Create `src/taxi_mlops/promote.py`, `tests/test_promote.py`. Modify `src/taxi_mlops/config.py` (`MODEL_NAME = "taxi-demand"`), `src/taxi_mlops/train.py` (tag `model_uri`), `tests/test_train.py`.

**Interfaces — produces:**
- `promote.Decision(promote: bool, reason: str)`, a frozen dataclass.
- `promote.decide(challenger_wape: float, baseline_wape: float, champion_wape: float | None = None, champion_version: str | None = None, git_dirty: str = "false", champion_saw_month: bool = False, month: str = "") -> Decision`
- The `train` run tag `model_uri` equals `ModelInfo.model_uri`. Only `hgb` runs have it.

- [ ] **Step 1:** Write failing tests:
  - `test_hgb_run_is_tagged_with_its_model_uri`: the tag starts `models:/`, and a baseline run has none.
  - Eight `decide` cases:
    - first model beats baseline → promote
    - first model loses to baseline → reject, reason mentions baseline
    - beats champion and baseline → promote, reason has both numbers
    - worse than champion → reject
    - tie → reject
    - beats champion but not baseline → reject
    - dirty → reject, reason mentions "commit"
    - `git_dirty="unknown"` → reject
    - `test_decide_refuses_when_champion_saw_the_month` → reject, reason mentions the month
- [ ] **Step 2:** FAIL. Implement. PASS. Commit `feat: promotion rule and model_uri run tag`.

### Task 2: Register, score, promote, roll back

**Interfaces — produces:**
- `promote.score(model_uri: str, month: str, warehouse: Path = WAREHOUSE_PATH) -> float`: WAPE.
- `promote.register(client, run) -> ModelVersion`: reuses the existing version for a run. Otherwise it calls `mlflow.register_model(run.data.tags["model_uri"], MODEL_NAME, tags=…)`.
- `promote.main(argv=None) -> Decision`, a CLI: `python -m taxi_mlops.promote [--run-id ID] [--rollback-to VERSION] [--tracking-uri URI] [--warehouse PATH]`.
  - Default run: the latest finished run in experiment `taxi-demand` with `params.model = 'hgb'`.
  - It prints a plain-English summary: the version, the decision, the reason, and who is champion now.

- [ ] **Step 1:** Write failing integration tests (SQLite tracking, synthetic warehouse, clean git patched):
  - `test_first_model_becomes_champion`
  - `test_worse_model_is_rejected_and_champion_kept`: train with `--max-iter 1`. The version has `decision=rejected`, and its reason mentions the champion's version.
  - `test_better_model_takes_over`: the champion moves.
  - `test_promoting_same_run_twice_reuses_version`
  - `test_baseline_run_cannot_be_promoted`: `SystemExit`, stderr mentions "no model".
  - `test_unknown_run_is_named`
  - `test_score_matches_the_runs_own_metric`
  - `test_score_uses_the_models_own_columns`: a model trained `--drop-feature lag_168h` is scored without error.
  - `test_rollback_moves_champion_and_records_it`
  - `test_rollback_to_missing_version_is_refused`
  - `test_champion_loads_by_alias`: `models:/taxi-demand@champion` predicts.
- [ ] **Step 2:** FAIL. Implement. PASS. Run the full suite. Commit `feat: register models and promote by rule with an audit trail`.

### Task 3: Real promotions, guides

- [ ] **Step 1:** On the live server: promote the latest default `hgb` run (expect v1 to become champion), then promote a weaker run (expect rejection). Train and promote a stronger candidate if one exists; try `--max-leaf-nodes 127` and `--learning-rate 0.05 --max-iter 600`. Roll back and forward. Record the real outputs.
- [ ] **Step 2:** Verify the registry UI (Model registry → taxi-demand → versions, aliases, tags) in the browser pane.
- [ ] **Step 3:** Write `docs/chapters/04-version-and-promote.md` in the non-technical structure, using the real outputs.
- [ ] **Step 4:** Add a "Plain-English walkthrough" and an FAQ to `03-train-and-track.md`, from the chat explanations: student and exam; the three kinds of input; the five-hop feature path; the metrics worked example; baseline vs model with real rows and totals.
- [ ] **Step 5:** Update the README, `CLAUDE.md`, and the spec (§12 decisions; Chapter 4 table row). Commit `docs: chapter 4 guide; plain-English walkthrough for chapter 3`.
