import subprocess
import sys

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from taxi_mlops import monitor, promote, train
from taxi_mlops.config import DRIFT_COLUMNS, MODEL_NAME, MONITORING_EXPERIMENT
from taxi_mlops.features import load_features
from taxi_mlops.monitor import Drift, decide, measure_drift

calm = Drift({column: 0.01 for column in DRIFT_COLUMNS}, threshold=0.05)


def monitor_run(env, *args):
    return monitor.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"], *args])


def monitoring_runs(env):
    client = MlflowClient(env["uri"])
    experiment = client.get_experiment_by_name(MONITORING_EXPERIMENT)
    return client.search_runs([experiment.experiment_id]) if experiment else []


@pytest.fixture
def champion(env):
    """A champion trained on 2023 and tested on 2024-01, the synthetic warehouse's last month."""
    train.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"], "--max-iter", "30",
                "--holdout-month", "2024-01"])
    promote.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"]])
    return MlflowClient(env["uri"]).get_model_version_by_alias(MODEL_NAME, "champion")


def test_drifted_columns_include_the_threshold():
    drift = Drift({"a": 0.05, "b": 0.049}, threshold=0.05)

    assert drift.drifted == ["a"]
    assert drift.share == 0.5


def test_no_champion_means_retrain():
    decision = decide(calm, champion_version=None)

    assert decision.retrain
    assert "no champion" in decision.reason


def test_error_rise_above_limit_triggers_retrain():
    decision = decide(calm, champion_version="11", champion_wape=0.21, champion_exam_wape=0.186)

    assert decision.retrain
    assert "0.18600" in decision.reason and "0.21000" in decision.reason and "10%" in decision.reason


def test_error_rise_within_limit_and_no_drift_skips():
    decision = decide(calm, champion_version="11", champion_wape=0.19, champion_exam_wape=0.186)

    assert not decision.retrain
    assert "within" in decision.reason


def test_rise_exactly_at_the_limit_does_not_retrain():
    decision = decide(calm, champion_version="11", champion_wape=0.625, champion_exam_wape=0.5, max_wape_increase=0.25)

    assert not decision.retrain


def test_half_the_columns_drifting_triggers_retrain():
    drift = Drift({**calm.scores, "trips": 0.06, "lag_24h": 0.055}, threshold=0.05)

    decision = decide(drift, champion_version="11", champion_wape=0.186, champion_exam_wape=0.186)

    assert decision.retrain
    assert "2 of 4" in decision.reason and "trips" in decision.reason and "lag_24h" in decision.reason


def test_one_drifted_column_is_not_dataset_drift():
    drift = Drift({**calm.scores, "trips": 0.06}, threshold=0.05)

    assert not decide(drift, champion_version="11", champion_wape=0.186, champion_exam_wape=0.186).retrain


def test_every_trigger_that_fires_is_reported():
    drift = Drift({**calm.scores, "trips": 0.06, "lag_24h": 0.055}, threshold=0.05)

    decision = decide(drift, champion_version="11", champion_wape=0.25, champion_exam_wape=0.186)

    assert decision.retrain
    assert "rose" in decision.reason and "drifted" in decision.reason


def test_force_retrains_and_says_so():
    decision = decide(calm, champion_version="11", champion_wape=0.186, champion_exam_wape=0.186, force=True)

    assert decision.retrain
    assert "forced" in decision.reason


def test_champion_that_trained_on_the_month_skips_the_performance_check():
    decision = decide(calm, champion_version="11", champion_saw_month=True)

    assert not decision.retrain
    assert "trained on" in decision.reason


def test_identical_months_show_no_drift(synthetic_warehouse):
    reference = load_features(["2023-01"], synthetic_warehouse)

    drift, _ = measure_drift(reference.copy(), reference)

    assert all(score < 0.001 for score in drift.scores.values())
    assert drift.share == 0


def test_doubled_demand_drifts_in_every_demand_column(synthetic_warehouse):
    reference = load_features(["2023-01"], synthetic_warehouse)
    current = load_features(["2024-01"], synthetic_warehouse)
    current[DRIFT_COLUMNS] = current[DRIFT_COLUMNS] * 2

    drift, snapshot = measure_drift(current, reference)

    assert drift.share == 1.0
    evidently_count = next(m["value"]["count"] for m in snapshot.dict()["metrics"]
                           if m["metric_name"].startswith("DriftedColumnsCount"))
    assert evidently_count == len(drift.drifted)


def test_only_demand_columns_are_checked(synthetic_warehouse):
    months = load_features(["2023-01"], synthetic_warehouse)

    drift, _ = measure_drift(months, months)

    assert list(drift.scores) == DRIFT_COLUMNS


def test_without_a_champion_the_monitor_asks_for_a_retrain(env):
    decision = monitor_run(env, "--month", "2024-01")

    assert decision.retrain
    [run] = monitoring_runs(env)
    assert run.data.tags["decision"] == "retrain"
    assert run.data.params["champion_version"] == "none"


def test_champion_on_its_own_exam_month_is_steady(env, champion):
    decision = monitor_run(env, "--month", "2024-01")

    assert not decision.retrain
    [run] = monitoring_runs(env)
    assert run.data.metrics["champion_wape"] == pytest.approx(float(champion.tags["holdout_wape"]), rel=1e-9)
    assert run.data.metrics["champion_wape_change"] == pytest.approx(0, abs=1e-9)
    history = MlflowClient(env["uri"]).get_metric_history(run.info.run_id, "champion_wape")
    assert [point.step for point in history] == [0]  # months since 2024-01


def test_report_is_logged_as_html(env, champion):
    monitor_run(env, "--month", "2024-01")

    [run] = monitoring_runs(env)
    assert mlflow.artifacts.load_text(f"runs:/{run.info.run_id}/drift_report.html").lstrip().startswith("<!DOCTYPE html>")


def test_zero_threshold_marks_every_column_as_drifted(env, champion):
    decision = monitor_run(env, "--month", "2024-01", "--drift-threshold", "0")

    assert decision.retrain
    [run] = monitoring_runs(env)
    assert run.data.metrics["drift_share"] == 1.0


def test_force_retrain_flag_is_recorded(env, champion):
    decision = monitor_run(env, "--month", "2024-01", "--force-retrain")

    assert decision.retrain
    [run] = monitoring_runs(env)
    assert run.data.params["force_retrain"] == "True"
    assert "forced" in run.data.tags["reason"]


def test_default_month_is_the_latest_arrived(env):
    monitor_run(env)

    [run] = monitoring_runs(env)
    assert run.data.params["month"] == "2024-01"


def test_month_not_in_the_warehouse_is_named(env, capsys):
    with pytest.raises(SystemExit) as stopped:
        monitor_run(env, "--month", "2024-05")

    assert stopped.value.code == 1
    assert "2024-05" in capsys.readouterr().err


def test_missing_reference_month_is_named_and_nothing_is_logged(env, capsys):
    with pytest.raises(SystemExit) as stopped:
        monitor_run(env, "--month", "2023-06")

    assert stopped.value.code == 1
    assert "2022-06" in capsys.readouterr().err
    assert monitoring_runs(env) == []


def test_unreachable_mlflow_is_a_clear_error(env, capsys):
    with pytest.raises(SystemExit) as stopped:
        monitor.main(["--warehouse", env["warehouse"], "--tracking-uri", "http://127.0.0.1:9", "--month", "2024-01"])

    assert stopped.value.code == 1
    assert "no MLflow server" in capsys.readouterr().err


def test_champion_that_trained_on_the_month_is_not_scored(env, champion):
    MlflowClient(env["uri"]).set_model_version_tag(MODEL_NAME, champion.version, "train_end", "2024-01")

    decision = monitor_run(env, "--month", "2024-01")

    assert not decision.retrain
    assert "trained on" in decision.reason
    [run] = monitoring_runs(env)
    assert "champion_wape" not in run.data.metrics


def test_champion_much_worse_than_when_tested_triggers_retrain(env, champion):
    halved = float(champion.tags["holdout_wape"]) / 2
    MlflowClient(env["uri"]).set_model_version_tag(MODEL_NAME, champion.version, "holdout_wape", str(halved))

    decision = monitor_run(env, "--month", "2024-01")

    assert decision.retrain
    assert "rose" in decision.reason
    [run] = monitoring_runs(env)
    assert run.data.metrics["champion_exam_wape"] == pytest.approx(halved)
    assert run.data.metrics["champion_wape_change"] == pytest.approx(1.0)


def test_check_up_records_who_ran_it(env, monkeypatch):
    monkeypatch.delenv("AIRFLOW_CTX_DAG_RUN_ID", raising=False)
    monitor_run(env, "--month", "2024-01")
    monkeypatch.setenv("AIRFLOW_CTX_DAG_RUN_ID", "backfill__2024-01-01T00:00:00+00:00")
    monitor_run(env, "--month", "2024-01")

    who = sorted(run.data.tags["triggered_by"] for run in monitoring_runs(env))
    assert who == ["backfill__2024-01-01T00:00:00+00:00", "by hand"]


def test_cli_prints_the_decision_last(env, champion, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["monitor", "--warehouse", env["warehouse"], "--tracking-uri", env["uri"],
                                     "--month", "2024-01"])
    capsys.readouterr()

    monitor.cli()

    assert capsys.readouterr().out.strip().splitlines()[-1] == "skip"


def test_decision_is_last_even_with_stderr_mixed_in(env):
    # How Airflow sees it: a separate process, stdout and stderr in one stream, last line handed to the branch.
    result = subprocess.run(
        [sys.executable, "-m", "taxi_mlops.monitor", "--warehouse", env["warehouse"], "--tracking-uri", env["uri"],
         "--month", "2024-01"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True,
    )

    assert result.stdout.strip().splitlines()[-1] == "retrain"  # no champion in a fresh store
