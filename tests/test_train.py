import mlflow
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from taxi_mlops import train
from taxi_mlops.config import FEATURES
from taxi_mlops.features import load_features


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # local artifact store (./mlruns) lands in tmp_path
    return f"sqlite:///{tmp_path}/mlflow.db"


def run_training(warehouse, tracking_uri, *args):
    return train.main(["--warehouse", str(warehouse), "--tracking-uri", tracking_uri, "--max-iter", "30", *args])


def test_hgb_run_logs_everything(synthetic_warehouse, tracking_uri):
    run_id = run_training(synthetic_warehouse, tracking_uri)

    client = MlflowClient(tracking_uri)
    run = client.get_run(run_id)
    assert {"holdout_wape", "holdout_mae", "holdout_rmse", "baseline_holdout_wape"} <= set(run.data.metrics)
    assert run.data.params["model"] == "hgb"
    assert run.data.params["holdout_month"] == "2024-01"
    assert (run.data.params["train_start"], run.data.params["train_end"]) == ("2023-01", "2023-12")
    assert run.data.params["features"] == ",".join(FEATURES)
    assert {"git_commit", "git_dirty"} <= set(run.data.tags)
    assert len(run.inputs.dataset_inputs) == 2
    assert {"holdout_jfk.png", "feature_importance.csv"} <= {a.path for a in client.list_artifacts(run_id)}

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    holdout = load_features(["2024-01"], synthetic_warehouse)
    assert len(model.predict(holdout[FEATURES])) == 3 * 744


def test_baseline_run_logs_metrics_without_model(synthetic_warehouse, tracking_uri):
    run_id = run_training(synthetic_warehouse, tracking_uri, "--model", "baseline")

    client = MlflowClient(tracking_uri)
    metrics = client.get_run(run_id).data.metrics
    assert metrics["holdout_wape"] == metrics["baseline_holdout_wape"]
    assert "feature_importance.csv" not in {a.path for a in client.list_artifacts(run_id)}
    mlflow.set_tracking_uri(tracking_uri)
    with pytest.raises(MlflowException):
        mlflow.pyfunc.load_model(f"runs:/{run_id}/model")


def test_drop_feature_removes_it_from_params_and_model_input(synthetic_warehouse, tracking_uri):
    run_id = run_training(synthetic_warehouse, tracking_uri, "--drop-feature", "lag_168h")

    params = MlflowClient(tracking_uri).get_run(run_id).data.params
    assert "lag_168h" not in params["features"].split(",")
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    assert "lag_168h" not in model.metadata.get_input_schema().input_names()


def test_unreachable_server_exits_with_start_command(synthetic_warehouse, capsys):
    with pytest.raises(SystemExit) as excinfo:
        train.main(["--warehouse", str(synthetic_warehouse), "--tracking-uri", "http://127.0.0.1:9"])

    assert excinfo.value.code != 0
    assert "mlflow server" in capsys.readouterr().err


def test_rerun_is_reproducible_and_creates_new_run(synthetic_warehouse, tracking_uri):
    first = run_training(synthetic_warehouse, tracking_uri)
    second = run_training(synthetic_warehouse, tracking_uri)

    client = MlflowClient(tracking_uri)
    assert first != second
    assert client.get_run(first).data.metrics["holdout_wape"] == client.get_run(second).data.metrics["holdout_wape"]


def test_missing_months_are_named(synthetic_warehouse, tracking_uri, capsys):
    with pytest.raises(SystemExit):
        run_training(synthetic_warehouse, tracking_uri, "--holdout-month", "2030-01")

    assert "2030-01" in capsys.readouterr().err


def test_model_accepts_plain_python_ints(synthetic_warehouse, tracking_uri):
    run_id = run_training(synthetic_warehouse, tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    row = {"pickup_zone_id": 132, "hour_of_day": 18, "day_of_week": 2, "is_weekend": False, "is_holiday": False,
           "lag_24h": 299, "lag_168h": 373, "rolling_mean_7d": 233.5}
    assert len(model.predict(pd.DataFrame([row]))) == 1


def test_run_records_a_fingerprint_of_all_training_rows(synthetic_warehouse, tracking_uri):
    run_id = run_training(synthetic_warehouse, tracking_uri)

    params = MlflowClient(tracking_uri).get_run(run_id).data.params
    window = [f"2023-{m:02d}" for m in range(1, 13)]
    assert params["train_data_hash"] == train.data_hash(load_features(window, synthetic_warehouse))


def test_git_state_is_unknown_when_git_is_missing(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(train.subprocess, "run", no_git)
    assert train.git_state() == {"git_commit": "unknown", "git_dirty": "unknown"}


def test_git_state_is_unknown_when_git_refuses(monkeypatch):
    class Failed:
        returncode = 128
        stdout = ""

    monkeypatch.setattr(train.subprocess, "run", lambda *args, **kwargs: Failed())
    assert train.git_state() == {"git_commit": "unknown", "git_dirty": "unknown"}


def test_empty_warehouse_exits_with_dbt_hint(tmp_path, tracking_uri, capsys):
    import duckdb

    empty = tmp_path / "empty.duckdb"
    con = duckdb.connect(str(empty))
    con.execute("create schema prod; create table prod.mart_demand_features (month varchar, trips integer)")
    con.close()

    with pytest.raises(SystemExit):
        train.main(["--warehouse", str(empty), "--tracking-uri", tracking_uri])

    assert "dbt build" in capsys.readouterr().err


def test_hgb_run_is_tagged_with_its_model_uri(synthetic_warehouse, tracking_uri):
    hgb = run_training(synthetic_warehouse, tracking_uri)
    baseline = run_training(synthetic_warehouse, tracking_uri, "--model", "baseline")

    client = MlflowClient(tracking_uri)
    assert client.get_run(hgb).data.tags["model_uri"].startswith("models:/")
    assert "model_uri" not in client.get_run(baseline).data.tags


def test_model_records_only_the_libraries_it_needs(synthetic_warehouse, tracking_uri):
    run_id = run_training(synthetic_warehouse, tracking_uri)

    mlflow.set_tracking_uri(tracking_uri)
    model_uri = MlflowClient(tracking_uri).get_run(run_id).data.tags["model_uri"]
    requirements = mlflow.pyfunc.get_model_dependencies(model_uri)
    names = {line.split("==")[0].lower() for line in open(requirements).read().split() if "==" in line}
    assert {"scikit-learn", "skops", "numpy", "pandas"} <= names
    assert not names & {"dbt-core", "duckdb", "matplotlib"}


def test_saving_a_model_never_has_to_guess_its_libraries(synthetic_warehouse, tracking_uri, monkeypatch):
    # Guessing means starting a separate Python process (slow, and in Docker it would bundle every
    # project library). The model should state its libraries explicitly instead.
    guesses = []
    original = mlflow.models.infer_pip_requirements
    monkeypatch.setattr(mlflow.models, "infer_pip_requirements", lambda *a, **k: guesses.append(1) or original(*a, **k))

    run_training(synthetic_warehouse, tracking_uri)

    assert guesses == []


def test_command_line_prints_the_run_id_last(synthetic_warehouse, tracking_uri, capsys, monkeypatch):
    # Airflow passes the last line a task prints to the next task, so promote gets the exact run.
    monkeypatch.setattr("sys.argv", ["train", "--warehouse", str(synthetic_warehouse),
                                     "--tracking-uri", tracking_uri, "--max-iter", "30"])
    train.cli()

    last_line = capsys.readouterr().out.strip().splitlines()[-1]
    assert MlflowClient(tracking_uri).get_run(last_line).info.run_id == last_line
