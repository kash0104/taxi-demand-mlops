import mlflow
import pytest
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
    with pytest.raises(Exception):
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
