import duckdb
import mlflow
import pytest
from fastapi.testclient import TestClient

from taxi_mlops import api, promote, train
from taxi_mlops.config import FEATURES, MODEL_NAME


@pytest.fixture
def env(synthetic_warehouse, tmp_path, monkeypatch):
    # The serving file below mirrors dbt/models/prod/mart_forecast_features.sql — keep the two in step.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "git_state", lambda: {"git_commit": "abc1234", "git_dirty": "false"})
    features = tmp_path / "forecast_features.parquet"
    con = duckdb.connect(str(synthetic_warehouse), read_only=True)
    con.execute(f"""
        COPY (
            select zone_hour_sk, cast(pickup_zone_id as bigint) as pickup_zone_id,
                   'Zone ' || pickup_zone_id as zone_name, 'Queens' as borough, pickup_hour_at,
                   cast(hour_of_day as bigint) as hour_of_day, cast(day_of_week as bigint) as day_of_week,
                   is_weekend, is_holiday, cast(lag_24h as bigint) as lag_24h,
                   cast(lag_168h as bigint) as lag_168h, rolling_mean_7d
            from prod.mart_demand_features where is_forecast order by pickup_zone_id, pickup_hour_at
        ) TO '{features}'
    """)
    con.close()
    return {"warehouse": str(synthetic_warehouse), "uri": f"sqlite:///{tmp_path}/mlflow.db", "features": features}


def train_and_promote(env, *args):
    run_id = train.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"], "--max-iter", "30", *args])
    promote.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"], "--run-id", run_id])


@pytest.fixture
def client(env):
    train_and_promote(env)
    with TestClient(api.create_app(env["uri"], env["features"])) as client:
        yield client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info_reports_the_champion(client):
    info = client.get("/model-info").json()

    assert (info["model_name"], info["alias"], info["version"]) == (MODEL_NAME, "champion", "1")
    assert info["holdout_month"] == "2024-01"
    assert info["forecast_window"] == {"start": "2024-02-01T00:00:00", "end": "2024-02-01T23:00:00"}


def test_forecast_matches_the_model_directly(client, env):
    body = client.get("/forecast", params={"zone_id": 132, "hour": "2024-02-01T18:00"}).json()

    mlflow.set_tracking_uri(env["uri"])
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    rows = duckdb.sql(f"select * from '{env['features']}' where pickup_zone_id = 132 and hour(pickup_hour_at) = 18").df()
    assert body["forecast_trips"] == round(float(model.predict(rows[FEATURES])[0]), 1)
    assert (body["zone_id"], body["zone_name"], body["hour"], body["model_version"]) == (
        132, "Zone 132", "2024-02-01T18:00:00", "1")


def test_hour_is_rounded_down_to_the_hour(client):
    half_past = client.get("/forecast", params={"zone_id": 132, "hour": "2024-02-01T18:30"}).json()
    on_the_hour = client.get("/forecast", params={"zone_id": 132, "hour": "2024-02-01T18:00"}).json()

    assert half_past == on_the_hour


def test_day_forecast_has_24_hours(client):
    body = client.get("/forecast/132").json()

    assert [h["hour"][11:13] for h in body["hours"]] == [f"{h:02d}" for h in range(24)]


def test_unknown_zone_is_404(client):
    response = client.get("/forecast", params={"zone_id": 999, "hour": "2024-02-01T18:00"})

    assert response.status_code == 404
    assert "999" in response.json()["detail"]


def test_hour_outside_window_is_404_and_names_the_window(client):
    response = client.get("/forecast", params={"zone_id": 132, "hour": "2024-03-01T10:00"})

    assert response.status_code == 404
    assert "2024-02-01T00:00" in response.json()["detail"] and "2024-02-01T23:00" in response.json()["detail"]


def test_bad_hour_format_is_422(client):
    assert client.get("/forecast", params={"zone_id": 132, "hour": "tomorrow"}).status_code == 422


def test_hour_with_timezone_is_refused(client):
    response = client.get("/forecast", params={"zone_id": 132, "hour": "2024-02-01T18:00Z"})

    assert response.status_code == 422
    assert "New York" in response.json()["detail"]


def test_reload_picks_up_new_champion(client, env):
    train_and_promote(env, "--max-iter", "100")
    assert client.get("/model-info").json()["version"] == "1"

    assert client.post("/reload").json()["version"] == "2"
    assert client.get("/forecast/132").json()["model_version"] == "2"


def test_startup_without_champion_fails_clearly(env):
    with pytest.raises(RuntimeError, match="promote"):
        with TestClient(api.create_app(env["uri"], env["features"])):
            pass


def test_startup_without_features_file_fails_clearly(env, tmp_path):
    train_and_promote(env)

    with pytest.raises(RuntimeError, match="dbt build"):
        with TestClient(api.create_app(env["uri"], tmp_path / "missing.parquet")):
            pass


def test_failed_reload_keeps_serving_the_old_model(client, env):
    env["features"].unlink()

    response = client.post("/reload")

    assert response.status_code == 503
    assert "still serving version 1" in response.json()["detail"]
    assert client.get("/forecast/132").json()["model_version"] == "1"


def test_startup_with_mlflow_down_says_to_start_it(env):
    with pytest.raises(RuntimeError, match="isn't reachable"):
        with TestClient(api.create_app("http://127.0.0.1:9", env["features"])):
            pass


def test_reload_with_corrupt_features_file_keeps_the_old_model(client, env):
    env["features"].write_bytes(b"this is not a parquet file")

    response = client.post("/reload")

    assert response.status_code == 503
    assert "still serving version 1" in response.json()["detail"]
    assert client.get("/forecast/132").json()["model_version"] == "1"


def test_reload_refuses_a_features_file_that_doesnt_fit_the_model(client, env):
    import pandas as pd

    pd.read_parquet(env["features"]).drop(columns=["lag_168h"]).to_parquet(env["features"])

    response = client.post("/reload")

    assert response.status_code == 503
    assert "lag_168h" in response.json()["detail"]
    assert client.get("/forecast/132").status_code == 200
