from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel

from taxi_mlops.config import MLFLOW_TRACKING_URI, MODEL_NAME, SERVING_FEATURES_PATH


class Window(BaseModel):
    start: datetime
    end: datetime


class ModelInfo(BaseModel):
    model_name: str
    alias: str
    version: str
    run_id: str | None
    holdout_month: str | None
    holdout_wape: float | None
    loaded_at: datetime
    forecast_window: Window


class Forecast(BaseModel):
    zone_id: int
    zone_name: str
    borough: str
    hour: datetime
    forecast_trips: float
    model_version: str


class HourForecast(BaseModel):
    hour: datetime
    forecast_trips: float


class DayForecast(BaseModel):
    zone_id: int
    zone_name: str
    borough: str
    model_version: str
    hours: list[HourForecast]


def load_champion(tracking_uri: str):
    client = MlflowClient(tracking_uri)
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException as e:
        raise RuntimeError(
            f"There is no @champion for {MODEL_NAME} yet. Train and promote a model first: "
            "uv run python -m taxi_mlops.train, then uv run python -m taxi_mlops.promote"
        ) from e
    mlflow.set_tracking_uri(tracking_uri)
    # Load the exact version the alias pointed at, so the model and its reported version always match.
    return mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version.version}"), version


def load_forecast_features(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise RuntimeError(f"No forecast features at {path}. Build them: cd dbt && uv run dbt build")
    return pd.read_parquet(path)


def create_app(tracking_uri: str = MLFLOW_TRACKING_URI, features_path: Path = SERVING_FEATURES_PATH) -> FastAPI:
    state: dict = {}

    def load() -> None:
        model, version = load_champion(tracking_uri)
        features = load_forecast_features(features_path)
        # Swap everything at once, so a request never sees a new model with old features or vice versa.
        state.update(
            model=model,
            version=version,
            columns=model.metadata.get_input_schema().input_names(),
            features=features,
            loaded_at=datetime.now(timezone.utc),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load()
        yield

    app = FastAPI(
        title="Taxi demand forecasts",
        description="Day-ahead forecasts of NYC yellow-taxi pickups per zone per hour, from the @champion model.",
        lifespan=lifespan,
    )

    def zone_rows(zone_id: int) -> pd.DataFrame:
        rows = state["features"][state["features"]["pickup_zone_id"] == zone_id]
        if rows.empty:
            raise HTTPException(404, f"No forecasts for zone {zone_id}. NYC taxi zones are numbered 1 to 263.")
        return rows

    def predict(rows: pd.DataFrame) -> list[float]:
        return [round(float(value), 1) for value in state["model"].predict(rows[state["columns"]])]

    def window() -> Window:
        hours = state["features"]["pickup_hour_at"]
        return Window(start=hours.min(), end=hours.max())

    def info() -> ModelInfo:
        version = state["version"]
        wape = version.tags.get("holdout_wape")
        return ModelInfo(
            model_name=MODEL_NAME,
            alias="champion",
            version=str(version.version),
            run_id=version.run_id,
            holdout_month=version.tags.get("holdout_month"),
            holdout_wape=float(wape) if wape else None,
            loaded_at=state["loaded_at"],
            forecast_window=window(),
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/model-info", response_model=ModelInfo)
    def model_info() -> ModelInfo:
        return info()

    @app.get("/forecast", response_model=Forecast)
    def forecast(
        zone_id: int = Query(description="Taxi zone, 1–263 (132 = JFK Airport)"),
        hour: datetime = Query(description="New York local time, e.g. 2024-02-01T18:00"),
    ) -> Forecast:
        if hour.tzinfo is not None:
            raise HTTPException(422, "Give the hour without a timezone: all times are New York local time.")
        hour = hour.replace(minute=0, second=0, microsecond=0)  # 18:30 is in the 18:00 hour
        rows = zone_rows(zone_id)
        row = rows[rows["pickup_hour_at"] == pd.Timestamp(hour)]
        if row.empty:
            w = window()
            raise HTTPException(
                404,
                f"No forecast for {hour:%Y-%m-%dT%H:%M}. Forecasts cover {w.start:%Y-%m-%dT%H:%M} "
                f"to {w.end:%Y-%m-%dT%H:%M}, the 24 hours after the latest data.",
            )
        first = row.iloc[0]
        return Forecast(
            zone_id=zone_id,
            zone_name=first["zone_name"],
            borough=first["borough"],
            hour=hour,
            forecast_trips=predict(row)[0],
            model_version=str(state["version"].version),
        )

    @app.get("/forecast/{zone_id}", response_model=DayForecast)
    def forecast_day(zone_id: int) -> DayForecast:
        rows = zone_rows(zone_id).sort_values("pickup_hour_at")
        first = rows.iloc[0]
        return DayForecast(
            zone_id=zone_id,
            zone_name=first["zone_name"],
            borough=first["borough"],
            model_version=str(state["version"].version),
            hours=[HourForecast(hour=h, forecast_trips=t) for h, t in zip(rows["pickup_hour_at"], predict(rows))],
        )

    @app.post("/reload", response_model=ModelInfo)
    def reload() -> ModelInfo:
        """Re-read the champion and the forecast file, e.g. after a promotion or a dbt build."""
        try:
            load()
        except RuntimeError as e:
            raise HTTPException(503, f"Reload failed; still serving version {state['version'].version}. {e}")
        return info()

    return app


app = create_app()
