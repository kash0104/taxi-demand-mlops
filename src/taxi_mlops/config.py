import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PEEK_DIR = DATA_DIR / "peek"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"
SERVING_FEATURES_PATH = DATA_DIR / "forecast_features.parquet"  # written by dbt, read by the API

TRIP_URL_TEMPLATE = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

HISTORY_START, HISTORY_END = "2023-01", "2023-12"
REPLAY_START, REPLAY_END = "2024-01", "2025-12"

MLFLOW_DIR = PROJECT_ROOT / "mlflow"
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
EXPERIMENT_NAME = "taxi-demand"
MODEL_NAME = "taxi-demand"  # name in the Model Registry
PROMOTION_EXPERIMENT = "taxi-demand-promotions"  # append-only log of every promotion decision
MONITORING_EXPERIMENT = "taxi-demand-monitoring"  # one run per month: champion check, drift report, retrain decision

FEATURES = [
    "pickup_zone_id",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "lag_24h",
    "lag_168h",
    "rolling_mean_7d",
]
TARGET = "trips"
TRAIN_MONTHS = 12

# Retrain rule. Drift compares each new month with the same month a year earlier, on the columns that carry
# demand only: calendar columns differ just by how the weekdays fall, which is not a change in the world.
DRIFT_COLUMNS = ["trips", "lag_24h", "lag_168h", "rolling_mean_7d"]
# A distance, not a p-value test: with ~190k rows a month, p-values call even a 4% change "drift".
DRIFT_METHOD = "wasserstein"
DRIFT_THRESHOLD = 0.05  # Wasserstein (normed): trips moves ~0.003 per 1% change in demand (~15%); 2024 normal max 0.037
DRIFT_SHARE = 0.5  # dataset drift = at least half of DRIFT_COLUMNS drifted
MAX_WAPE_INCREASE = 0.10  # retrain when the champion's error is more than 10% worse than when it was tested
