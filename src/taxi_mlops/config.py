from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PEEK_DIR = DATA_DIR / "peek"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"

TRIP_URL_TEMPLATE = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

HISTORY_START, HISTORY_END = "2023-01", "2023-12"
REPLAY_START, REPLAY_END = "2024-01", "2025-12"
