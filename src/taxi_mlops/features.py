from pathlib import Path

import duckdb
import pandas as pd

from taxi_mlops.config import FEATURES, TARGET, TRAIN_MONTHS, WAREHOUSE_PATH
from taxi_mlops.months import add_months


def _connect(warehouse: Path) -> duckdb.DuckDBPyConnection:
    if not warehouse.exists():
        raise FileNotFoundError(f"No warehouse at {warehouse}. Build it first: cd dbt && uv run dbt build")
    try:
        return duckdb.connect(str(warehouse), read_only=True)
    except duckdb.IOException as e:
        raise RuntimeError(
            f"Could not open {warehouse}: another process has it open (a running dbt build, or a Python shell). "
            "Close it and retry."
        ) from e


def available_months(warehouse: Path = WAREHOUSE_PATH) -> list[str]:
    con = _connect(warehouse)
    try:
        rows = con.execute(
            "select distinct month from prod.mart_demand_features where trips is not null order by month"
        ).fetchall()
    finally:
        con.close()
    return [month for (month,) in rows]


def training_window(holdout_month: str, available: list[str], n: int = TRAIN_MONTHS) -> list[str]:
    if holdout_month not in available:
        span = f"{available[0]} to {available[-1]}" if available else "none"
        raise ValueError(f"Holdout month {holdout_month} is not in the warehouse (available: {span})")
    window = [add_months(holdout_month, -i) for i in range(n, 0, -1)]
    missing = [month for month in window if month not in available]
    if missing:
        raise ValueError(f"Training needs the {n} months before {holdout_month}, but {missing[0]} is not in the warehouse")
    return window


def load_features(months: list[str], warehouse: Path = WAREHOUSE_PATH) -> pd.DataFrame:
    columns = ", ".join(FEATURES + [TARGET, "month", "pickup_hour_at"])
    con = _connect(warehouse)
    try:
        # Rows without a full week of history (rolling_mean_7d null) are left out so every feature is
        # complete; rows with trips null are future hours waiting to be forecast, not training data.
        return con.execute(
            f"""
            select {columns}
            from prod.mart_demand_features
            where list_contains($months, month) and trips is not null and rolling_mean_7d is not null
            order by pickup_zone_id, pickup_hour_at
            """,
            {"months": months},
        ).df()
    finally:
        con.close()
