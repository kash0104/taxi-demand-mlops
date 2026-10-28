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
            f"Could not open {warehouse}. If another process has it open (a running dbt build, or a Python shell), "
            f"close it and retry. DuckDB said: {e}"
        ) from e


def _query(warehouse: Path, sql: str, params: dict | None = None) -> duckdb.DuckDBPyConnection:
    con = _connect(warehouse)
    try:
        return con.execute(sql, params)
    except duckdb.CatalogException as e:
        con.close()
        raise RuntimeError(f"{warehouse} has no prod.mart_demand_features table yet. Build it: cd dbt && uv run dbt build") from e


def available_months(warehouse: Path = WAREHOUSE_PATH) -> list[str]:
    result = _query(warehouse, "select distinct month from prod.mart_demand_features where trips is not null order by month")
    try:
        return [month for (month,) in result.fetchall()]
    finally:
        result.close()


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
    # Rows without a full week of history (rolling_mean_7d null) are left out so every feature is
    # complete; rows with trips null are future hours waiting to be forecast, not training data.
    result = _query(
        warehouse,
        f"""
        select {columns}
        from prod.mart_demand_features
        where list_contains($months, month) and trips is not null and rolling_mean_7d is not null
        order by pickup_zone_id, pickup_hour_at
        """,
        {"months": months},
    )
    try:
        df = result.df()
    finally:
        result.close()
    # DuckDB INTEGER arrives as int32, but plain Python, CSV and JSON integers are int64. The model's
    # signature copies these types, so train on the types the API will actually send.
    return df.astype({column: "int64" for column in df.select_dtypes("int32").columns})
