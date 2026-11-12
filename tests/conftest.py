import duckdb
import pytest

from taxi_mlops import train

SYNTHETIC_MART_SQL = """
create schema prod;
create table prod.mart_demand_features as
with hours as (
    select unnest(range(timestamp '2023-01-01', timestamp '2024-02-02', interval 1 hour)) as pickup_hour_at
),
zones as (
    select unnest([1, 2, 132]) as pickup_zone_id
),
demand as (
    select
        zones.pickup_zone_id,
        hours.pickup_hour_at,
        hours.pickup_hour_at >= timestamp '2024-02-01' as is_forecast,
        case when hours.pickup_hour_at >= timestamp '2024-02-01' then null else cast(round(
            (case zones.pickup_zone_id when 1 then 2 when 2 then 10 else 40 end)
            * (1.5 + sin(2 * pi() * hour(hours.pickup_hour_at) / 24))
            * (case when dayofweek(hours.pickup_hour_at) in (0, 6) then 0.7 else 1.0 end)
            + hash(zones.pickup_zone_id, hours.pickup_hour_at) % 5
        ) as integer) end as trips
    from zones cross join hours
)
select
    pickup_zone_id || '|' || strftime(pickup_hour_at, '%Y-%m-%d %H') as zone_hour_sk,
    pickup_zone_id,
    pickup_hour_at,
    strftime(pickup_hour_at, '%Y-%m') as month,
    hour(pickup_hour_at) as hour_of_day,
    dayofweek(pickup_hour_at) as day_of_week,
    dayofweek(pickup_hour_at) in (0, 6) as is_weekend,
    false as is_holiday,
    lag(trips, 24) over zone_history as lag_24h,
    lag(trips, 168) over zone_history as lag_168h,
    case when row_number() over zone_history > 191
        then avg(trips) over (zone_history rows between 191 preceding and 24 preceding) end as rolling_mean_7d,
    trips,
    is_forecast
from demand
window zone_history as (partition by pickup_zone_id order by pickup_hour_at)
"""


@pytest.fixture
def synthetic_warehouse(tmp_path):
    """3 zones x 2023-01..2024-01 hourly, plus 24 forecast hours (2024-02-01, trips null), shaped like
    prod.mart_demand_features."""
    path = tmp_path / "warehouse.duckdb"
    con = duckdb.connect(str(path))
    con.execute(SYNTHETIC_MART_SQL)
    con.close()
    return path


@pytest.fixture
def env(synthetic_warehouse, tmp_path, monkeypatch):
    """The synthetic warehouse plus an empty MLflow store, with git reported clean so promotion can happen."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "git_state", lambda: {"git_commit": "abc1234", "git_dirty": "false"})
    return {"warehouse": str(synthetic_warehouse), "uri": f"sqlite:///{tmp_path}/mlflow.db"}
