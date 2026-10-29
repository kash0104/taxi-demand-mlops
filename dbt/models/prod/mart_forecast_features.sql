{{ config(materialized='external', location='../data/forecast_features.parquet') }}

with features as (
    select * from {{ ref('mart_demand_features') }} where is_forecast
),

zones as (
    select zone_id, zone_name, borough from {{ ref('stg_tlc__taxi_zones') }}
)

select
    features.zone_hour_sk,
    cast(features.pickup_zone_id as bigint) as pickup_zone_id,
    zones.zone_name,
    zones.borough,
    features.pickup_hour_at,
    cast(features.hour_of_day as bigint) as hour_of_day,
    cast(features.day_of_week as bigint) as day_of_week,
    features.is_weekend,
    features.is_holiday,
    cast(features.lag_24h as bigint) as lag_24h,
    cast(features.lag_168h as bigint) as lag_168h,
    features.rolling_mean_7d
from features
join zones on zones.zone_id = features.pickup_zone_id
order by features.pickup_zone_id, features.pickup_hour_at
