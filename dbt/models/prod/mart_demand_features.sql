with actuals as (
    select * from {{ ref('fct_zone_hour_demand') }}
),

-- The 24 hours after the last arrived hour, for every zone: the hours a day-ahead forecast is for.
-- They get trips = null and go through the same window below, so the API's features are computed
-- exactly like the training features (no training/serving skew).
next_day as (
    select
        zones.pickup_zone_id,
        unnest(range(last.hour + interval 1 hour, last.hour + interval 25 hour, interval 1 hour)) as pickup_hour_at
    from (select distinct pickup_zone_id from actuals) as zones
    cross join (select max(pickup_hour_at) as hour from actuals) as last
),

demand as (
    select zone_hour_sk, pickup_zone_id, pickup_hour_at, month, trips, false as is_forecast
    from actuals
    union all
    select
        pickup_zone_id || '|' || strftime(pickup_hour_at, '%Y-%m-%d %H'),
        pickup_zone_id,
        pickup_hour_at,
        strftime(pickup_hour_at, '%Y-%m'),
        null,
        true
    from next_day
),

holidays as (
    select holiday_date from {{ ref('us_federal_holidays') }}
),

-- Day-ahead rule: every feature uses only hours that started at least 24 hours before the hour being
-- forecast, so a forecast made at midnight can cover the whole coming day.
features as (
    select
        demand.zone_hour_sk,
        demand.pickup_zone_id,
        demand.pickup_hour_at,
        demand.month,
        hour(demand.pickup_hour_at) as hour_of_day,
        dayofweek(demand.pickup_hour_at) as day_of_week,
        dayofweek(demand.pickup_hour_at) in (0, 6) as is_weekend,
        holidays.holiday_date is not null as is_holiday,
        lag(demand.trips, 24) over zone_history as lag_24h,
        lag(demand.trips, 168) over zone_history as lag_168h,
        case
            when row_number() over zone_history > 191
                then avg(demand.trips) over (zone_history rows between 191 preceding and 24 preceding)
        end as rolling_mean_7d,
        demand.trips,
        demand.is_forecast
    from demand
    left join holidays on holidays.holiday_date = cast(demand.pickup_hour_at as date)
    window zone_history as (partition by demand.pickup_zone_id order by demand.pickup_hour_at)
)

select * from features
