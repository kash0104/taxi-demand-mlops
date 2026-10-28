with demand as (
    select * from {{ ref('fct_zone_hour_demand') }}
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
        demand.trips
    from demand
    left join holidays on holidays.holiday_date = cast(demand.pickup_hour_at as date)
    window zone_history as (partition by demand.pickup_zone_id order by demand.pickup_hour_at)
)

select * from features
