-- The forecast rows must be exactly the 24 hours after the last actual hour, for every zone, with no
-- answer yet (trips null) and every feature filled in — otherwise the API can't forecast those hours.
with last_actual as (
    select max(pickup_hour_at) as last_hour from {{ ref('fct_zone_hour_demand') }}
),

forecast as (
    select * from {{ ref('mart_demand_features') }} where is_forecast
)

select 'expected 263 zones x 24 hours' as problem from forecast having count(*) <> 263 * 24
union all
select 'hour outside the next 24 hours' from forecast, last_actual
where pickup_hour_at <= last_hour or pickup_hour_at > last_hour + interval 24 hour
union all
select 'forecast row already has trips' from forecast where trips is not null
union all
select 'forecast row is missing a feature' from forecast
where lag_24h is null or lag_168h is null or rolling_mean_7d is null
