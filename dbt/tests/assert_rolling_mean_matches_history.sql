-- rolling_mean_7d must be the mean of the 168 hours ending 24 hours before pickup_hour_at,
-- and null until that full week of history exists. Checked on JFK (zone 132) to keep it fast.
with features as (
    select * from {{ ref('mart_demand_features') }} where pickup_zone_id = 132
),

demand as (
    select * from {{ ref('fct_zone_hour_demand') }} where pickup_zone_id = 132
),

expected as (
    select
        f.zone_hour_sk,
        avg(d.trips) as expected_mean,
        count(*) as hours_of_history
    from features as f
    join demand as d
        on d.pickup_hour_at between f.pickup_hour_at - interval 191 hour and f.pickup_hour_at - interval 24 hour
    group by f.zone_hour_sk
)

select f.zone_hour_sk, f.rolling_mean_7d, e.expected_mean, e.hours_of_history
from features as f
left join expected as e on e.zone_hour_sk = f.zone_hour_sk
where (coalesce(e.hours_of_history, 0) = 168 and (f.rolling_mean_7d is null or abs(f.rolling_mean_7d - e.expected_mean) > 1e-9))
    or (coalesce(e.hours_of_history, 0) < 168 and f.rolling_mean_7d is not null)
