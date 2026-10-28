with trips as (
    select * from {{ ref('stg_tlc__yellow_trips') }}
),

zones as (
    select zone_id, borough, service_zone
    from {{ ref('stg_tlc__taxi_zones') }}
    where zone_id between 1 and 263  -- 264 = Unknown, 265 = Outside of NYC
),

arrived_months as (
    select distinct source_month as month, strptime(source_month, '%Y-%m') as month_start
    from trips
),

-- Hours are generated per arrived month, so a missing month stays missing instead of being zero-filled.
hours as (
    select
        month,
        unnest(range(month_start, month_start + interval 1 month, interval 1 hour)) as pickup_hour_at
    from arrived_months
),

spine as (
    select
        zones.zone_id as pickup_zone_id,
        zones.borough,
        zones.service_zone,
        hours.month,
        hours.pickup_hour_at
    from zones
    cross join hours
),

hourly_trips as (
    select
        pickup_zone_id,
        date_trunc('hour', pickup_at) as pickup_hour_at,
        count(*) as trips
    from trips
    where strftime(pickup_at, '%Y-%m') = source_month  -- drop stray-dated trips
    group by pickup_zone_id, date_trunc('hour', pickup_at)
)

select
    spine.pickup_zone_id || '|' || strftime(spine.pickup_hour_at, '%Y-%m-%d %H') as zone_hour_sk,
    spine.pickup_zone_id,
    spine.pickup_hour_at,
    spine.month,
    spine.borough,
    spine.service_zone,
    cast(coalesce(hourly_trips.trips, 0) as integer) as trips
from spine
left join hourly_trips
    on hourly_trips.pickup_zone_id = spine.pickup_zone_id
    and hourly_trips.pickup_hour_at = spine.pickup_hour_at
order by spine.pickup_zone_id, spine.pickup_hour_at
