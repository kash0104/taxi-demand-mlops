-- Replaces source freshness: the data is historical and replayed, so wall-clock age means nothing.
-- What matters is that every month whose file has arrived produced demand.
with arrived as (
    select distinct source_month as month from {{ ref('stg_tlc__yellow_trips') }}
),

demand as (
    select month, sum(trips) as trips from {{ ref('fct_zone_hour_demand') }} group by month
)

select a.month, d.trips
from arrived as a
left join demand as d on d.month = a.month
where coalesce(d.trips, 0) = 0
