-- lag_24h and lag_168h must equal the actual trips 24 and 168 hours earlier in the same zone.
-- Joining on time (not row position) catches gaps between months and off-by-one lags.
select
    f.zone_hour_sk,
    f.lag_24h,
    d24.trips as trips_24h_earlier,
    f.lag_168h,
    d168.trips as trips_168h_earlier
from {{ ref('mart_demand_features') }} as f
left join {{ ref('fct_zone_hour_demand') }} as d24
    on d24.pickup_zone_id = f.pickup_zone_id
    and d24.pickup_hour_at = f.pickup_hour_at - interval 24 hour
left join {{ ref('fct_zone_hour_demand') }} as d168
    on d168.pickup_zone_id = f.pickup_zone_id
    and d168.pickup_hour_at = f.pickup_hour_at - interval 168 hour
where f.lag_24h is distinct from d24.trips
    or f.lag_168h is distinct from d168.trips
