-- Stray-dated trips must never create hours or months that haven't arrived.
select month, pickup_hour_at
from {{ ref('fct_zone_hour_demand') }}
where month not in (select distinct source_month from {{ ref('stg_tlc__yellow_trips') }})
    or strftime(pickup_hour_at, '%Y-%m') <> month
