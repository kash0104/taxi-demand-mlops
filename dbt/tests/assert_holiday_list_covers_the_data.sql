-- is_holiday would silently be false for a whole year if the seed doesn't list that year's holidays
-- (e.g. a forecast for 1 January 2026 treated as an ordinary Thursday). Every year in the data needs some.
select distinct year(pickup_hour_at) as year_without_holidays
from {{ ref('mart_demand_features') }}
where year(pickup_hour_at) not in (select distinct year(holiday_date) from {{ ref('us_federal_holidays') }})
