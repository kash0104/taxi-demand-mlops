-- Every arrived month must have exactly one row per zone (263) per hour.
-- Lags are computed by row position, so a missing row would silently shift them.
with per_month as (
    select
        month,
        count(*) as rows_found,
        263 * datediff('hour', strptime(month, '%Y-%m'), strptime(month, '%Y-%m') + interval 1 month) as rows_expected
    from {{ ref('fct_zone_hour_demand') }}
    group by month
)

select * from per_month where rows_found <> rows_expected
