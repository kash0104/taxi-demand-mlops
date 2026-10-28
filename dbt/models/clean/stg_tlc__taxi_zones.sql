-- A table, not a view: a view would keep a relative path to the CSV and only work when queried from dbt/.
{{ config(materialized='table') }}

with source as (
    select * from {{ source('tlc', 'taxi_zones') }}
),

renamed as (
    select
        cast(LocationID as integer) as zone_id,
        Borough as borough,
        Zone as zone_name,
        service_zone
    from source
)

select * from renamed
