{{ config(materialized='table') }}

with source as (
    select distinct * from {{ source('tlc', 'yellow_trips') }}
),

renamed as (
    select
        md5(cast(source as varchar)) as trip_sk,
        regexp_extract(filename, 'yellow_tripdata_(\d{4}-\d{2})', 1) as source_month,
        cast(tpep_pickup_datetime as timestamp) as pickup_at,
        cast(tpep_dropoff_datetime as timestamp) as dropoff_at,
        cast(PULocationID as integer) as pickup_zone_id,
        cast(DOLocationID as integer) as dropoff_zone_id,
        cast(passenger_count as integer) as passenger_count,
        cast(trip_distance as double) as trip_distance_miles,
        cast(fare_amount as double) as fare_amount,
        cast(total_amount as double) as total_amount
    from source
)

select * from renamed
