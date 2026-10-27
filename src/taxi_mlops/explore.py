import argparse
from pathlib import Path

import duckdb

from taxi_mlops.config import PEEK_DIR, RAW_DIR


def _quote(path: Path | str) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _trips(raw_dir: Path) -> str:
    glob = _quote(raw_dir / "yellow_tripdata_*.parquet")
    return f"read_parquet({glob}, union_by_name = true, filename = true)"


def _zones(path: Path) -> str:
    return f"read_csv({_quote(path)}, header = true)"


FILE_MONTH = r"regexp_extract(filename, 'yellow_tripdata_(\d{4}-\d{2})', 1)"


def trips_per_month(con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        select {FILE_MONTH} as file_month, count(*) as trips
        from {_trips(raw_dir)}
        group by file_month
        order by file_month
    """)


def stray_trips(con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        with trips as (
            select {FILE_MONTH} as file_month, tpep_pickup_datetime
            from {_trips(raw_dir)}
        )
        select
            file_month,
            count(*) filter (where strftime(tpep_pickup_datetime, '%Y-%m') <> file_month) as stray_trips
        from trips
        group by file_month
        order by file_month
    """)


def busiest_zones(
    con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR, limit: int = 10
) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        select z.LocationID as zone_id, z.Borough as borough, z.Zone as zone, count(*) as trips
        from {_trips(raw_dir)} as t
        join {_zones(raw_dir / "taxi_zone_lookup.csv")} as z on t.PULocationID = z.LocationID
        group by all
        order by trips desc
        limit {int(limit)}
    """)


def hourly_profile(con: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        with hourly as (
            select date_trunc('hour', tpep_pickup_datetime) as pickup_hour, count(*) as trips
            from {_trips(raw_dir)}
            where strftime(tpep_pickup_datetime, '%Y-%m') = {FILE_MONTH}
            group by pickup_hour
        )
        select
            hour(pickup_hour) as hour,
            round(avg(trips) filter (where dayofweek(pickup_hour) between 1 and 5), 1) as avg_trips_weekday,
            round(avg(trips) filter (where dayofweek(pickup_hour) in (0, 6)), 1) as avg_trips_weekend
        from hourly
        group by hour
        order by hour
    """)


def congestion_check(
    con: duckdb.DuckDBPyConnection, before: Path, after: Path, zones: Path
) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        with trips as (
            select 'before' as period, PULocationID from read_parquet({_quote(before)})
            union all
            select 'after' as period, PULocationID from read_parquet({_quote(after)})
        ),
        by_zone as (
            select
                z.service_zone,
                count(*) filter (where period = 'before') as trips_before,
                count(*) filter (where period = 'after') as trips_after
            from trips as t
            join {_zones(zones)} as z on t.PULocationID = z.LocationID
            group by z.service_zone
        )
        select
            service_zone,
            trips_before,
            trips_after,
            round(100.0 * (trips_after - trips_before) / trips_before, 1) as pct_change
        from by_zone
        order by service_zone
    """)


def cbd_fee_share(con: duckdb.DuckDBPyConnection, after: Path) -> duckdb.DuckDBPyRelation:
    return con.sql(f"""
        select round(avg(case when cbd_congestion_fee > 0 then 1.0 else 0.0 end), 3) as share_paying_cbd_fee
        from read_parquet({_quote(after)})
    """)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explore the downloaded taxi data.")
    parser.add_argument(
        "--congestion", action="store_true", help="compare Jan 2024 (raw) with Jan 2025 (peek)"
    )
    args = parser.parse_args(argv)
    con = duckdb.connect()

    if args.congestion:
        before = RAW_DIR / "yellow_tripdata_2024-01.parquet"
        after = PEEK_DIR / "yellow_tripdata_2025-01.parquet"
        print("Pickups by service zone, Jan 2024 vs Jan 2025")
        congestion_check(con, before, after, RAW_DIR / "taxi_zone_lookup.csv").show()
        print("Share of Jan 2025 trips that paid the CBD congestion fee")
        cbd_fee_share(con, after).show()
        return

    print("Trips per file")
    trips_per_month(con).show(max_rows=50)
    print("Trips whose pickup time is outside the file's month")
    stray_trips(con).show(max_rows=50)
    print("Busiest pickup zones")
    busiest_zones(con).show()
    print("Average city-wide trips per clock hour")
    hourly_profile(con).show(max_rows=24)


if __name__ == "__main__":
    main()
