import duckdb
import pytest

from taxi_mlops import explore

ZONES_CSV = """LocationID,Borough,Zone,service_zone
1,EWR,Newark Airport,EWR
2,Queens,Jamaica Bay,Boro Zone
3,Manhattan,Midtown Center,Yellow Zone
"""


@pytest.fixture
def con():
    return duckdb.connect()


@pytest.fixture
def raw_dir(tmp_path, con):
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            (TIMESTAMP '2024-01-05 08:00', 1),
            (TIMESTAMP '2024-01-05 08:30', 1),
            (TIMESTAMP '2024-01-06 22:10', 3),
            (TIMESTAMP '2023-12-31 23:50', 2)
        ) t(tpep_pickup_datetime, PULocationID))
        TO '{tmp_path}/yellow_tripdata_2024-01.parquet'
    """)
    (tmp_path / "taxi_zone_lookup.csv").write_text(ZONES_CSV)
    return tmp_path


@pytest.fixture
def before_after(tmp_path, con):
    before = tmp_path / "before.parquet"
    after = tmp_path / "after.parquet"
    zones = tmp_path / "zones.csv"
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            (TIMESTAMP '2024-01-10 09:00', 3), (TIMESTAMP '2024-01-10 09:00', 3),
            (TIMESTAMP '2024-01-10 09:00', 3), (TIMESTAMP '2024-01-10 09:00', 3),
            (TIMESTAMP '2024-01-10 09:00', 2)
        ) t(tpep_pickup_datetime, PULocationID)) TO '{before}'
    """)
    con.execute(f"""
        COPY (SELECT * FROM (VALUES
            (TIMESTAMP '2025-01-10 09:00', 3, 1.5), (TIMESTAMP '2025-01-10 09:00', 3, 1.5),
            (TIMESTAMP '2025-01-10 09:00', 3, 0.0), (TIMESTAMP '2025-01-10 09:00', 2, 0.0)
        ) t(tpep_pickup_datetime, PULocationID, cbd_congestion_fee)) TO '{after}'
    """)
    zones.write_text(ZONES_CSV)
    return before, after, zones


def test_trips_per_month_counts_by_file(con, raw_dir):
    assert explore.trips_per_month(con, raw_dir).fetchall() == [("2024-01", 4)]


def test_stray_trips_found(con, raw_dir):
    assert explore.stray_trips(con, raw_dir).fetchall() == [("2024-01", 1)]


def test_busiest_zones(con, raw_dir):
    assert explore.busiest_zones(con, raw_dir, limit=1).fetchall() == [(1, "EWR", "Newark Airport", 2)]


def test_hourly_profile_splits_weekday_and_weekend_and_ignores_strays(con, raw_dir):
    # 2024-01-05 is a Friday, 2024-01-06 a Saturday; the 2023-12-31 stray trip must not appear.
    assert explore.hourly_profile(con, raw_dir).fetchall() == [(8, 2.0, None), (22, None, 1.0)]


def test_congestion_check_pct_change_across_schemas(con, before_after):
    before, after, zones = before_after  # only "after" has cbd_congestion_fee
    assert explore.congestion_check(con, before, after, zones).fetchall() == [
        ("Boro Zone", 1, 1, 0.0),
        ("Yellow Zone", 4, 3, -25.0),
    ]


def test_cbd_fee_share(con, before_after):
    _, after, _ = before_after
    assert explore.cbd_fee_share(con, after).fetchall() == [(0.5,)]
