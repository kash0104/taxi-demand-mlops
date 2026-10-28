import duckdb
import pytest

from taxi_mlops.config import WAREHOUSE_PATH

pytestmark = pytest.mark.skipif(not WAREHOUSE_PATH.exists(), reason="run `cd dbt && uv run dbt build` first")


@pytest.mark.parametrize(
    "relation",
    [
        "clean.stg_tlc__taxi_zones",
        "clean.stg_tlc__yellow_trips",
        "prod.fct_zone_hour_demand",
        "prod.mart_demand_features",
    ],
)
def test_warehouse_tables_readable_from_any_folder(relation, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        assert con.sql(f"select count(*) from {relation}").fetchall()[0][0] > 0
    finally:
        con.close()
