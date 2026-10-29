import duckdb
import pytest

from taxi_mlops.config import FEATURES
from taxi_mlops.features import available_months, load_features, training_window
from taxi_mlops.months import month_range


def test_available_months_sorted(synthetic_warehouse):
    assert available_months(synthetic_warehouse) == month_range("2023-01", "2024-01")


def test_training_window_is_strictly_before_holdout(synthetic_warehouse):
    window = training_window("2024-01", available_months(synthetic_warehouse))

    assert window == month_range("2023-01", "2023-12")
    assert all(month < "2024-01" for month in window)


def test_holdout_not_in_warehouse_is_named():
    with pytest.raises(ValueError, match="2024-02"):
        training_window("2024-02", month_range("2023-01", "2024-01"))


def test_missing_training_month_is_named():
    with pytest.raises(ValueError, match="2023-01"):
        training_window("2024-01", month_range("2023-07", "2024-01"))


def test_load_features_returns_only_requested_months_with_complete_features(synthetic_warehouse):
    df = load_features(["2024-01"], synthetic_warehouse)

    assert set(df["month"]) == {"2024-01"}
    assert len(df) == 3 * 744
    assert df[FEATURES].notna().all().all()


def test_first_week_without_full_history_is_excluded(synthetic_warehouse):
    assert len(load_features(["2023-01"], synthetic_warehouse)) == 3 * (744 - 191)


def test_load_features_closes_the_warehouse(synthetic_warehouse):
    load_features(["2024-01"], synthetic_warehouse)

    duckdb.connect(str(synthetic_warehouse)).close()


def test_missing_warehouse_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="dbt build"):
        load_features(["2024-01"], tmp_path / "nope.duckdb")


def test_integer_features_are_64_bit_like_plain_python_ints(synthetic_warehouse):
    df = load_features(["2024-01"], synthetic_warehouse)

    assert {str(df[c].dtype) for c in ["pickup_zone_id", "lag_24h", "lag_168h", "hour_of_day", "trips"]} == {"int64"}


def test_non_duckdb_file_keeps_the_real_error(tmp_path):
    not_a_db = tmp_path / "warehouse.duckdb"
    not_a_db.write_text("this is not a database")

    with pytest.raises(RuntimeError) as excinfo:
        load_features(["2024-01"], not_a_db)

    assert "duckdb" in str(excinfo.value).lower() or "database" in str(excinfo.value).lower()
    assert "not a valid" in str(excinfo.value).lower() or "header" in str(excinfo.value).lower() or "magic" in str(excinfo.value).lower()


def test_warehouse_without_the_mart_says_run_dbt(tmp_path):
    empty = tmp_path / "warehouse.duckdb"
    duckdb.connect(str(empty)).close()

    with pytest.raises(RuntimeError, match="dbt build"):
        available_months(empty)


def test_warehouse_locked_by_another_process_is_explained(synthetic_warehouse):
    import subprocess
    import sys
    import time

    holder = subprocess.Popen(
        [sys.executable, "-c", f"import duckdb, time; c = duckdb.connect(r'{synthetic_warehouse}'); time.sleep(10)"]
    )
    try:
        time.sleep(2)
        with pytest.raises(RuntimeError, match="another process"):
            load_features(["2024-01"], synthetic_warehouse)
    finally:
        holder.kill()
        holder.wait()


def test_forecast_rows_are_never_training_rows(synthetic_warehouse):
    # The mart's last 24 hours per zone are future hours waiting to be forecast (trips is null).
    assert "2024-02" not in available_months(synthetic_warehouse)
    assert len(load_features(["2024-02"], synthetic_warehouse)) == 0
