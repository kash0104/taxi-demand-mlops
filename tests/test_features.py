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
