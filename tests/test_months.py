import datetime

import pytest

from taxi_mlops.months import add_months, month_range, parse_month


def test_parse_month():
    assert parse_month("2024-03") == datetime.date(2024, 3, 1)


@pytest.mark.parametrize("bad", ["2024-13", "2024-00", "2024-1", "24-01", "2024/01", ""])
def test_parse_month_rejects_bad_input(bad):
    with pytest.raises(ValueError, match="YYYY-MM"):
        parse_month(bad)


def test_month_range_crosses_year():
    assert month_range("2023-11", "2024-02") == ["2023-11", "2023-12", "2024-01", "2024-02"]


def test_month_range_single():
    assert month_range("2024-01", "2024-01") == ["2024-01"]


def test_month_range_rejects_reversed():
    with pytest.raises(ValueError):
        month_range("2024-02", "2024-01")


def test_add_months_crosses_year_forwards():
    assert add_months("2023-11", 2) == "2024-01"


def test_add_months_backwards():
    assert add_months("2024-01", -12) == "2023-01"
