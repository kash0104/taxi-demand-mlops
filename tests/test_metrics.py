import pytest

from taxi_mlops.metrics import evaluate, mae, rmse, wape


def test_wape_is_total_error_over_total_actual():
    assert wape([10, 0, 10], [8, 1, 12]) == 0.25


def test_wape_undefined_when_nothing_happened():
    with pytest.raises(ValueError, match="zero"):
        wape([0, 0], [1, 1])


def test_mae():
    assert mae([1, 3], [2, 5]) == 1.5


def test_rmse():
    assert rmse([0, 0], [3, 4]) == pytest.approx(3.5355, rel=1e-4)


def test_evaluate_returns_all_three():
    assert set(evaluate([10, 0, 10], [8, 1, 12])) == {"wape", "mae", "rmse"}
