from taxi_mlops.config import DRIFT_COLUMNS
from taxi_mlops.features import load_features
from taxi_mlops.monitor import Drift, decide, measure_drift

calm = Drift({column: 0.01 for column in DRIFT_COLUMNS}, threshold=0.05)


def test_drifted_columns_include_the_threshold():
    drift = Drift({"a": 0.05, "b": 0.049}, threshold=0.05)

    assert drift.drifted == ["a"]
    assert drift.share == 0.5


def test_no_champion_means_retrain():
    decision = decide(calm, champion_version=None)

    assert decision.retrain
    assert "no champion" in decision.reason


def test_error_rise_above_limit_triggers_retrain():
    decision = decide(calm, champion_version="11", champion_wape=0.21, champion_exam_wape=0.186)

    assert decision.retrain
    assert "0.18600" in decision.reason and "0.21000" in decision.reason and "10%" in decision.reason


def test_error_rise_within_limit_and_no_drift_skips():
    decision = decide(calm, champion_version="11", champion_wape=0.19, champion_exam_wape=0.186)

    assert not decision.retrain
    assert "within" in decision.reason


def test_rise_exactly_at_the_limit_does_not_retrain():
    decision = decide(calm, champion_version="11", champion_wape=0.625, champion_exam_wape=0.5, max_wape_increase=0.25)

    assert not decision.retrain


def test_half_the_columns_drifting_triggers_retrain():
    drift = Drift({**calm.scores, "trips": 0.06, "lag_24h": 0.055}, threshold=0.05)

    decision = decide(drift, champion_version="11", champion_wape=0.186, champion_exam_wape=0.186)

    assert decision.retrain
    assert "2 of 4" in decision.reason and "trips" in decision.reason and "lag_24h" in decision.reason


def test_one_drifted_column_is_not_dataset_drift():
    drift = Drift({**calm.scores, "trips": 0.06}, threshold=0.05)

    assert not decide(drift, champion_version="11", champion_wape=0.186, champion_exam_wape=0.186).retrain


def test_every_trigger_that_fires_is_reported():
    drift = Drift({**calm.scores, "trips": 0.06, "lag_24h": 0.055}, threshold=0.05)

    decision = decide(drift, champion_version="11", champion_wape=0.25, champion_exam_wape=0.186)

    assert decision.retrain
    assert "rose" in decision.reason and "drifted" in decision.reason


def test_force_retrains_and_says_so():
    decision = decide(calm, champion_version="11", champion_wape=0.186, champion_exam_wape=0.186, force=True)

    assert decision.retrain
    assert "forced" in decision.reason


def test_champion_that_trained_on_the_month_skips_the_performance_check():
    decision = decide(calm, champion_version="11", champion_saw_month=True)

    assert not decision.retrain
    assert "trained on" in decision.reason


def test_identical_months_show_no_drift(synthetic_warehouse):
    reference = load_features(["2023-01"], synthetic_warehouse)

    drift, _ = measure_drift(reference.copy(), reference)

    assert all(score < 0.001 for score in drift.scores.values())
    assert drift.share == 0


def test_doubled_demand_drifts_in_every_demand_column(synthetic_warehouse):
    reference = load_features(["2023-01"], synthetic_warehouse)
    current = load_features(["2024-01"], synthetic_warehouse)
    current[DRIFT_COLUMNS] = current[DRIFT_COLUMNS] * 2

    drift, snapshot = measure_drift(current, reference)

    assert drift.share == 1.0
    evidently_count = next(m["value"]["count"] for m in snapshot.dict()["metrics"]
                           if m["metric_name"].startswith("DriftedColumnsCount"))
    assert evidently_count == len(drift.drifted)


def test_only_demand_columns_are_checked(synthetic_warehouse):
    months = load_features(["2023-01"], synthetic_warehouse)

    drift, _ = measure_drift(months, months)

    assert list(drift.scores) == DRIFT_COLUMNS
