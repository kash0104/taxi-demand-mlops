from taxi_mlops.promote import Decision, decide


def test_first_model_that_beats_baseline_is_promoted():
    decision = decide(challenger_wape=0.217, baseline_wape=0.277)

    assert decision.promote
    assert "0.217" in decision.reason and "0.277" in decision.reason


def test_first_model_that_loses_to_baseline_is_rejected():
    decision = decide(challenger_wape=0.30, baseline_wape=0.277)

    assert not decision.promote
    assert "baseline" in decision.reason


def test_model_that_beats_champion_and_baseline_is_promoted():
    decision = decide(challenger_wape=0.210, baseline_wape=0.277, champion_wape=0.217, champion_version="1")

    assert decision.promote
    assert "0.210" in decision.reason and "0.217" in decision.reason and "version 1" in decision.reason


def test_model_worse_than_champion_is_rejected():
    decision = decide(challenger_wape=0.230, baseline_wape=0.277, champion_wape=0.217, champion_version="1")

    assert not decision.promote
    assert "champion" in decision.reason and "version 1" in decision.reason


def test_tie_keeps_the_champion():
    assert not decide(challenger_wape=0.217, baseline_wape=0.277, champion_wape=0.217, champion_version="1").promote


def test_beating_champion_is_not_enough_without_beating_baseline():
    decision = decide(challenger_wape=0.28, baseline_wape=0.277, champion_wape=0.29, champion_version="1")

    assert not decision.promote
    assert "baseline" in decision.reason


def test_uncommitted_code_is_never_promoted():
    decision = decide(challenger_wape=0.1, baseline_wape=0.277, git_dirty="true")

    assert not decision.promote
    assert "commit" in decision.reason


def test_unknown_code_version_is_never_promoted():
    assert not decide(challenger_wape=0.1, baseline_wape=0.277, git_dirty="unknown").promote


def test_decide_refuses_when_champion_saw_the_month():
    decision = decide(challenger_wape=0.1, baseline_wape=0.277, champion_wape=0.2, champion_version="3",
                      champion_saw_month=True, month="2024-03")

    assert not decision.promote
    assert "2024-03" in decision.reason


def test_decision_is_a_plain_value():
    assert decide(challenger_wape=0.2, baseline_wape=0.3) == Decision(True, decide(0.2, 0.3).reason)
