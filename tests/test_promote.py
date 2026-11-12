import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR
from mlflow.tracking import MlflowClient

from taxi_mlops import promote, train
from taxi_mlops.config import FEATURES, MODEL_NAME, PROMOTION_EXPERIMENT
from taxi_mlops.features import load_features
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


def test_reason_shows_a_narrow_win_rather_than_an_apparent_tie():
    # June 2024 replay: version 11 beat version 10 by 0.00007, which 3 decimals printed as "0.186 vs 0.186".
    decision = decide(challenger_wape=0.18636, baseline_wape=0.23864, champion_wape=0.18643, champion_version="10")

    assert decision.promote
    assert "0.18636" in decision.reason and "0.18643" in decision.reason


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


# --- registry integration: SQLite tracking store, synthetic warehouse, clean git ---------------------
# On the synthetic data: baseline WAPE 0.060, 30 trees 0.058, 100 trees 0.048, 1 tree 0.738.


def train_run(env, *args):
    return train.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"], "--max-iter", "30", *args])


def promote_run(env, *args):
    return promote.main(["--warehouse", env["warehouse"], "--tracking-uri", env["uri"], *args])


def champion_version(env):
    return str(MlflowClient(env["uri"]).get_model_version_by_alias(MODEL_NAME, "champion").version)


def version_tags(env, version):
    return MlflowClient(env["uri"]).get_model_version(MODEL_NAME, version).tags


def test_first_model_becomes_champion(env):
    decision = promote_run(env, "--run-id", train_run(env))

    assert decision.promote
    assert champion_version(env) == "1"
    assert version_tags(env, "1")["decision"] == "promoted"
    assert version_tags(env, "1")["holdout_month"] == "2024-01"


def test_better_model_takes_over(env):
    promote_run(env, "--run-id", train_run(env))
    decision = promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))

    assert decision.promote
    assert champion_version(env) == "2"
    assert version_tags(env, "2")["compared_with_version"] == "1"


def test_worse_model_is_rejected_and_champion_kept(env):
    promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))
    decision = promote_run(env, "--run-id", train_run(env))

    assert not decision.promote
    assert champion_version(env) == "1"
    assert str(MlflowClient(env["uri"]).get_model_version_by_alias(MODEL_NAME, "challenger").version) == "2"
    tags = version_tags(env, "2")
    assert tags["decision"] == "rejected"
    assert "version 1" in tags["reason"]


def test_model_worse_than_baseline_never_becomes_champion(env):
    decision = promote_run(env, "--run-id", train_run(env, "--max-iter", "1"))

    assert not decision.promote
    assert "baseline" in decision.reason
    with pytest.raises(MlflowException):
        champion_version(env)


def test_promoting_same_run_twice_reuses_version(env):
    run_id = train_run(env)
    promote_run(env, "--run-id", run_id)
    promote_run(env, "--run-id", run_id)

    assert len(MlflowClient(env["uri"]).search_model_versions(f"run_id='{run_id}'")) == 1
    assert champion_version(env) == "1"


def test_default_candidate_is_latest_model_run(env):
    hgb = train_run(env)
    train_run(env, "--model", "baseline")

    promote_run(env)

    assert MlflowClient(env["uri"]).get_model_version(MODEL_NAME, "1").run_id == hgb


def test_baseline_run_cannot_be_promoted(env, capsys):
    run_id = train_run(env, "--model", "baseline")

    with pytest.raises(SystemExit):
        promote_run(env, "--run-id", run_id)

    assert "no model" in capsys.readouterr().err


def test_unknown_run_is_named(env, capsys):
    train_run(env)

    with pytest.raises(SystemExit):
        promote_run(env, "--run-id", "deadbeef")

    assert "deadbeef" in capsys.readouterr().err


def test_champion_that_trained_on_the_month_blocks_comparison(env):
    promote_run(env, "--run-id", train_run(env))
    MlflowClient(env["uri"]).set_model_version_tag(MODEL_NAME, "1", "train_end", "2024-01")

    decision = promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))

    assert not decision.promote
    assert "2024-01" in decision.reason


def test_score_matches_the_runs_own_metric(env):
    run = MlflowClient(env["uri"]).get_run(train_run(env))

    wape = promote.score(run.data.tags["model_uri"], "2024-01", env["warehouse"], env["uri"])

    assert wape == pytest.approx(run.data.metrics["holdout_wape"])


def test_score_uses_the_models_own_columns(env):
    run = MlflowClient(env["uri"]).get_run(train_run(env, "--drop-feature", "lag_168h"))

    wape = promote.score(run.data.tags["model_uri"], "2024-01", env["warehouse"], env["uri"])

    assert wape == pytest.approx(run.data.metrics["holdout_wape"])


def test_rollback_moves_champion_and_records_it(env):
    promote_run(env, "--run-id", train_run(env))
    promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))

    promote_run(env, "--rollback-to", "1")

    assert champion_version(env) == "1"
    assert "version 2" in version_tags(env, "1")["manual_reason"]


def test_rollback_keeps_each_versions_original_verdict(env):
    promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))
    promote_run(env, "--run-id", train_run(env))
    promote_run(env, "--rollback-to", "2")

    assert version_tags(env, "1")["decision"] == "promoted"
    assert version_tags(env, "2")["decision"] == "rejected"


def test_every_decision_is_kept_in_the_promotion_log(env):
    promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))
    promote_run(env, "--run-id", train_run(env))
    promote_run(env, "--rollback-to", "2")

    client = MlflowClient(env["uri"])
    log = client.search_runs([client.get_experiment_by_name(PROMOTION_EXPERIMENT).experiment_id],
                             order_by=["attributes.start_time ASC"])
    assert [r.data.params["action"] for r in log] == ["promoted", "rejected", "manual rollback"]
    assert [r.data.params["champion_after"] for r in log] == ["1", "1", "2"]
    assert all(r.data.tags["reason"] for r in log)


def test_rollback_to_missing_version_is_refused(env, capsys):
    promote_run(env, "--run-id", train_run(env))

    with pytest.raises(SystemExit):
        promote_run(env, "--rollback-to", "99")

    assert "99" in capsys.readouterr().err
    assert champion_version(env) == "1"


def test_no_champion_yet_is_none(env):
    assert promote.current_champion(MlflowClient(env["uri"])) is None


def test_registry_failure_is_not_mistaken_for_no_champion(env, monkeypatch):
    client = MlflowClient(env["uri"])

    def unavailable(*args, **kwargs):
        raise MlflowException("registry unavailable", error_code=INTERNAL_ERROR)

    monkeypatch.setattr(client, "get_model_version_by_alias", unavailable)

    with pytest.raises(MlflowException):
        promote.current_champion(client)


def test_champion_loads_by_alias(env):
    promote_run(env, "--run-id", train_run(env))

    mlflow.set_tracking_uri(env["uri"])
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    holdout = load_features(["2024-01"], promote.Path(env["warehouse"]))
    assert len(model.predict(holdout[FEATURES])) == len(holdout)


def test_reevaluating_a_version_keeps_its_first_verdict(env):
    first = train_run(env)
    promote_run(env, "--run-id", first)
    promote_run(env, "--run-id", train_run(env, "--max-iter", "100"))

    promote_run(env, "--run-id", first)

    tags = version_tags(env, "1")
    assert tags["decision"] == "promoted"
    assert tags["latest_decision"] == "rejected"
    assert "version 2" in tags["latest_reason"]


def test_failed_champion_retest_is_clear_and_promotes_nothing(env, capsys):
    promote_run(env, "--run-id", train_run(env))
    better = train_run(env, "--max-iter", "100")

    with pytest.raises(SystemExit):
        promote.main(["--warehouse", "/nonexistent/warehouse.duckdb", "--tracking-uri", env["uri"], "--run-id", better])

    err = capsys.readouterr().err
    assert "version 1" in err and "Nothing was promoted" in err
    assert champion_version(env) == "1"
