import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.entities.model_registry import ModelVersion
from mlflow.entities import Run
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from taxi_mlops.config import (
    EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    PROMOTION_EXPERIMENT,
    TARGET,
    WAREHOUSE_PATH,
)
from taxi_mlops.features import load_features
from taxi_mlops.metrics import wape
from taxi_mlops.train import SERVER_COMMAND, server_is_up


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str


def decide(
    challenger_wape: float,
    baseline_wape: float,
    champion_wape: float | None = None,
    champion_version: str | None = None,
    git_dirty: str = "false",
    champion_saw_month: bool = False,
    month: str = "",
) -> Decision:
    """The promotion rule. Checks run in order; the first one that fails rejects the challenger."""
    if git_dirty != "false":
        return Decision(False, f"the code that trained it wasn't committed (git_dirty={git_dirty}), "
                               "so nobody could say exactly which code built it")
    if champion_saw_month:
        return Decision(False, f"the champion (version {champion_version}) was trained on {month}, "
                               f"so comparing them on {month} wouldn't be fair")
    if challenger_wape >= baseline_wape:
        return Decision(False, f"its error ({challenger_wape:.5f}) doesn't beat the baseline's ({baseline_wape:.5f})")
    if champion_wape is None:
        return Decision(True, f"first model, and it beats the baseline ({challenger_wape:.5f} vs {baseline_wape:.5f})")
    if challenger_wape < champion_wape:
        return Decision(True, f"beats the champion (version {champion_version}): {challenger_wape:.5f} vs "
                              f"{champion_wape:.5f}, and the baseline's {baseline_wape:.5f}")
    return Decision(False, f"not better than the champion (version {champion_version}): "
                           f"{challenger_wape:.5f} vs {champion_wape:.5f}")


def score(model_uri: str, month: str, warehouse: Path = WAREHOUSE_PATH, tracking_uri: str = MLFLOW_TRACKING_URI) -> float:
    """WAPE of any logged or registered model on one month — so two models can sit the same exam."""
    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.pyfunc.load_model(model_uri)
    columns = model.metadata.get_input_schema().input_names()  # a model may have been trained on fewer features
    rows = load_features([month], Path(warehouse))
    return wape(rows[TARGET], model.predict(rows[columns]))


def latest_model_run(client: MlflowClient) -> Run:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs(
        [experiment.experiment_id],
        "params.model = 'hgb' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    ) if experiment else []
    if not runs:
        raise LookupError("no trained model runs yet. Train one first: uv run python -m taxi_mlops.train")
    return runs[0]


def register(client: MlflowClient, run: Run) -> ModelVersion:
    """Register the run's model as a new version — or return the version it already has."""
    existing = client.search_model_versions(f"name='{MODEL_NAME}' and run_id='{run.info.run_id}'")
    if existing:
        return existing[0]
    tags = {key: run.data.params[key] for key in ("holdout_month", "train_start", "train_end")}
    tags |= {key: str(run.data.metrics[key]) for key in ("holdout_wape", "baseline_holdout_wape")}
    tags |= {key: run.data.tags[key] for key in ("git_commit", "git_dirty")}
    return mlflow.register_model(run.data.tags["model_uri"], MODEL_NAME, tags=tags)


def current_champion(client: MlflowClient) -> ModelVersion | None:
    try:
        return client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException as e:
        # Only "not found" means there is no champion yet. Any other failure must not be mistaken for it:
        # that would retrain, or promote, without comparing against the real champion.
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def record(client: MlflowClient, version: ModelVersion, tags: dict[str, str]) -> None:
    """The first verdict on a version is permanent. If the same version is evaluated again later
    (say, against a newer champion), that result goes under latest_* keys instead of rewriting it."""
    tags = {**tags, "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if "decision" in version.tags:
        tags = {f"latest_{key}": value for key, value in tags.items()}
    for key, value in tags.items():
        client.set_model_version_tag(MODEL_NAME, version.version, key, value)


def log_decision(action: str, version: str, champion_before: str | None, champion_after: str | None, reason: str,
                 month: str = "", metrics: dict[str, float] | None = None) -> None:
    """One run per decision in its own experiment. Version tags only show each version's latest state;
    this log is the full, never-overwritten history of who was champion when, and why."""
    mlflow.set_experiment(PROMOTION_EXPERIMENT)
    with mlflow.start_run(run_name=f"{action}: version {version}"):
        mlflow.log_params({
            "action": action,
            "version": version,
            "champion_before": champion_before or "none",
            "champion_after": champion_after or "none",
            "exam_month": month or "-",
        })
        mlflow.set_tag("reason", reason)
        if metrics:
            mlflow.log_metrics(metrics)


def rollback(client: MlflowClient, version: str, parser: argparse.ArgumentParser) -> Decision:
    try:
        client.get_model_version(MODEL_NAME, version)
    except MlflowException:
        parser.exit(1, f"error: {MODEL_NAME} has no version {version}; the champion is unchanged\n")
    previous = current_champion(client)
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    reason = f"manually made champion, replacing version {previous.version}" if previous else "manually made champion"
    # Separate keys, so the version keeps the verdict from when it was evaluated.
    client.set_model_version_tag(MODEL_NAME, version, "manual_reason", reason)
    client.set_model_version_tag(MODEL_NAME, version, "manual_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    log_decision("manual rollback", version, str(previous.version) if previous else None, version, reason)
    print(f"Champion is now version {version} ({reason}) -> models:/{MODEL_NAME}@champion")
    return Decision(True, reason)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Register a trained model and promote it to champion if it wins.")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--run-id", help="training run to consider (default: the latest trained model)")
    which.add_argument("--rollback-to", metavar="VERSION", help="make an existing version the champion again")
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE_PATH)
    parser.add_argument("--tracking-uri", default=MLFLOW_TRACKING_URI)
    return parser


def main(argv: list[str] | None = None) -> Decision:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tracking_uri.startswith("http") and not server_is_up(args.tracking_uri):
        parser.exit(1, f"error: no MLflow server at {args.tracking_uri}. Start one in another terminal:\n  {SERVER_COMMAND}\n")
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(args.tracking_uri)
    if args.rollback_to:
        return rollback(client, args.rollback_to, parser)

    try:
        run = client.get_run(args.run_id) if args.run_id else latest_model_run(client)
    except MlflowException:
        parser.exit(1, f"error: no training run with ID {args.run_id}\n")
    except LookupError as e:
        parser.exit(1, f"error: {e}\n")
    if "model_uri" not in run.data.tags:
        parser.exit(1, f"error: run {run.info.run_id} ({run.info.run_name}) has no model to register. Baseline runs "
                       "don't train one, and runs from before Chapter 4 weren't tagged with their model. "
                       "Train a fresh one: uv run python -m taxi_mlops.train\n")

    version = register(client, run)
    client.set_registered_model_alias(MODEL_NAME, "challenger", version.version)
    champion = current_champion(client)
    month = run.data.params["holdout_month"]
    challenger_wape = run.data.metrics["holdout_wape"]
    baseline_wape = run.data.metrics["baseline_holdout_wape"]
    print(f"Run {run.info.run_id[:8]} ({run.info.run_name}) is {MODEL_NAME} version {version.version} (@challenger)")

    if champion and champion.version == version.version:
        decision = Decision(False, f"version {version.version} is already the champion")
        print(f"Nothing to do: {decision.reason}")
        return decision

    # Both models sit the same exam: the champion is re-scored on the challenger's holdout month.
    try:
        champion_wape = score(f"models:/{MODEL_NAME}/{champion.version}", month, args.warehouse, args.tracking_uri) if champion else None
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        parser.exit(1, f"error: couldn't re-test champion version {champion.version} on {month}: {e}\nNothing was promoted.\n")
    decision = decide(
        challenger_wape=challenger_wape,
        baseline_wape=baseline_wape,
        champion_wape=champion_wape,
        champion_version=str(champion.version) if champion else None,
        git_dirty=run.data.tags.get("git_dirty", "unknown"),
        champion_saw_month=champion is not None and champion.tags.get("train_end", "") >= month,
        month=month,
    )
    tags = {"decision": "promoted" if decision.promote else "rejected", "reason": decision.reason, "compared_on_month": month}
    if champion:
        tags |= {"compared_with_version": str(champion.version), "champion_wape_on_month": f"{champion_wape:.5f}"}
    record(client, version, tags)
    if decision.promote:
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    champion_before = str(champion.version) if champion else None
    metrics = {"challenger_wape": challenger_wape, "baseline_wape": baseline_wape}
    if champion:
        metrics["champion_wape"] = champion_wape
    log_decision(tags["decision"], str(version.version), champion_before,
                 str(version.version) if decision.promote else champion_before, decision.reason, month, metrics)

    champion_text = f"version {champion.version} scored {champion_wape:.5f}" if champion else "none yet"
    print(f"  exam month {month}: challenger {challenger_wape:.5f} | champion {champion_text} | baseline {baseline_wape:.5f}")
    print(f"  decision: {'PROMOTED' if decision.promote else 'REJECTED'} — {decision.reason}")
    now = version.version if decision.promote else (champion.version if champion else None)
    print(f"  champion is now: {f'version {now} -> models:/{MODEL_NAME}@champion' if now else 'none'}")
    return decision


if __name__ == "__main__":
    main()
