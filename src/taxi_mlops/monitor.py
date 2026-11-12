import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset
from mlflow.tracking import MlflowClient

from taxi_mlops.config import (
    DRIFT_COLUMNS,
    DRIFT_METHOD,
    DRIFT_SHARE,
    DRIFT_THRESHOLD,
    MAX_WAPE_INCREASE,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    MONITORING_EXPERIMENT,
    REPLAY_START,
    TARGET,
    WAREHOUSE_PATH,
)
from taxi_mlops.features import available_months, load_features
from taxi_mlops.metrics import wape
from taxi_mlops.months import add_months, month_range
from taxi_mlops.promote import current_champion, score
from taxi_mlops.train import SERVER_COMMAND, server_is_up


@dataclass(frozen=True)
class Drift:
    scores: dict[str, float]  # column -> Wasserstein distance (normed) from the same month a year earlier
    threshold: float

    @property
    def drifted(self) -> list[str]:
        return [column for column, score in self.scores.items() if score >= self.threshold]

    @property
    def share(self) -> float:
        return len(self.drifted) / len(self.scores)


@dataclass(frozen=True)
class RetrainDecision:
    retrain: bool
    reason: str


def measure_drift(current: pd.DataFrame, reference: pd.DataFrame,
                  threshold: float = DRIFT_THRESHOLD) -> tuple[Drift, Snapshot]:
    # Stated explicitly: left to choose, Evidently picks a p-value test for small samples.
    preset = DataDriftPreset(columns=DRIFT_COLUMNS, method=DRIFT_METHOD, threshold=threshold, drift_share=DRIFT_SHARE)
    definition = DataDefinition(numerical_columns=DRIFT_COLUMNS)
    snapshot = Report([preset]).run(
        Dataset.from_pandas(current[DRIFT_COLUMNS], data_definition=definition),
        Dataset.from_pandas(reference[DRIFT_COLUMNS], data_definition=definition),
    )
    values = {metric["config"]["column"]: metric["value"] for metric in snapshot.dict()["metrics"]
              if metric["config"]["type"].endswith("ValueDrift")}
    return Drift({column: float(values[column]) for column in DRIFT_COLUMNS}, threshold), snapshot


def decide(
    drift: Drift,
    champion_version: str | None,
    champion_wape: float | None = None,
    champion_exam_wape: float | None = None,
    champion_saw_month: bool = False,
    force: bool = False,
    max_wape_increase: float = MAX_WAPE_INCREASE,
    drift_share: float = DRIFT_SHARE,
) -> RetrainDecision:
    """The retrain rule. Unlike promotion, every check runs, and every trigger that fires is named."""
    triggers, notes = [], []
    if champion_version is None:
        triggers.append("there is no champion yet")
    elif champion_saw_month:
        # Scoring a model on a month it trained on would flatter it (this happens when an old month is re-run).
        notes.append(f"performance check skipped: champion version {champion_version} trained on this month")
    else:
        change = champion_wape / champion_exam_wape - 1
        if champion_wape > champion_exam_wape * (1 + max_wape_increase):
            triggers.append(f"the champion's error rose {change:.0%} ({champion_exam_wape:.5f} when it was tested, "
                            f"{champion_wape:.5f} now), more than the {max_wape_increase:.0%} limit")
        else:
            notes.append(f"the champion's error moved {change:+.0%} ({champion_exam_wape:.5f} when it was tested, "
                         f"{champion_wape:.5f} now), within the {max_wape_increase:.0%} limit")

    drifted = f"{len(drift.drifted)} of {len(drift.scores)} demand columns drifted"
    if drift.share >= drift_share:
        triggers.append(f"{drifted} from the same month last year ({', '.join(drift.drifted)})")
    else:
        notes.append(f"{drifted} (dataset drift needs {drift_share:.0%})")
    if force:
        triggers.append("a retrain was forced by the operator")
    return RetrainDecision(True, "; ".join(triggers)) if triggers else RetrainDecision(False, "; ".join(notes))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check the champion and the new month's data, then decide whether to retrain.")
    parser.add_argument("--month", help="month to check, YYYY-MM (default: latest in the warehouse)")
    parser.add_argument("--drift-threshold", type=float, default=DRIFT_THRESHOLD,
                        help="Wasserstein distance (normed) at which a column counts as drifted")
    parser.add_argument("--max-wape-increase", type=float, default=MAX_WAPE_INCREASE,
                        help="retrain when the champion's error is this much worse than when it was tested (0.10 = 10%%)")
    parser.add_argument("--force-retrain", action="store_true", help="retrain whatever the checks say")
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE_PATH)
    parser.add_argument("--tracking-uri", default=MLFLOW_TRACKING_URI)
    return parser


def main(argv: list[str] | None = None) -> RetrainDecision:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tracking_uri.startswith("http") and not server_is_up(args.tracking_uri):
        parser.exit(1, f"error: no MLflow server at {args.tracking_uri}. Start one in another terminal:\n  {SERVER_COMMAND}\n")
    try:
        available = available_months(args.warehouse)
        if not available:
            raise ValueError(f"{args.warehouse} has no months with trips yet. Build it: cd dbt && uv run dbt build")
        month = args.month or available[-1]
        reference_month = add_months(month, -12)
        if month not in available:
            raise ValueError(f"{month} is not in the warehouse (available: {available[0]} to {available[-1]})")
        if reference_month not in available:
            raise ValueError(f"drift compares {month} with the same month a year earlier, but {reference_month} "
                             "is not in the warehouse")
        current = load_features([month], args.warehouse)
        reference = load_features([reference_month], args.warehouse)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        parser.exit(1, f"error: {e}\n")

    drift, report = measure_drift(current, reference, args.drift_threshold)
    mlflow.set_tracking_uri(args.tracking_uri)
    champion = current_champion(MlflowClient(args.tracking_uri))
    champion_saw_month = champion is not None and champion.tags["train_end"] >= month
    champion_wape = champion_exam_wape = None
    if champion and not champion_saw_month:
        try:
            champion_wape = score(f"models:/{MODEL_NAME}/{champion.version}", month, args.warehouse, args.tracking_uri)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            parser.exit(1, f"error: couldn't score champion version {champion.version} on {month}: {e}\n")
        champion_exam_wape = float(champion.tags["holdout_wape"])
    decision = decide(
        drift,
        champion_version=str(champion.version) if champion else None,
        champion_wape=champion_wape,
        champion_exam_wape=champion_exam_wape,
        champion_saw_month=champion_saw_month,
        force=args.force_retrain,
        max_wape_increase=args.max_wape_increase,
    )

    metrics = {"baseline_wape": wape(current[TARGET], current["lag_168h"]), "drift_share": drift.share}
    metrics |= {f"drift_{column}": value for column, value in drift.scores.items()}
    if champion_wape is not None:
        metrics |= {"champion_wape": champion_wape, "champion_exam_wape": champion_exam_wape,
                    "champion_wape_change": champion_wape / champion_exam_wape - 1}
    mlflow.set_experiment(MONITORING_EXPERIMENT)
    with mlflow.start_run(run_name=f"monitor {month}"):
        mlflow.log_params({
            "month": month,
            "reference_month": reference_month,
            "champion_version": str(champion.version) if champion else "none",
            "drift_method": DRIFT_METHOD,
            "drift_threshold": args.drift_threshold,
            "drift_share_needed": DRIFT_SHARE,
            "max_wape_increase": args.max_wape_increase,
            "force_retrain": args.force_retrain,
        })
        # One step per month, so MLflow's charts line the months up in order.
        mlflow.log_metrics(metrics, step=len(month_range(REPLAY_START, month)) - 1)
        mlflow.set_tags({
            "decision": "retrain" if decision.retrain else "skip",
            "reason": decision.reason,
            # Airflow puts its run ID in every task's environment; anything else was run by hand.
            "triggered_by": os.environ.get("AIRFLOW_CTX_DAG_RUN_ID", "by hand"),
        })
        mlflow.log_text(report.get_html_str(as_iframe=False), "drift_report.html")

    print(f"Monitoring {month} against {reference_month}, "
          + (f"champion version {champion.version}" if champion else "no champion yet"))
    if champion_wape is not None:
        print(f"  champion error {champion_wape:.5f}, was {champion_exam_wape:.5f} when it was tested "
              f"({metrics['champion_wape_change']:+.1%}; retrain above +{args.max_wape_increase:.0%})")
    print(f"  baseline error {metrics['baseline_wape']:.5f}")
    print("  drift: " + ", ".join(f"{column} {value:.3f}" for column, value in drift.scores.items())
          + f" (a column drifts at {args.drift_threshold})")
    print(f"  decision: {'RETRAIN' if decision.retrain else 'SKIP'} — {decision.reason}")
    return decision


def cli() -> None:
    # The decision goes last on its own line: Airflow hands this task's last printed line to the branch that
    # chooses between retraining and going straight to the API reload.
    print("retrain" if main().retrain else "skip")


if __name__ == "__main__":
    cli()
