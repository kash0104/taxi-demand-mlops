import argparse
import hashlib
import subprocess
import time
from importlib.metadata import version as installed_version
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from taxi_mlops.config import (
    EXPERIMENT_NAME,
    FEATURES,
    MLFLOW_DIR,
    MLFLOW_TRACKING_URI,
    PROJECT_ROOT,
    TARGET,
    WAREHOUSE_PATH,
)
from taxi_mlops.features import available_months, load_features, training_window
from taxi_mlops.metrics import evaluate

# Shown when MLflow can't be reached. Docker first (Chapter 6 onwards); never both at once, because two
# servers on one mlflow.db fight over it.
SERVER_COMMAND = (
    "docker compose start mlflow   (or, without Docker: "
    f"uv run mlflow server --backend-store-uri sqlite:///{MLFLOW_DIR}/mlflow.db "
    f"--artifacts-destination {MLFLOW_DIR}/artifacts --host 127.0.0.1 --port 5050)"
)
SHOWCASE_ZONE = 132  # JFK — busiest zone, so its chart is easy to read

# The libraries a saved model needs to load and predict, stated rather than guessed. Guessing starts a
# separate Python process (slow) or copies the whole uv.lock (every project library, dbt included).
MODEL_REQUIREMENTS = [f"{name}=={installed_version(name)}" for name in ("scikit-learn", "skops", "numpy", "pandas")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a taxi-demand model and log the run to MLflow.")
    parser.add_argument("--model", choices=["hgb", "baseline"], default="hgb",
                        help="hgb = gradient-boosted trees; baseline = same hour last week")
    parser.add_argument("--holdout-month", help="month to evaluate on, YYYY-MM (default: latest in the warehouse)")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=300, help="number of trees")
    parser.add_argument("--max-leaf-nodes", type=int, default=63, help="maximum leaves per tree")
    parser.add_argument("--min-samples-leaf", type=int, default=50)
    parser.add_argument("--drop-feature", action="append", default=[], choices=FEATURES,
                        help="leave a feature out (repeatable)")
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE_PATH)
    parser.add_argument("--tracking-uri", default=MLFLOW_TRACKING_URI)
    return parser


def server_is_up(uri: str) -> bool:
    try:
        with urlopen(f"{uri.rstrip('/')}/health", timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


def git_state() -> dict[str, str]:
    # "unknown" rather than a guess: a wrong git_dirty=false would let code nobody can identify be promoted.
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
        status = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    except OSError:
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    if commit.returncode != 0 or status.returncode != 0:
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit.stdout.strip(), "git_dirty": str(bool(status.stdout.strip())).lower()}


def data_hash(df: pd.DataFrame) -> str:
    """Fingerprint of every row and value, so any change to the data gives a different hash."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()[:16]


def fit_model(train: pd.DataFrame, features: list[str], args: argparse.Namespace) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=args.learning_rate,
        max_iter=args.max_iter,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        early_stopping=False,  # otherwise sklearn quietly holds out a random 10% and may stop before max_iter
        random_state=42,
    )
    return model.fit(train[features], train[TARGET])


def feature_importance(model, holdout: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    sample = holdout.sample(n=min(50_000, len(holdout)), random_state=42)
    result = permutation_importance(
        model, sample[features], sample[TARGET], scoring="neg_mean_absolute_error", n_repeats=3, random_state=42
    )
    return (
        pd.DataFrame({"feature": features, "mae_increase_when_shuffled": result.importances_mean})
        .sort_values("mae_increase_when_shuffled", ascending=False)
        .reset_index(drop=True)
    )


def plot_zone(holdout: pd.DataFrame, predictions: np.ndarray, zone: int, title: str) -> plt.Figure:
    # One week (days 8-14) rather than the whole month: a month of hourly lines is unreadable.
    day = holdout["pickup_hour_at"].dt.day
    rows = ((holdout["pickup_zone_id"] == zone) & day.between(8, 14)).to_numpy()
    hours = holdout.loc[rows, "pickup_hour_at"]
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(hours, holdout.loc[rows, TARGET], color="#52514e", linewidth=1.2, label="actual")
    ax.plot(hours, predictions[rows], color="#2a78d6", linewidth=1.8, label="model")
    ax.plot(hours, holdout.loc[rows, "lag_168h"], color="#eb6834", linewidth=1.4, linestyle="--",
            label="baseline (same hour last week)")
    ax.set_title(title, loc="left", color="#0b0b0b")
    ax.set_ylabel("pickups per hour", color="#52514e")
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.tick_params(colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, ncols=3, labelcolor="#0b0b0b")
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> str:
    parser = build_parser()
    args = parser.parse_args(argv)
    features = [f for f in FEATURES if f not in args.drop_feature]

    if args.tracking_uri.startswith("http") and not server_is_up(args.tracking_uri):
        parser.exit(1, f"error: no MLflow server at {args.tracking_uri}. Start one in another terminal:\n  {SERVER_COMMAND}\n")
    try:
        available = available_months(args.warehouse)
        if not available:
            raise ValueError(f"{args.warehouse} has no months with trips yet. Build it: cd dbt && uv run dbt build")
        holdout_month = args.holdout_month or available[-1]
        train_months = training_window(holdout_month, available)
        train = load_features(train_months, args.warehouse)
        holdout = load_features([holdout_month], args.warehouse)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        parser.exit(1, f"error: {e}\n")

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    baseline_wape = evaluate(holdout[TARGET], holdout["lag_168h"])["wape"]
    run_name = "baseline" if args.model == "baseline" else (
        f"hgb lr={args.learning_rate} trees={args.max_iter} leaves={args.max_leaf_nodes}"
        + (f" without {','.join(args.drop_feature)}" if args.drop_feature else "")
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(git_state())
        mlflow.log_params({
            "model": args.model,
            "holdout_month": holdout_month,
            "train_start": train_months[0],
            "train_end": train_months[-1],
            "features": ",".join(features),
            "n_train_rows": len(train),
            "n_holdout_rows": len(holdout),
            "train_data_hash": data_hash(train),
            "holdout_data_hash": data_hash(holdout),
        })
        mlflow.log_input(mlflow.data.from_pandas(train, name=f"mart_demand_features {train_months[0]}..{train_months[-1]}",
                                                 targets=TARGET), context="training")
        mlflow.log_input(mlflow.data.from_pandas(holdout, name=f"mart_demand_features {holdout_month}", targets=TARGET),
                         context="holdout")

        if args.model == "baseline":
            predictions = holdout["lag_168h"].to_numpy(dtype=float)
        else:
            mlflow.log_params({
                "learning_rate": args.learning_rate,
                "max_iter": args.max_iter,
                "max_leaf_nodes": args.max_leaf_nodes,
                "min_samples_leaf": args.min_samples_leaf,
            })
            started = time.perf_counter()
            model = fit_model(train, features, args)
            mlflow.log_metric("train_seconds", round(time.perf_counter() - started, 1))
            predictions = model.predict(holdout[features])
            mlflow.log_text(feature_importance(model, holdout, features).to_csv(index=False), "feature_importance.csv")
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                signature=infer_signature(holdout[features].head(100), predictions[:100]),
                input_example=holdout[features].head(5),
                pip_requirements=MODEL_REQUIREMENTS,
                # Saved with skops, not pickle: loading only allows types listed here. We built this
                # model ourselves, so its tree type is safe to trust.
                skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
            )
            mlflow.set_tag("model_uri", model_info.model_uri)  # tells promote.py exactly which model this run made

        metrics = evaluate(holdout[TARGET], predictions)
        mlflow.log_metrics({f"holdout_{name}": value for name, value in metrics.items()})
        mlflow.log_metric("baseline_holdout_wape", baseline_wape)
        if SHOWCASE_ZONE in set(holdout["pickup_zone_id"]):
            title = f"JFK (zone {SHOWCASE_ZONE}), {holdout_month} days 8–14: hourly pickups — {run_name}"
            mlflow.log_figure(plot_zone(holdout, predictions, SHOWCASE_ZONE, title), "holdout_jfk.png")
            plt.close("all")

    change = (baseline_wape - metrics["wape"]) / baseline_wape
    verdict = f"{change:.0%} less error than the baseline" if change >= 0 else f"{-change:.0%} MORE error than the baseline"
    print(f"Run {run.info.run_id} ({run_name}) logged to experiment '{EXPERIMENT_NAME}'")
    print(f"  holdout {holdout_month}: WAPE {metrics['wape']:.3f} vs baseline {baseline_wape:.3f} ({verdict})")
    if args.tracking_uri.startswith("http"):
        print(f"  compare runs at {args.tracking_uri}")
    return run.info.run_id


def cli() -> None:
    # The run ID goes last on its own line: Airflow hands a task's last printed line to the next task,
    # so promote judges exactly this run rather than "whichever run finished most recently".
    print(main())


if __name__ == "__main__":
    cli()
