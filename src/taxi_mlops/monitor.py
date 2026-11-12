from dataclasses import dataclass

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset

from taxi_mlops.config import DRIFT_COLUMNS, DRIFT_SHARE, DRIFT_THRESHOLD, MAX_WAPE_INCREASE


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
    # The method is fixed: left to choose, Evidently uses a p-value test on small data, and p-values call
    # any difference "drift" once there are enough rows.
    preset = DataDriftPreset(columns=DRIFT_COLUMNS, method="wasserstein", threshold=threshold, drift_share=DRIFT_SHARE)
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
