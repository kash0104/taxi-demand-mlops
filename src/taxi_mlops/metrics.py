import numpy as np


def wape(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    total = actual.sum()
    if total == 0:
        raise ValueError("WAPE is undefined when total actual demand is zero")
    return float(np.abs(actual - predicted).sum() / total)


def mae(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float(np.abs(actual - predicted).mean())


def rmse(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float(np.sqrt(((actual - predicted) ** 2).mean()))


def evaluate(actual, predicted) -> dict[str, float]:
    return {"wape": wape(actual, predicted), "mae": mae(actual, predicted), "rmse": rmse(actual, predicted)}
