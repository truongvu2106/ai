"""Three ways to score a price prediction, all in dollars except R²."""
from __future__ import annotations

import numpy as np


def mae(pred, true) -> float:
    """Mean absolute error: the typical miss, in dollars."""
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))


def rmse(pred, true) -> float:
    """Root mean squared error: like MAE, but big misses count more."""
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def r2(pred, true) -> float:
    """1 - SSE / SST: the share of the variance explained. Always predicting the mean gives 0."""
    true = np.asarray(true)
    return float(1.0 - np.sum((np.asarray(pred) - true) ** 2) / np.sum((true - true.mean()) ** 2))


def scores(pred, true) -> dict[str, float]:
    return {"mae": mae(pred, true), "rmse": rmse(pred, true), "r2": r2(pred, true)}
