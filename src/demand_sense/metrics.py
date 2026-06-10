"""Forecast accuracy metrics used across the backtest."""

from __future__ import annotations

import numpy as np


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error: sum|err| / sum|actual|."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = np.abs(actual).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(actual - forecast).sum() / denom)


def smape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Symmetric MAPE in [0, 2]; pairs with both-zero treated as exact."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = (np.abs(actual) + np.abs(forecast)) / 2
    ratio = np.where(denom == 0, 0.0, np.abs(actual - forecast) / np.where(denom == 0, 1.0, denom))
    return float(ratio.mean())


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean signed error relative to mean actual; positive = over-forecast."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mean_actual = actual.mean()
    if mean_actual == 0:
        return float("nan")
    return float((forecast - actual).mean() / mean_actual)


ALL_METRICS = {"wape": wape, "smape": smape, "rmse": rmse, "bias": bias}
