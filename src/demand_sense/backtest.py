"""Rolling-origin backtesting.

Walks a sequence of cutoff dates through the panel. At each cutoff the model
is trained on everything up to the cutoff and scored on the following
`horizon` days -- the only evaluation scheme that mimics how a forecast is
actually consumed in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .features import build_features
from .metrics import ALL_METRICS
from .model import moving_average, predict_lgbm, seasonal_naive, train_lgbm


@dataclass
class BacktestResult:
    scores: pd.DataFrame  # one row per (fold, model) with metric columns
    predictions: pd.DataFrame = field(repr=False, default=None)

    def summary(self) -> pd.DataFrame:
        """Mean of each metric per model across folds."""
        metric_cols = [c for c in self.scores.columns if c in ALL_METRICS]
        return self.scores.groupby("model")[metric_cols].mean().sort_values("wape")


def rolling_backtest(
    panel: pd.DataFrame,
    n_folds: int = 4,
    horizon: int = 7,
    step: int = 14,
    num_boost_round: int = 400,
    keep_predictions: bool = False,
) -> BacktestResult:
    """Run a rolling-origin backtest of LightGBM vs naive baselines."""
    df = build_features(panel, horizon=horizon)
    last_date = df["date"].max()
    cutoffs = [last_date - pd.Timedelta(days=horizon + step * k) for k in range(n_folds)]

    rows = []
    pred_frames = []
    for fold, cutoff in enumerate(sorted(cutoffs)):
        train = df[df["date"] <= cutoff].dropna(subset=["lag_28"])
        test = df[(df["date"] > cutoff) & (df["date"] <= cutoff + pd.Timedelta(days=horizon))].copy()
        if train.empty or test.empty:
            continue

        booster = train_lgbm(train, horizon=horizon, num_boost_round=num_boost_round)
        candidates = {
            "lightgbm": predict_lgbm(booster, test, horizon=horizon),
            "seasonal_naive": seasonal_naive(test),
            "moving_average_28d": moving_average(test),
        }

        actual = test["units"].to_numpy(dtype=float)
        for model_name, forecast in candidates.items():
            row = {"fold": fold, "cutoff": cutoff, "model": model_name}
            row.update({name: fn(actual, forecast) for name, fn in ALL_METRICS.items()})
            rows.append(row)
            if keep_predictions:
                pf = test[["date", "sku_id", "store_id", "units"]].copy()
                pf["model"] = model_name
                pf["forecast"] = forecast
                pred_frames.append(pf)

    scores = pd.DataFrame(rows)
    predictions = pd.concat(pred_frames, ignore_index=True) if pred_frames else None
    return BacktestResult(scores=scores, predictions=predictions)
