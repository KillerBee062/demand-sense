"""Leakage-safe feature engineering for the sales panel.

All lag and rolling features are shifted so that the value for day t only
uses information available at the end of day t-1. The horizon-aware variants
shift by the forecast horizon so a model trained to predict h days ahead
never sees targets from inside the gap.
"""

from __future__ import annotations

import pandas as pd

LAGS = (7, 14, 28)
ROLLING_WINDOWS = (7, 28)
GROUP_KEYS = ["sku_id", "store_id"]

CATEGORICAL_FEATURES = ["sku_id", "store_id"]
BASE_FEATURES = ["price", "promo", "temp_c", "day_of_week", "day_of_month", "month", "week_of_year"]


def feature_columns(horizon: int = 1) -> list[str]:
    cols = list(CATEGORICAL_FEATURES) + list(BASE_FEATURES)
    cols += [f"lag_{lag}" for lag in LAGS]
    cols += [f"rmean_{w}" for w in ROLLING_WINDOWS]
    return cols


def build_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Append calendar, lag and rolling-mean features.

    `horizon` is the number of days ahead the model will predict; lags are
    shifted by max(lag, horizon) to stay leakage-free at that horizon.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    out = df.sort_values(GROUP_KEYS + ["date"]).copy()
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)

    grouped = out.groupby(GROUP_KEYS, observed=True)["units"]
    for lag in LAGS:
        out[f"lag_{lag}"] = grouped.shift(max(lag, horizon))
    for window in ROLLING_WINDOWS:
        out[f"rmean_{window}"] = (
            grouped.shift(horizon).rolling(window, min_periods=window // 2).mean().reset_index(drop=True)
        )

    out["sku_id"] = out["sku_id"].astype("category")
    out["store_id"] = out["store_id"].astype("category")
    return out
