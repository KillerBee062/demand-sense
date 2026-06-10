"""Forecast models: LightGBM and the baselines it has to beat."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES, feature_columns

LGB_PARAMS = {
    "objective": "tweedie",  # handles intermittent, right-skewed demand
    "tweedie_variance_power": 1.2,
    "learning_rate": 0.06,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
}


def train_lgbm(
    train: pd.DataFrame,
    horizon: int = 1,
    num_boost_round: int = 400,
    params: dict | None = None,
) -> lgb.Booster:
    cols = feature_columns(horizon)
    dataset = lgb.Dataset(
        train[cols],
        label=train["units"],
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )
    return lgb.train(params or LGB_PARAMS, dataset, num_boost_round=num_boost_round)


def predict_lgbm(booster: lgb.Booster, frame: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    preds = booster.predict(frame[feature_columns(horizon)])
    return np.clip(preds, 0, None)


def seasonal_naive(frame: pd.DataFrame) -> np.ndarray:
    """Forecast = units sold on the same weekday one week earlier (lag_7)."""
    return frame["lag_7"].fillna(frame["rmean_7"]).fillna(0).to_numpy(dtype=float)


def moving_average(frame: pd.DataFrame) -> np.ndarray:
    """Forecast = trailing 28-day mean."""
    return frame["rmean_28"].fillna(frame["rmean_7"]).fillna(0).to_numpy(dtype=float)
