import pytest

from demand_sense.backtest import rolling_backtest
from demand_sense.data import generate_sales
from demand_sense.metrics import bias, rmse, smape, wape


def test_metric_basics():
    assert wape([10, 10], [10, 10]) == 0
    assert wape([10, 0], [5, 5]) == pytest.approx(1.0)
    assert rmse([3, 3], [0, 0]) == pytest.approx(3.0)
    assert smape([5, 5], [5, 5]) == 0
    assert bias([10, 10], [12, 12]) == pytest.approx(0.2)


def test_backtest_runs_and_beats_naive():
    panel = generate_sales(n_skus=12, n_stores=2, start="2024-01-01", end="2025-06-30", seed=11)
    result = rolling_backtest(panel, n_folds=2, horizon=7, num_boost_round=150)
    summary = result.summary()

    assert {"lightgbm", "seasonal_naive", "moving_average_28d"} <= set(summary.index)
    assert summary["wape"].notna().all()
    # The model must beat the seasonal-naive baseline on its own synthetic data.
    assert summary.loc["lightgbm", "wape"] < summary.loc["seasonal_naive", "wape"]


def test_backtest_keep_predictions():
    panel = generate_sales(n_skus=4, n_stores=1, start="2024-01-01", end="2025-03-31", seed=12)
    result = rolling_backtest(panel, n_folds=1, horizon=7, num_boost_round=80, keep_predictions=True)
    preds = result.predictions
    assert preds is not None
    assert (preds["forecast"] >= 0).all()
    assert preds["model"].nunique() == 3
