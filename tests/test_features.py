import numpy as np
import pytest

from demand_sense.data import generate_sales
from demand_sense.features import build_features, feature_columns


@pytest.fixture(scope="module")
def panel():
    return generate_sales(n_skus=3, n_stores=2, start="2024-01-01", end="2024-06-30", seed=5)


def test_all_declared_features_exist(panel):
    df = build_features(panel, horizon=7)
    for col in feature_columns(horizon=7):
        assert col in df.columns, f"missing feature {col}"


def test_lag_7_matches_units_one_week_earlier(panel):
    df = build_features(panel, horizon=1)
    one = df[(df["sku_id"] == "SKU0000") & (df["store_id"] == "S00")].set_index("date")
    expected = one["units"].shift(7)
    np.testing.assert_array_equal(
        one["lag_7"].dropna().to_numpy(), expected.dropna().to_numpy()
    )


def test_no_leakage_at_horizon(panel):
    """At horizon h, every lag/rolling feature must be shifted by >= h days."""
    horizon = 7
    df = build_features(panel, horizon=horizon)
    one = df[(df["sku_id"] == "SKU0001") & (df["store_id"] == "S01")].reset_index(drop=True)
    # lag_7 at horizon 7 must equal units shifted by exactly 7 (not less)
    target_idx = 100
    assert one.loc[target_idx, "lag_7"] == one.loc[target_idx - 7, "units"]
    # rolling mean must not include any of the previous horizon-1 days
    window_vals = one.loc[target_idx - horizon - 6 : target_idx - horizon, "units"]
    assert one.loc[target_idx, "rmean_7"] == pytest.approx(window_vals.mean())


def test_invalid_horizon_rejected(panel):
    with pytest.raises(ValueError):
        build_features(panel, horizon=0)
