import numpy as np
import pandas as pd

from demand_sense.data import generate_sales


def test_panel_shape_and_columns():
    panel = generate_sales(n_skus=3, n_stores=2, start="2024-01-01", end="2024-03-31", seed=1)
    assert set(panel.columns) == {"date", "sku_id", "store_id", "price", "promo", "temp_c", "units"}
    assert panel["sku_id"].nunique() == 3
    assert panel["store_id"].nunique() == 2
    assert len(panel) == 3 * 2 * 91


def test_units_are_nonnegative_integers():
    panel = generate_sales(n_skus=2, n_stores=2, start="2024-01-01", end="2024-06-30", seed=2)
    assert (panel["units"] >= 0).all()
    assert np.issubdtype(panel["units"].dtype, np.integer)


def test_promo_lifts_demand():
    panel = generate_sales(n_skus=10, n_stores=3, start="2024-01-01", end="2025-06-30", seed=3)
    lift = panel[panel["promo"] == 1]["units"].mean() / panel[panel["promo"] == 0]["units"].mean()
    assert lift > 1.2, f"promo lift {lift:.2f} too weak"


def test_weekend_seasonality_present():
    panel = generate_sales(n_skus=10, n_stores=3, start="2024-01-01", end="2025-06-30", seed=4)
    no_promo = panel[panel["promo"] == 0].copy()
    dow_mean = no_promo.groupby(no_promo["date"].dt.dayofweek)["units"].mean()
    assert dow_mean[5] > dow_mean[1]  # Saturday busier than Tuesday


def test_reproducible_with_seed():
    a = generate_sales(n_skus=2, n_stores=1, start="2024-01-01", end="2024-02-29", seed=42)
    b = generate_sales(n_skus=2, n_stores=1, start="2024-01-01", end="2024-02-29", seed=42)
    pd.testing.assert_frame_equal(a, b)
