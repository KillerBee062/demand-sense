"""Synthetic retail sales generator.

Produces a daily SKU x store sales panel with the structure real demand data
has: weekly and annual seasonality, slow trend, price elasticity, promotion
uplift, weather sensitivity, and overdispersed count noise. Ground truth is
known, which makes the generator useful for validating feature pipelines and
backtests before pointing them at production data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Demand model coefficients. Tuned so a 7-day seasonal-naive baseline is
# competitive but beatable -- mirroring the difficulty of real grocery data.
WEEKLY_PROFILE = np.array([0.92, 0.88, 0.90, 0.95, 1.08, 1.22, 1.05])  # Mon..Sun
PROMO_LIFT_RANGE = (1.3, 2.2)
PRICE_ELASTICITY_RANGE = (-2.0, -0.6)


def generate_sales(
    n_skus: int = 40,
    n_stores: int = 5,
    start: str = "2024-01-01",
    end: str = "2025-12-31",
    seed: int = 7,
) -> pd.DataFrame:
    """Generate a daily sales panel.

    Returns a DataFrame with columns:
    date, sku_id, store_id, price, promo, temp_c, units
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    day_of_year = dates.dayofyear.to_numpy()
    day_of_week = dates.dayofweek.to_numpy()

    # Shared weather signal per store region (temperature in Celsius).
    store_temp = []
    for s in range(n_stores):
        phase = rng.uniform(-0.3, 0.3)
        base = 18 + 10 * np.sin(2 * np.pi * (day_of_year / 365.25 + phase - 0.25))
        store_temp.append(base + rng.normal(0, 2.5, n_days))

    frames = []
    for sku in range(n_skus):
        base_demand = rng.lognormal(mean=2.2, sigma=0.7)  # median ~9 units/day
        trend = rng.uniform(-0.0003, 0.0006)  # slow drift per day
        annual_amp = rng.uniform(0.0, 0.35)
        annual_phase = rng.uniform(0, 2 * np.pi)
        elasticity = rng.uniform(*PRICE_ELASTICITY_RANGE)
        promo_lift = rng.uniform(*PROMO_LIFT_RANGE)
        temp_sensitivity = rng.uniform(-0.012, 0.018)  # per degree C
        base_price = rng.uniform(2.0, 25.0)

        for store in range(n_stores):
            store_factor = rng.lognormal(0, 0.25)

            # Promotions: ~8% of days, in 3-7 day blocks with a price cut.
            promo = np.zeros(n_days, dtype=bool)
            d = 0
            while d < n_days:
                if rng.random() < 0.03:
                    promo[d : d + rng.integers(3, 8)] = True
                    d += 10
                else:
                    d += 1
            discount = np.where(promo, rng.uniform(0.15, 0.35), 0.0)
            price = base_price * (1 - discount) * (1 + rng.normal(0, 0.01, n_days))

            log_demand = (
                np.log(base_demand * store_factor)
                + trend * np.arange(n_days)
                + np.log(WEEKLY_PROFILE[day_of_week])
                + annual_amp * np.sin(2 * np.pi * day_of_year / 365.25 + annual_phase)
                + elasticity * np.log(price / base_price)
                + np.log(np.where(promo, promo_lift, 1.0))
                + temp_sensitivity * (store_temp[store] - 18)
            )
            expected = np.exp(log_demand)
            # Negative binomial via gamma-Poisson mixture for overdispersion.
            units = rng.poisson(expected * rng.gamma(shape=6.0, scale=1 / 6.0, size=n_days))

            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "sku_id": f"SKU{sku:04d}",
                        "store_id": f"S{store:02d}",
                        "price": np.round(price, 2),
                        "promo": promo.astype(int),
                        "temp_c": np.round(store_temp[store], 1),
                        "units": units,
                    }
                )
            )

    return pd.concat(frames, ignore_index=True)
