# demand-sense

SKU-level retail demand forecasting with LightGBM — a complete, runnable pipeline:
realistic data simulation, leakage-safe feature engineering, rolling-origin
backtesting, and honest baselines that the model has to beat.

## Why this exists

Most forecasting demos train once, score once, and report a suspiciously good
number. Production forecasting lives or dies on three things this project treats
as first-class:

1. **Leakage-safe features.** Every lag and rolling feature is shifted by at
   least the forecast horizon, so a model predicting 7 days ahead never peeks
   inside the gap (`features.py`).
2. **Rolling-origin evaluation.** The backtest walks cutoff dates through the
   panel, retraining at each fold — the only setup that mimics how forecasts
   are consumed (`backtest.py`).
3. **Baselines that fight back.** Seasonal-naive and a 28-day moving average
   are scored on every fold. If the model can't beat them, you'd want to know.

## Results

Rolling-origin backtest on the bundled simulator (40 SKUs × 5 stores × 731 days
= 146,200 rows; 4 folds × 7-day horizon; runs in ~12 s on a laptop CPU):

| model              | WAPE      | sMAPE  | RMSE  | bias   |
| ------------------ | --------- | ------ | ----- | ------ |
| **LightGBM**       | **38.4%** | 0.449  | 10.32 | −1.9%  |
| moving average 28d | 50.8%     | 0.537  | 14.05 | +0.4%  |
| seasonal naive     | 69.5%     | 0.685  | 19.65 | +1.2%  |

**44.7% relative WAPE improvement** over seasonal-naive. Reproduce with one
command (deterministic, seeded):

```bash
demand-sense --skus 40 --stores 5 --folds 4 --horizon 7
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest                # 12 tests, ~2s
demand-sense          # run the full backtest
```

Or from Python:

```python
from demand_sense.data import generate_sales
from demand_sense.backtest import rolling_backtest

panel = generate_sales(n_skus=40, n_stores=5)
result = rolling_backtest(panel, n_folds=4, horizon=7)
print(result.summary())
```

## Design notes

- **Tweedie objective** — retail demand is right-skewed and intermittent;
  Tweedie (variance power 1.2) handles the zero-inflation that squared loss
  fumbles.
- **The simulator is part of the test suite.** It produces demand with weekly
  and annual seasonality, price elasticity, promo uplift, weather sensitivity,
  and gamma-Poisson (negative binomial) noise — with known ground truth, so the
  pipeline's correctness is assertable: tests verify the promo lift is
  recovered, weekday seasonality exists, and LightGBM beats seasonal-naive.
- **Swapping in real data** means replacing `generate_sales()` with your own
  panel of `date, sku_id, store_id, price, promo, temp_c, units` — the rest of
  the pipeline is agnostic.

## Project layout

```
src/demand_sense/
  data.py        # seeded retail panel simulator (known ground truth)
  features.py    # horizon-aware lags, rolling means, calendar features
  model.py       # LightGBM (Tweedie) + seasonal-naive + moving-average
  metrics.py     # WAPE, sMAPE, RMSE, bias
  backtest.py    # rolling-origin cross-validation
  cli.py         # `demand-sense` entry point
tests/           # 12 tests incl. leakage checks and model-beats-naive
```

## License

MIT
