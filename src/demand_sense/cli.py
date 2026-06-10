"""Command-line entry point: generate data, run the backtest, print results."""

from __future__ import annotations

import argparse
import time

from .backtest import rolling_backtest
from .data import generate_sales


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="demand-sense", description="Run a rolling-origin forecasting backtest.")
    parser.add_argument("--skus", type=int, default=40, help="number of SKUs to simulate")
    parser.add_argument("--stores", type=int, default=5, help="number of stores to simulate")
    parser.add_argument("--folds", type=int, default=4, help="backtest folds")
    parser.add_argument("--horizon", type=int, default=7, help="forecast horizon in days")
    parser.add_argument("--rounds", type=int, default=400, help="LightGBM boosting rounds")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    panel = generate_sales(n_skus=args.skus, n_stores=args.stores, seed=args.seed)
    print(f"panel: {len(panel):,} rows ({args.skus} SKUs x {args.stores} stores, "
          f"{panel['date'].nunique()} days) in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    result = rolling_backtest(panel, n_folds=args.folds, horizon=args.horizon, num_boost_round=args.rounds)
    print(f"backtest: {args.folds} folds x {args.horizon}-day horizon in {time.perf_counter() - t0:.1f}s\n")

    summary = result.summary()
    print(summary.round(4).to_string())

    lgb_wape = summary.loc["lightgbm", "wape"]
    naive_wape = summary.loc["seasonal_naive", "wape"]
    print(f"\nLightGBM WAPE {lgb_wape:.1%} vs seasonal-naive {naive_wape:.1%} "
          f"({(1 - lgb_wape / naive_wape):.1%} relative improvement)")


if __name__ == "__main__":
    main()
