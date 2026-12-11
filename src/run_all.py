"""Reproduce every result in results/ with one command:

    python -m src.run_all
"""
from __future__ import annotations

import random
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from src import config
from src.data import cached_long
from src.evaluate import evaluate_forecasts
from src.explore import run as run_explore
from src.features import build_features
from src.inventory_results import (bootstrap, headline_tables, min_total_cost,
                                   plot_cost_breakdown, plot_service_vs_cost, sensitivity)
from src.models import run_forecasts
from src.simulate import build_inputs, run_policies


def _fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def main() -> None:
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    t0 = time.time()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading data ...")
    df = cached_long()
    run_explore(df)

    print("[2/5] Forecasting (baselines + LightGBM) ...")
    feat = build_features(df)
    fc, importance, rounds = run_forecasts(feat)
    fc.to_parquet(config.PROCESSED_DIR / "forecasts.parquet", index=False)
    importance.to_csv(config.RESULTS_DIR / "lgbm_feature_importance.csv", index=False)
    pd.Series(rounds, name="boosting_rounds").rename_axis("model").to_csv(
        config.RESULTS_DIR / "lgbm_tuned_rounds.csv")

    print("[3/5] Evaluating forecasts ...")
    res = evaluate_forecasts(fc, df)
    for name, table in res.items():
        table.to_csv(config.RESULTS_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{_fmt(table)}")

    print("[4/5] Simulating inventory policies ...")
    inp = build_inputs(fc, df)
    results, per_item = run_policies(inp)
    results.to_csv(config.RESULTS_DIR / "inventory_policy_results.csv", index=False)

    print("[5/5] Inventory results ...")
    eq_cost, eq_fill = headline_tables(results)
    comps = [("naive", config.NAIVE_DEFAULT_MULTIPLIER, p)
             for p in ("ss_seasonal_naive", "ss_moving_avg", "ss_lgbm")]
    comps += [(b, a, "ss_lgbm") for a in config.REPORT_SERVICE_LEVELS
              for b in ("ss_seasonal_naive", "ss_moving_avg")]
    tables = {
        "headline_equal_holding_cost": eq_cost,
        "headline_equal_fill_rate": eq_fill,
        "headline_bootstrap_ci": bootstrap(per_item, comps),
        "min_total_cost": min_total_cost(results),
        "cost_breakdown": plot_cost_breakdown(results, config.RESULTS_DIR / "cost_breakdown.png"),
        "sensitivity": sensitivity(inp, {
            "base": config.INVENTORY,
            "lead time 1 day": replace(config.INVENTORY, lead_time_days=1),
            "lead time 4 days": replace(config.INVENTORY, lead_time_days=4),
            "order cost $1": replace(config.INVENTORY, fixed_order_cost=1.0),
            "order cost $10": replace(config.INVENTORY, fixed_order_cost=10.0),
        }),
    }
    plot_service_vs_cost(results, config.RESULTS_DIR / "service_vs_cost.png")
    for name, table in tables.items():
        table.to_csv(config.RESULTS_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{_fmt(table)}")

    print(f"\nDone in {time.time() - t0:.0f} s. Outputs in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
