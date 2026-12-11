"""Reproduce every result in results/ with one command:

    python -m src.run_all
"""
from __future__ import annotations

import random
import time

import numpy as np
import pandas as pd

from src import config
from src.data import cached_long
from src.evaluate import evaluate_forecasts
from src.explore import run as run_explore
from src.features import build_features
from src.models import run_forecasts


def _fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def main() -> None:
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    t0 = time.time()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading data ...")
    df = cached_long()
    run_explore(df)

    print("[2/3] Forecasting (baselines + LightGBM) ...")
    feat = build_features(df)
    fc, importance, rounds = run_forecasts(feat)
    fc.to_parquet(config.PROCESSED_DIR / "forecasts.parquet", index=False)
    importance.to_csv(config.RESULTS_DIR / "lgbm_feature_importance.csv", index=False)
    pd.Series(rounds, name="boosting_rounds").rename_axis("model").to_csv(
        config.RESULTS_DIR / "lgbm_tuned_rounds.csv")

    print("[3/3] Evaluating forecasts ...")
    res = evaluate_forecasts(fc, df)
    for name, table in res.items():
        table.to_csv(config.RESULTS_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{_fmt(table)}")

    print(f"\nDone in {time.time() - t0:.0f} s. Outputs in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
