"""Forecast models: two simple baselines and a global LightGBM model.

All models forecast the HORIZON (28) days after a forecast origin, using only
data up to that origin.

Three LightGBM fits per objective keep the evaluation honest:
  1. tune  - train up to d_1857, early-stop on d_1858..1885 -> number of rounds
  2. valid - train up to d_1885 with that many rounds -> out-of-sample
             forecasts for d_1886..1913 (used later to size safety stock)
  3. test  - train up to d_1913 -> forecasts for d_1914..1941 (scored once)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.features import FEATURES, horizon_rows, to_model_matrix, training_rows


# --- Baselines --------------------------------------------------------------
def seasonal_naive(df: pd.DataFrame, origin: int,
                   horizon: int = config.HORIZON) -> pd.Series:
    """Same weekday in the last observed week: y_hat(origin+h) = y(origin+h-7*ceil(h/7))."""
    target = horizon_rows(df, origin, horizon)[["id", "d"]]
    h = target["d"] - origin
    src_day = target["d"] - 7 * np.ceil(h / 7).astype(int)
    lookup = df.set_index(["id", "d"])["sales"]
    vals = lookup.reindex(pd.MultiIndex.from_arrays([target["id"], src_day])).to_numpy()
    return pd.Series(vals, index=target.index, dtype="float32").fillna(0)


def moving_average(df: pd.DataFrame, origin: int, window: int = config.MA_WINDOW,
                   horizon: int = config.HORIZON) -> pd.Series:
    """Flat forecast: mean daily sales over the `window` days up to the origin."""
    hist = df[(df["d"] <= origin) & (df["d"] > origin - window)]
    mean = hist.groupby("id", observed=True)["sales"].mean()
    target = horizon_rows(df, origin, horizon)
    vals = target["id"].map(mean).astype("float32").fillna(0)
    return pd.Series(vals.to_numpy(), index=target.index, dtype="float32")


# --- LightGBM ---------------------------------------------------------------
def _params(quantile: float | None) -> dict:
    p = dict(config.LGB_PARAMS)
    if quantile is not None:
        p.pop("tweedie_variance_power")
        p.update(objective="quantile", alpha=quantile, metric="quantile")
    else:
        p["metric"] = "rmse"
    return p


def _dataset(rows: pd.DataFrame, reference=None) -> lgb.Dataset:
    return lgb.Dataset(to_model_matrix(rows), label=rows["sales"].astype("float32"),
                       categorical_feature=["item_id", "event_name_1", "event_type_1"],
                       reference=reference, free_raw_data=False)


def tune_rounds(feat: pd.DataFrame, quantile: float | None = None) -> int:
    train = training_rows(feat, config.TUNE_ORIGIN)
    valid = horizon_rows(feat, config.TUNE_ORIGIN)
    dtrain = _dataset(train)
    dvalid = _dataset(valid, reference=dtrain)
    booster = lgb.train(_params(quantile), dtrain, num_boost_round=config.MAX_ROUNDS,
                        valid_sets=[dvalid],
                        callbacks=[lgb.early_stopping(config.EARLY_STOPPING, verbose=False)])
    return booster.best_iteration


def fit_predict(feat: pd.DataFrame, origin: int, rounds: int,
                quantile: float | None = None) -> tuple[pd.Series, lgb.Booster]:
    train = training_rows(feat, origin)
    target = horizon_rows(feat, origin)
    booster = lgb.train(_params(quantile), _dataset(train), num_boost_round=rounds)
    pred = np.clip(booster.predict(to_model_matrix(target)), 0, None)
    return pd.Series(pred, index=target.index, dtype="float32"), booster


def run_forecasts(feat: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Forecasts for the validation and test windows from every model.

    Returns (forecasts, feature_importance, tuned_rounds).
    """
    log = print if verbose else (lambda *a, **k: None)
    objectives = {"lgbm": None, **{f"lgbm_p{int(q * 100)}": q for q in config.QUANTILES}}

    rounds = {}
    for name, q in objectives.items():
        rounds[name] = tune_rounds(feat, q)
        log(f"  tuned {name}: {rounds[name]} rounds")

    frames, importance = [], None
    for split, origin in (("valid", config.VALID_ORIGIN), ("test", config.TEST_ORIGIN)):
        target = horizon_rows(feat, origin)
        out = target[["id", "item_id", "d", "date", "sales", "sell_price"]].copy()
        out.insert(0, "split", split)
        out["seasonal_naive"] = seasonal_naive(feat, origin)
        out["moving_avg"] = moving_average(feat, origin)
        for name, q in objectives.items():
            out[name], booster = fit_predict(feat, origin, rounds[name], q)
            if split == "test" and name == "lgbm":
                importance = (pd.DataFrame({"feature": FEATURES,
                                            "gain": booster.feature_importance("gain")})
                              .sort_values("gain", ascending=False))
                importance["gain_share"] = (importance["gain"] / importance["gain"].sum()).round(4)
            log(f"  {split}: fitted {name}")
        # quantile crossing guard: P90 can never sit below P50
        p50, p90 = "lgbm_p50", "lgbm_p90"
        if p50 in out and p90 in out:
            out[p90] = np.maximum(out[p90], out[p50])
        frames.append(out)
    return pd.concat(frames, ignore_index=True), importance, rounds
