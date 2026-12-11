"""Feature engineering for the global LightGBM model.

Leakage rule: every demand-based feature is shifted by at least HORIZON (28)
days. A single model trained this way can forecast all 28 days after a
forecast origin at once, because for any target day t <= origin + 28 the
features only use sales up to t - 28 <= origin. Prices and calendar
information (events, SNAP) are treated as known in advance, as in the M5
competition: retailers plan promotions and the SNAP calendar is published.

tests/test_features.py checks the rule by scrambling all sales after the
origin and asserting that no feature row up to origin + 28 changes.
"""
from __future__ import annotations

import pandas as pd

from src import config

LAGS = (28, 29, 30, 35, 42, 49, 56)
ROLL_WINDOWS = (7, 14, 28, 56, 112)
CATEGORICAL = ["item_id", "event_name_1", "event_type_1"]

FEATURES = (
    ["item_id", "wday", "month", "mday", "event_name_1", "event_type_1", "snap",
     "sell_price", "price_rel_max", "price_change_7d", "price_rel_recent", "item_age"]
    + [f"lag_{k}" for k in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + ["roll_std_28", "zero_share_28", "same_wday_mean_4"]
)


def is_store_closed(dates: pd.Series) -> pd.Series:
    """Christmas Day: every M5 store sells nothing, so it is not demand."""
    return (dates.dt.month == 12) & (dates.dt.day == 25)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features to the long table returned by data.load_long()."""
    df = df.sort_values(["id", "d"]).reset_index(drop=True)
    span = df.groupby("id", observed=True)["d"].agg(["min", "max", "count"])
    if not ((span["max"] - span["min"] + 1) == span["count"]).all():
        raise ValueError("Each item needs one row per consecutive day for shift-based lags.")

    out = df.copy()
    # Christmas zeros are a store closure, not demand: hide them from features.
    sales = out["sales"].astype("float32").where(~is_store_closed(out["date"]))
    g = sales.groupby(out["id"], observed=True)

    for k in LAGS:
        out[f"lag_{k}"] = g.shift(k).astype("float32")

    base = g.shift(config.HORIZON)  # most recent value usable for all 28 days
    gb = base.groupby(out["id"], observed=True)
    for w in ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = gb.transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean()).astype("float32")
    out["roll_std_28"] = gb.transform(
        lambda s: s.rolling(28, min_periods=2).std()).astype("float32")
    out["zero_share_28"] = gb.transform(
        lambda s: (s == 0).astype("float32").where(s.notna()).rolling(28, min_periods=1).mean()
    ).astype("float32")
    out["same_wday_mean_4"] = out[["lag_28", "lag_35", "lag_42", "lag_49"]].mean(axis=1)

    # Price features (prices are known in advance)
    p = out.groupby("id", observed=True)["sell_price"]
    out["price_rel_max"] = (out["sell_price"] / p.cummax()).astype("float32")
    out["price_change_7d"] = (out["sell_price"] / p.shift(7) - 1).astype("float32")
    out["price_rel_recent"] = (out["sell_price"] / p.transform(
        lambda s: s.rolling(28, min_periods=1).mean())).astype("float32")

    out["mday"] = out["date"].dt.day.astype("int8")
    out["item_age"] = (out["d"] - out.groupby("id", observed=True)["d"].transform("min")).astype("int16")
    return out


def to_model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("category")
    return X


def training_rows(feat: pd.DataFrame, last_day: int,
                  history_days: int = config.TRAIN_HISTORY_DAYS) -> pd.DataFrame:
    """Rows usable as training targets up to and including `last_day`."""
    mask = (
        (feat["d"] <= last_day)
        & (feat["d"] > last_day - history_days)
        & ~is_store_closed(feat["date"])
        & feat["lag_56"].notna()  # require at least 56 days of history
    )
    return feat[mask]


def horizon_rows(feat: pd.DataFrame, origin: int,
                 horizon: int = config.HORIZON) -> pd.DataFrame:
    """Rows to forecast: the `horizon` days after the forecast origin."""
    return feat[(feat["d"] > origin) & (feat["d"] <= origin + horizon)]
