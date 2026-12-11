"""Forecast evaluation: point metrics, quantile calibration, example plots.

Metric definitions (all on the 28-day test window, item-day level):
  RMSE, MAE   pooled over all item-days (units)
  Bias        mean(forecast - actual); > 0 means over-forecasting
  MASE        per item: MAE / mean |y_t - y_(t-1)| over the item's in-sample
              history (from its first non-zero sale up to the forecast origin,
              as in M5); averaged over items with a non-zero scale.
              < 1 means better than an in-sample one-day-naive forecast.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.explore import demand_class
from src.plotting import SERIES, SHADE, TEXT_2, apply_style, save

POINT_MODELS = {"seasonal_naive": "Seasonal naive (same weekday last week)",
                "moving_avg": f"Moving average ({config.MA_WINDOW} days)",
                "lgbm": "LightGBM (global, Tweedie)"}


def mase_scale(df: pd.DataFrame, origin: int) -> pd.Series:
    hist = df[df["d"] <= origin].sort_values(["id", "d"])
    started = hist.groupby("id", observed=True)["sales"].cummax() > 0
    hist = hist[started]
    diff = hist.groupby("id", observed=True)["sales"].diff().abs()
    return diff.groupby(hist["id"], observed=True).mean()


def point_metrics(fc: pd.DataFrame, scale: pd.Series, models=POINT_MODELS) -> pd.DataFrame:
    rows = []
    for m in models:
        err = fc[m] - fc["sales"]
        per_item_mae = err.abs().groupby(fc["id"], observed=True).mean()
        s = scale.reindex(per_item_mae.index)
        ok = s > 0
        rows.append({
            "model": m,
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "MAE": float(err.abs().mean()),
            "Bias": float(err.mean()),
            "MASE": float((per_item_mae[ok] / s[ok]).mean()),
            "items_in_MASE": int(ok.sum()),
        })
    return pd.DataFrame(rows)


def metrics_by_class(fc: pd.DataFrame, df: pd.DataFrame, scale: pd.Series,
                     origin: int) -> pd.DataFrame:
    last_year = df[(df["d"] <= origin) & (df["d"] > origin - 365)]
    cls = last_year.groupby("id", observed=True)["sales"].apply(demand_class)
    out = []
    for c, ids in cls.groupby(cls).groups.items():
        sub = fc[fc["id"].isin(ids)]
        m = point_metrics(sub, scale)
        m.insert(0, "demand_class", c)
        m.insert(1, "items", sub["id"].nunique())
        out.append(m)
    return pd.concat(out, ignore_index=True)


def quantile_metrics(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q in config.QUANTILES:
        col = f"lgbm_p{int(q * 100)}"
        y, f = fc["sales"], fc[col]
        pinball = np.mean(np.maximum(q * (y - f), (q - 1) * (y - f)))
        rows.append({"quantile": q, "model": col,
                     "coverage (share of actuals <= forecast)": float((y <= f).mean()),
                     "pinball_loss": float(pinball)})
    return pd.DataFrame(rows)


def pick_example_items(fc_test: pd.DataFrame) -> list[str]:
    """Deterministic choice: the top seller, the median seller, and the
    median seller among items with zero sales on >= 50% of test days."""
    tot = fc_test.groupby("id", observed=True)["sales"].sum().sort_values()
    zero_share = fc_test.groupby("id", observed=True)["sales"].apply(lambda s: (s == 0).mean())
    sparse = tot[zero_share.reindex(tot.index) >= 0.5]
    top = tot.index[-1]
    mid = tot.index[len(tot) // 2]
    spr = sparse.index[len(sparse) // 2]
    return [str(top), str(mid), str(spr)]


def plot_examples(fc: pd.DataFrame, history: pd.DataFrame, items: list[str], path) -> None:
    test = fc[fc["split"] == "test"]
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 3.0 * len(items)), sharex=True)
    for ax, item in zip(np.atleast_1d(axes), items):
        h = history[(history["id"] == item) & (history["d"] > config.TEST_ORIGIN - 56)
                    & (history["d"] <= config.TEST_ORIGIN)]
        t = test[test["id"] == item]
        ax.axvspan(t["date"].min(), t["date"].max(), color=SHADE, zorder=0)
        ax.fill_between(t["date"], 0, t["lgbm_p90"], step=None, color=SERIES[0], alpha=0.15,
                        linewidth=0, label="0 to LightGBM P90")
        ax.plot(h["date"], h["sales"], color=TEXT_2, linewidth=1.2, label="actual (history)")
        ax.plot(t["date"], t["sales"], color="#191919", linewidth=1.6, marker="o",
                markersize=3, label="actual (test)")
        ax.plot(t["date"], t["seasonal_naive"], color=SERIES[1], linewidth=1.6,
                label="seasonal naive")
        ax.plot(t["date"], t["lgbm"], color=SERIES[0], linewidth=2, label="LightGBM")
        ax.set_title(f"{item.replace('_evaluation', '')}: "
                     f"{int(t['sales'].sum())} units in test window", fontsize=11)
        ax.set_ylabel("units / day")
        ax.set_ylim(bottom=0)
    np.atleast_1d(axes)[0].legend(loc="upper left", ncol=5, bbox_to_anchor=(0, 1.32))
    fig.tight_layout()
    save(fig, path)


def evaluate_forecasts(fc: pd.DataFrame, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    apply_style()
    test = fc[fc["split"] == "test"]
    scale = mase_scale(df, config.TEST_ORIGIN)
    res = {
        "forecast_metrics": point_metrics(test, scale),
        "forecast_metrics_by_class": metrics_by_class(test, df, scale, config.TEST_ORIGIN),
        "quantile_metrics": quantile_metrics(test),
    }
    items = pick_example_items(test)
    plot_examples(fc, df, items, config.RESULTS_DIR / "forecast_vs_actual.png")
    res["example_items"] = pd.DataFrame({"item": items})
    return res
