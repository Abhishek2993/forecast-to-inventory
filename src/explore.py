"""Exploratory summary of the chosen store x department.

Produces results/data_summary.csv and three EDA charts. Every number in the
README's 'Data' section comes from here.
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from src import config
from src.plotting import SERIES, SHADE, TEXT_2, apply_style, save

WEEKDAY = {1: "Sat", 2: "Sun", 3: "Mon", 4: "Tue", 5: "Wed", 6: "Thu", 7: "Fri"}


def _max_zero_run(x: np.ndarray) -> int:
    best = cur = 0
    for v in x:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


def demand_class(s: pd.Series) -> str:
    """Syntetos-Boylan classification (ADI 1.32 / CV^2 0.49 cut-offs)."""
    nz = s[s > 0]
    if len(nz) < 2:
        return "too few sales"
    adi = len(s) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    last_year = df[df["d"] > config.LAST_DAY - 365]
    test = df[df["d"] >= config.TEST_START]
    by_item = last_year.groupby("id", observed=True)["sales"]
    mean_units = by_item.mean()
    zero_run = by_item.apply(lambda s: _max_zero_run(s.to_numpy()))
    fast = mean_units[mean_units >= 2].index
    classes = by_item.apply(demand_class).value_counts()
    cal = df.drop_duplicates("d")

    rows = [
        ("store", config.STORE_ID),
        ("department", config.DEPT_ID),
        ("items", df["id"].nunique()),
        ("first date", df["date"].min().date()),
        ("last date", df["date"].max().date()),
        ("days", df["d"].nunique()),
        ("item-days (after first price)", len(df)),
        ("test window", f"{test['date'].min().date()} to {test['date'].max().date()}"),
        ("test-period units", int(test["sales"].sum())),
        ("items with zero sales in all 28 test days", int((test.groupby("id", observed=True)["sales"].sum() == 0).sum())),
        ("zero-sales share, all history", round(float((df["sales"] == 0).mean()), 3)),
        ("zero-sales share, last 365 days", round(float((last_year["sales"] == 0).mean()), 3)),
        ("median item mean units/day (last 365d)", round(float(mean_units.median()), 2)),
        ("90th pct item mean units/day (last 365d)", round(float(mean_units.quantile(0.9)), 2)),
        ("median item price ($, last 365d)", round(float(last_year.groupby("id", observed=True)["sell_price"].mean().median()), 2)),
        ("items with a price change (last 365d)", int((last_year.groupby("id", observed=True)["sell_price"].nunique() > 1).sum())),
        ("event days (all history)", int(cal["event_name_1"].notna().sum())),
        ("SNAP days (all history)", int(cal["snap"].sum())),
        ("SNAP days in test window", int(cal[cal["d"] >= config.TEST_START]["snap"].sum())),
        ("events in test window", ", ".join(cal[cal["d"] >= config.TEST_START]["event_name_1"].dropna().astype(str))),
        ("fast movers (>=2 units/day)", len(fast)),
        ("fast movers with a >=7-day zero-sales run (likely stockout)", int((zero_run[fast] >= 7).sum())),
    ]
    rows += [(f"demand class: {k}", int(v)) for k, v in classes.items()]
    return pd.DataFrame(rows, columns=["metric", "value"])


def plot_daily_total(df: pd.DataFrame, path) -> None:
    daily = df.groupby("date")["sales"].sum()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily.index, daily.values, color=SERIES[0], linewidth=0.8)
    v0 = df.loc[df["d"] == config.VALID_START, "date"].iloc[0]
    t0 = df.loc[df["d"] == config.TEST_START, "date"].iloc[0]
    ax.axvspan(v0, t0, color=SHADE, zorder=0)
    ax.axvspan(t0, daily.index.max(), color="#d9d9d9", zorder=0)
    ax.text(t0, daily.max(), "valid | test ", ha="right", va="top", color=TEXT_2, fontsize=8)
    ax.set_title(f"Total daily units sold, {config.STORE_ID} {config.DEPT_ID} "
                 f"({df['id'].nunique()} items)")
    ax.set_ylabel("units / day")
    ax.text(0.01, 0.02, "drops to 0 = Christmas Day (store closed)", transform=ax.transAxes,
            color=TEXT_2, fontsize=8)
    save(fig, path)


def plot_weekday(df: pd.DataFrame, path) -> None:
    last_year = df[df["d"] > config.LAST_DAY - 365]
    prof = (last_year.groupby(["date", "wday"])["sales"].sum()
            .groupby("wday").mean().rename(WEEKDAY))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(prof.index, prof.values, color=SERIES[0], width=0.6)
    for x, y in zip(prof.index, prof.values):
        ax.text(x, y, f"{y:,.0f}", ha="center", va="bottom", fontsize=8, color=TEXT_2)
    ax.set_title("Average total units by weekday (last 365 days)")
    ax.set_ylabel("units / day")
    save(fig, path)


def plot_item_velocity(df: pd.DataFrame, path) -> None:
    last_year = df[df["d"] > config.LAST_DAY - 365]
    m = last_year.groupby("id", observed=True)["sales"].mean()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.logspace(np.log10(max(m.min(), 0.01)), np.log10(m.max()), 30)
    ax.hist(m, bins=bins, color=SERIES[0], edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ax.axvline(m.median(), color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(m.median(), ax.get_ylim()[1] * 0.95, f" median {m.median():.2f}",
            color=TEXT_2, fontsize=8, va="top")
    q1, q3 = m.quantile(0.25), m.quantile(0.75)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title(f"Half the items sell between {q1:.2f} and {q3:.2f} units a day")
    ax.set_xlabel("mean units sold per day per item (last 365 days, log scale)")
    ax.set_ylabel("items")
    save(fig, path)


def run(df: pd.DataFrame) -> pd.DataFrame:
    apply_style()
    out = config.RESULTS_DIR
    summary = summarise(df)
    summary.to_csv(out / "data_summary.csv", index=False)
    plot_daily_total(df, out / "eda_daily_total.png")
    plot_weekday(df, out / "eda_weekday.png")
    plot_item_velocity(df, out / "eda_item_velocity.png")
    return summary


if __name__ == "__main__":
    from src.data import cached_long

    print(run(cached_long()).to_string(index=False))
