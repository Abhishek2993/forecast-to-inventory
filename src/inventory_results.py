"""Part 3: inventory results - headline numbers, bootstrap intervals, charts.

"Inventory cost" on the comparison axis = HOLDING cost over the 28 test days
(1% of price per unit per day), i.e. proportional to average inventory value.
Ordering and stockout costs are reported separately in the cost breakdown.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.plotting import NEUTRAL, SERIES, TEXT, TEXT_2, apply_style, save
from src.simulate import POLICY_LABELS, interpolate_at

COLORS = {"ss_lgbm": SERIES[0], "ss_seasonal_naive": SERIES[1],
          "ss_moving_avg": SERIES[2], "naive": NEUTRAL}
SHORT = {"ss_lgbm": "(s,S) LightGBM", "ss_seasonal_naive": "(s,S) seasonal naive",
         "ss_moving_avg": "(s,S) moving avg", "naive": "Naive rule"}
Y = ("lost_units", "stockout_days", "fill_rate")


def _pct_change(new: float, base: float) -> float:
    return 100.0 * (new - base) / base


def compare_at_equal_holding(results: pd.DataFrame, base_policy: str, base_level: float,
                             other: str) -> dict | None:
    base = results[(results["policy"] == base_policy) & (results["level"] == base_level)].iloc[0]
    got = interpolate_at(results[results["policy"] == other], "holding_cost",
                         base["holding_cost"], Y)
    if got is None:
        return None
    return {
        "base": f"{base_policy}@{base_level}", "other": other,
        "holding_cost": base["holding_cost"],
        "base_lost_units": base["lost_units"], "other_lost_units": got["lost_units"],
        "lost_units_change_pct": _pct_change(got["lost_units"], base["lost_units"]),
        "base_stockout_days": base["stockout_days"], "other_stockout_days": got["stockout_days"],
        "stockout_days_change_pct": _pct_change(got["stockout_days"], base["stockout_days"]),
        "base_fill_rate": base["fill_rate"], "other_fill_rate": got["fill_rate"],
    }


def compare_at_equal_fill(results: pd.DataFrame, base_policy: str, base_level: float,
                          other: str) -> dict | None:
    base = results[(results["policy"] == base_policy) & (results["level"] == base_level)].iloc[0]
    got = interpolate_at(results[results["policy"] == other], "fill_rate",
                         base["fill_rate"], ("holding_cost",))
    if got is None:
        return None
    return {"base": f"{base_policy}@{base_level}", "other": other,
            "fill_rate": base["fill_rate"], "base_holding_cost": base["holding_cost"],
            "other_holding_cost": got["holding_cost"],
            "holding_cost_change_pct": _pct_change(got["holding_cost"], base["holding_cost"])}


def headline_tables(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    naive = ("naive", config.NAIVE_DEFAULT_MULTIPLIER)
    eq_cost, eq_fill = [], []
    for other in ("ss_seasonal_naive", "ss_moving_avg", "ss_lgbm"):
        eq_cost.append(compare_at_equal_holding(results, *naive, other))
        eq_fill.append(compare_at_equal_fill(results, *naive, other))
    # Forecast effect alone: same (s,S) structure, seasonal naive vs LightGBM
    for a in config.REPORT_SERVICE_LEVELS:
        eq_cost.append(compare_at_equal_holding(results, "ss_seasonal_naive", a, "ss_lgbm"))
        eq_cost.append(compare_at_equal_holding(results, "ss_moving_avg", a, "ss_lgbm"))
    return (pd.DataFrame([r for r in eq_cost if r is not None]),
            pd.DataFrame([r for r in eq_fill if r is not None]))


# --- Bootstrap over items ------------------------------------------------------
def _curve(per_item: dict, policy: str, w: np.ndarray) -> pd.DataFrame:
    rows = []
    for (pol, level), items in per_item.items():
        if pol != policy:
            continue
        t = {c: float(w @ items[c].to_numpy()) for c in
             ("holding_cost", "lost_units", "stockout_days", "sold", "demand")}
        t["fill_rate"] = t["sold"] / t["demand"]
        rows.append({"policy": pol, "level": level, **t})
    return pd.DataFrame(rows)


def bootstrap(per_item: dict, comparisons, n_boot: int = 1000,
              seed: int = config.SEED) -> pd.DataFrame:
    """Resample items with replacement; recompute each equal-holding-cost
    comparison. Returns percentile 95% intervals of the % changes."""
    n = len(next(iter(per_item.values())))
    rng = np.random.default_rng(seed)
    policies = sorted({p for p, _ in per_item})
    out = {c: {"lost": [], "days": []} for c in comparisons}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        res = pd.concat([_curve(per_item, p, w) for p in policies], ignore_index=True)
        for c in comparisons:
            r = compare_at_equal_holding(res, *c)
            if r is not None:
                out[c]["lost"].append(r["lost_units_change_pct"])
                out[c]["days"].append(r["stockout_days_change_pct"])
    rows = []
    for (bp, bl, other), v in out.items():
        lost, days = np.array(v["lost"]), np.array(v["days"])
        rows.append({"base": f"{bp}@{bl}", "other": other, "valid_resamples": len(lost),
                     "lost_units_change_pct_ci_low": np.percentile(lost, 2.5),
                     "lost_units_change_pct_ci_high": np.percentile(lost, 97.5),
                     "stockout_days_change_pct_ci_low": np.percentile(days, 2.5),
                     "stockout_days_change_pct_ci_high": np.percentile(days, 97.5)})
    return pd.DataFrame(rows)


# --- Charts ---------------------------------------------------------------------
def plot_service_vs_cost(results: pd.DataFrame, path) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5.6))
    order = ["naive", "ss_seasonal_naive", "ss_moving_avg", "ss_lgbm"]
    for pol in order:
        c = results[results["policy"] == pol].sort_values("holding_cost")
        x, y = c["holding_cost"] / 1000, c["fill_rate"] * 100
        ls = "--" if pol == "naive" else "-"
        ax.plot(x, y, ls, color=COLORS[pol], linewidth=2, marker="o", markersize=5,
                label=POLICY_LABELS[pol], zorder=3)
    # Highlight specified points
    nd = results[(results["policy"] == "naive")
                 & (results["level"] == config.NAIVE_DEFAULT_MULTIPLIER)].iloc[0]
    ax.scatter(nd["holding_cost"] / 1000, nd["fill_rate"] * 100, s=160, facecolors="none",
               edgecolors=TEXT, linewidths=1.5, zorder=4)
    ax.annotate("naive as specified\n(stock <= last week's sales)",
                (nd["holding_cost"] / 1000, nd["fill_rate"] * 100), xytext=(12, -34),
                textcoords="offset points", fontsize=8, color=TEXT_2,
                arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))
    ax.axvline(nd["holding_cost"] / 1000, color=TEXT_2, lw=0.8, ls=":", zorder=1)
    lg = results[(results["policy"] == "ss_lgbm")
                 & results["level"].isin(config.REPORT_SERVICE_LEVELS)]
    for _, r in lg.iterrows():
        ax.annotate(f"{r['level']:.0%}", (r["holding_cost"] / 1000, r["fill_rate"] * 100),
                    xytext=(-4, 8), textcoords="offset points", fontsize=8,
                    color=COLORS["ss_lgbm"], ha="right")
    ax.set_xlabel("Holding cost over the 28-day test window ($ thousand)  -  "
                  "proportional to average inventory")
    ax.set_ylabel("Fill rate (% of demand served from stock)")
    ax.set_title("Service level vs. inventory cost, 823 items, store CA_1 (actual demand)")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_xlim(0, results["holding_cost"].max() / 1000 * 1.05)
    y_floor = 88.0
    hidden = results[results["fill_rate"] * 100 < y_floor]
    ax.set_ylim(y_floor, 98.5)
    for _, r in hidden.iterrows():
        ax.annotate(f"naive x{r['level']:g} (below axis):\n{r['fill_rate']:.1%} fill, "
                    f"${r['holding_cost'] / 1000:.1f}k", (r["holding_cost"] / 1000, y_floor),
                    xytext=(-4, 14), textcoords="offset points", fontsize=8, color=TEXT_2,
                    ha="right", arrowprops=dict(arrowstyle="->", color=TEXT_2, lw=0.8))
    ax.legend(loc="lower right")
    ax.text(0, -0.16, "Curves sweep safety stock (service level 50-99.9%) for (s,S) policies and the "
            "reorder trigger (0.25x-2x) for the naive rule.\nLabels on the LightGBM curve = "
            "target cycle service level. Lead time 2 days, daily review, lost sales.",
            transform=ax.transAxes, fontsize=8, color=TEXT_2, va="top")
    save(fig, path)


def plot_cost_breakdown(results: pd.DataFrame, path, level: float = 0.95) -> pd.DataFrame:
    apply_style()
    pick = [("naive", config.NAIVE_DEFAULT_MULTIPLIER), ("ss_seasonal_naive", level),
            ("ss_moving_avg", level), ("ss_lgbm", level)]
    rows = pd.concat([results[(results["policy"] == p) & (results["level"] == lv)]
                      for p, lv in pick])
    labels = [f"{SHORT[p]}\n" + ("trigger x1.0" if p == "naive" else f"service level {lv:.0%}")
              for p, lv in pick]
    comps = [("holding_cost", "Holding"), ("ordering_cost", "Ordering"),
             ("stockout_cost", "Stockout (lost margin)")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = np.zeros(len(rows))
    for i, (col, name) in enumerate(comps):
        vals = rows[col].to_numpy() / 1000
        ax.barh(labels, vals, left=left, color=SERIES[i], label=name, height=0.55,
                edgecolor="white", linewidth=2)
        left += vals
    for yi, tot in enumerate(left):
        ax.text(tot, yi, f"  ${tot:,.1f}k", va="center", fontsize=9, color=TEXT)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_xlabel("Cost over the 28-day test window ($ thousand)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    ax.set_title("Where the cost comes from", pad=28)
    ax.set_xlim(0, left.max() * 1.15)
    save(fig, path)
    return rows


def min_total_cost(results: pd.DataFrame) -> pd.DataFrame:
    """Cheapest setting of each policy (holding + ordering + lost margin)."""
    idx = results.groupby("policy")["total_cost"].idxmin()
    cols = ["policy", "parameter", "level", "fill_rate", "stockout_days", "holding_cost",
            "ordering_cost", "stockout_cost", "total_cost"]
    return results.loc[idx, cols].sort_values("total_cost").reset_index(drop=True)


def sensitivity(inp, scenarios: dict) -> pd.DataFrame:
    """Re-run the headline comparisons under alternative assumptions."""
    from src.simulate import run_policies

    rows = []
    for name, params in scenarios.items():
        res, _ = run_policies(inp, params)
        mtc = min_total_cost(res).set_index("policy")["total_cost"]
        row = {"scenario": name, "lead_time_days": params.lead_time_days,
               "fixed_order_cost": params.fixed_order_cost,
               "holding_cost_rate": params.holding_cost_rate}
        for base, lvl in (("naive", config.NAIVE_DEFAULT_MULTIPLIER), ("ss_seasonal_naive", 0.95)):
            r = compare_at_equal_holding(res, base, lvl, "ss_lgbm")
            tag = "vs_naive" if base == "naive" else "vs_snaive95"
            row[f"lgbm_lost_units_pct_{tag}"] = None if r is None else r["lost_units_change_pct"]
            row[f"lgbm_stockout_days_pct_{tag}"] = None if r is None else r["stockout_days_change_pct"]
        for pol in ("naive", "ss_seasonal_naive", "ss_moving_avg", "ss_lgbm"):
            row[f"min_total_cost_{pol}"] = mtc[pol]
        row["lgbm_total_cost_saving_vs_naive_pct"] = 100 * (1 - mtc["ss_lgbm"] / mtc["naive"])
        row["cheapest_policy"] = mtc.idxmin()
        rows.append(row)
    return pd.DataFrame(rows)
