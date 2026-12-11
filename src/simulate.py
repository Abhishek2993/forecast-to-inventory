"""Day-by-day inventory simulation with lost sales.

Timeline (one store, every item simulated in parallel as a numpy vector):

  * Simulated days: the validation window d_1886..1913 (28-day warm-up, not
    scored) followed by the test window d_1914..1941 (scored). The warm-up
    makes the result independent of the arbitrary starting stock.
  * Demand = ACTUAL daily unit sales of that day. Unmet demand is lost.
  * Each day t:
        1. receive orders due today
        2. serve demand: sold = min(on hand, demand), lost = demand - sold
        3. after close, review the inventory position IP = on hand + on order
        4. if the policy says so, place an order; it is on the shelf on the
           morning of day t + L + 1 (L = lead time in days)
  * An order placed on day t is the last chance to influence stock until the
    next order arrives on day t + L + 2, so each order must cover demand on
    days t+1 .. t+L+1, i.e. L + R days with daily review (R = 1).

Forecasts are used only as they would have been available at the time:
forecasts made at the origin d_1885 cover d_1886..1913 and those made at
d_1913 cover d_1914..1941. A day beyond the latest origin's horizon takes the
same weekday's forecast one week earlier.
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from src import config

SIM_START = config.VALID_START          # d_1886 (warm-up starts)
SIM_END = config.LAST_DAY               # d_1941
SCORE_START = config.TEST_START         # d_1914


# --- Inputs -----------------------------------------------------------------
@dataclass
class SimInputs:
    ids: np.ndarray            # (n,) item ids
    days: np.ndarray           # (T,) day numbers SIM_START..SIM_END
    demand: np.ndarray         # (n, T) actual unit sales
    price: np.ndarray          # (n, T) sell price
    forecasts: dict            # model -> (n, T) forecast for that day, as made at its origin
    hist_mean: np.ndarray      # (n,) mean daily sales over the 28 days before SIM_START
    hist_last7: np.ndarray     # (n, 7) sales on the 7 days before SIM_START


def build_inputs(fc: pd.DataFrame, history: pd.DataFrame,
                 models=("seasonal_naive", "moving_avg", "lgbm")) -> SimInputs:
    fc = fc.sort_values(["id", "d"])

    def wide(col):
        return fc.pivot(index="id", columns="d", values=col).sort_index()

    demand = wide("sales")
    ids = demand.index.to_numpy()
    days = demand.columns.to_numpy()
    assert days[0] == SIM_START and days[-1] == SIM_END and len(days) == SIM_END - SIM_START + 1

    pre = history[(history["d"] < SIM_START) & (history["d"] >= SIM_START - 28)]
    pre = pre.pivot(index="id", columns="d", values="sales").reindex(ids).fillna(0)
    return SimInputs(
        ids=ids, days=days,
        demand=demand.to_numpy(dtype=float),
        price=wide("sell_price").to_numpy(dtype=float),
        forecasts={m: wide(m).to_numpy(dtype=float) for m in models},
        hist_mean=pre.to_numpy().mean(axis=1),
        hist_last7=pre.to_numpy()[:, -7:],
    )


def protection_demand(inp: SimInputs, model: str, horizon: int) -> np.ndarray:
    """(n, T): forecast demand over days t+1..t+horizon, as known at the end of day t."""
    f = inp.forecasts[model]
    T = len(inp.days)
    day_to_col = {d: j for j, d in enumerate(inp.days)}
    out = np.zeros((f.shape[0], T))
    for j, d in enumerate(inp.days):
        origin = config.TEST_ORIGIN if d >= config.TEST_ORIGIN else config.VALID_ORIGIN
        for k in range(1, horizon + 1):
            u = d + k
            while u > origin + config.HORIZON:       # beyond this origin's horizon
                u -= 7
            out[:, j] += f[:, day_to_col[u]]
    return out


def safety_stock_sigma(inp: SimInputs, model: str, horizon: int) -> np.ndarray:
    """Per-item std of the `horizon`-day summed forecast error on the
    validation window (out-of-sample forecasts made at d_1885)."""
    valid = inp.days <= config.VALID_ORIGIN + config.HORIZON
    err = inp.demand[:, valid] - inp.forecasts[model][:, valid]
    kernel = np.ones(horizon)
    sums = np.array([np.convolve(e, kernel, mode="valid") for e in err])
    return sums.std(axis=1, ddof=1)


def eoq(inp: SimInputs, p: config.InventoryParams) -> np.ndarray:
    """Economic order quantity per item from pre-simulation demand and price."""
    D = inp.hist_mean
    h = p.holding_cost_rate * inp.price[:, 0]
    q = np.sqrt(2 * D * p.fixed_order_cost / np.maximum(h, 1e-9))
    return np.maximum(np.ceil(q), 1)


# --- Policies ---------------------------------------------------------------
class SsPolicy:
    """(s, S): if IP <= s_t, order up to S_t."""

    def __init__(self, s: np.ndarray, S: np.ndarray):
        self.s, self.S = s, S

    def order(self, t, ip, sold_recent):
        need = ip <= self.s[:, t]
        return np.where(need, np.ceil(np.maximum(self.S[:, t] - ip, 0)), 0.0)


class NaivePolicy:
    """Order a fixed quantity Q when IP <= multiplier x (units sold in the last 7 days)."""

    def __init__(self, Q: np.ndarray, multiplier: float):
        self.Q, self.m = Q, multiplier

    def order(self, t, ip, sold_recent):
        trigger = self.m * sold_recent.sum(axis=1)
        return np.where(ip <= trigger, self.Q, 0.0)


def make_ss_policy(inp: SimInputs, model: str, service_level: float,
                   p: config.InventoryParams = config.INVENTORY) -> SsPolicy:
    H = p.lead_time_days + p.review_period_days
    z = NormalDist().inv_cdf(service_level)
    ss = np.maximum(z * safety_stock_sigma(inp, model, H), 0)
    s = protection_demand(inp, model, H) + ss[:, None]
    S = s + eoq(inp, p)[:, None]
    return SsPolicy(s, S)


def make_naive_policy(inp: SimInputs, multiplier: float) -> NaivePolicy:
    Q = np.maximum(np.ceil(7 * inp.hist_mean), 1)   # one average week of sales
    return NaivePolicy(Q, multiplier)


# --- Simulation ---------------------------------------------------------------
@dataclass
class SimResult:
    on_hand: np.ndarray   # (n, T) end-of-day stock
    sold: np.ndarray
    lost: np.ndarray
    order_qty: np.ndarray


def simulate(inp: SimInputs, policy, p: config.InventoryParams = config.INVENTORY) -> SimResult:
    n, T = inp.demand.shape
    L = p.lead_time_days
    pipeline = np.zeros((n, T + L + 2))
    on_hand = np.ceil(7 * inp.hist_mean)              # same start for every policy
    sold_recent = inp.hist_last7.astype(float).copy()  # observed sales, last 7 days
    res = SimResult(*(np.zeros((n, T)) for _ in range(4)))

    for t in range(T):
        on_hand = on_hand + pipeline[:, t]
        d = inp.demand[:, t]
        sold = np.minimum(on_hand, d)
        on_hand = on_hand - sold
        sold_recent = np.column_stack([sold_recent[:, 1:], sold])
        ip = on_hand + pipeline[:, t + 1:].sum(axis=1)
        q = policy.order(t, ip, sold_recent)
        pipeline[:, t + L + 1] += q
        res.on_hand[:, t], res.sold[:, t], res.lost[:, t], res.order_qty[:, t] = on_hand, sold, d - sold, q
    return res


def score_items(inp: SimInputs, res: SimResult,
                p: config.InventoryParams = config.INVENTORY) -> pd.DataFrame:
    """Per-item totals over the scored (test) days only."""
    k = inp.days >= SCORE_START
    price = inp.price[:, k]
    demand, sold, lost, oh = inp.demand[:, k], res.sold[:, k], res.lost[:, k], res.on_hand[:, k]
    orders = res.order_qty[:, k] > 0
    return pd.DataFrame({
        "id": inp.ids,
        "demand": demand.sum(axis=1),
        "sold": sold.sum(axis=1),
        "lost_units": lost.sum(axis=1),
        "stockout_days": (lost > 0).sum(axis=1),
        "inventory_units": oh.sum(axis=1),             # unit-days held
        "inventory_value": (oh * price).sum(axis=1),   # $-days held
        "orders": orders.sum(axis=1),
        "holding_cost": (p.holding_cost_rate * price * oh).sum(axis=1),
        "stockout_cost": (p.margin_rate * price * lost).sum(axis=1),
        "ordering_cost": p.fixed_order_cost * orders.sum(axis=1),
    })


def aggregate(items: pd.DataFrame, n_days: int = config.HORIZON) -> dict:
    t = items.drop(columns="id").sum()
    return {
        "fill_rate": float(t["sold"] / t["demand"]),
        "lost_units": float(t["lost_units"]),
        "stockout_days": int(t["stockout_days"]),
        "items_with_stockout": int((items["stockout_days"] > 0).sum()),
        "avg_inventory_units": float(t["inventory_units"] / n_days),
        "avg_inventory_value": float(t["inventory_value"] / n_days),
        "orders": int(t["orders"]),
        "holding_cost": float(t["holding_cost"]),
        "stockout_cost": float(t["stockout_cost"]),
        "ordering_cost": float(t["ordering_cost"]),
        "total_cost": float(t["holding_cost"] + t["stockout_cost"] + t["ordering_cost"]),
    }


def score(inp: SimInputs, res: SimResult, p: config.InventoryParams = config.INVENTORY) -> dict:
    return aggregate(score_items(inp, res, p))


POLICY_LABELS = {
    "naive": "Naive (fixed qty when stock <= last week's sales)",
    "ss_seasonal_naive": "(s, S) + seasonal-naive forecast",
    "ss_moving_avg": "(s, S) + moving-average forecast",
    "ss_lgbm": "(s, S) + LightGBM forecast",
}


def run_policies(inp: SimInputs, p: config.InventoryParams = config.INVENTORY
                 ) -> tuple[pd.DataFrame, dict]:
    """Simulate every policy/level. Returns (summary table, per-item tables)."""
    rows, per_item = [], {}

    def add(policy, parameter, level, pol):
        items = score_items(inp, simulate(inp, pol, p), p)
        per_item[(policy, level)] = items
        rows.append({"policy": policy, "parameter": parameter, "level": level,
                     **aggregate(items)})

    for m in config.NAIVE_TRIGGER_MULTIPLIERS:
        add("naive", "trigger_multiplier", m, make_naive_policy(inp, m))
    for model in inp.forecasts:
        for a in p.service_levels:
            add(f"ss_{model}", "service_level", a, make_ss_policy(inp, model, a, p))
    return pd.DataFrame(rows), per_item


def interpolate_at(curve: pd.DataFrame, x_col: str, x: float, y_cols) -> dict | None:
    """Linear interpolation along a policy curve; None outside it (no extrapolation)."""
    c = curve.sort_values(x_col)
    xs = c[x_col].to_numpy()
    if len(xs) < 2 or not (xs.min() <= x <= xs.max()) or not np.all(np.diff(xs) > 0):
        return None
    return {y: float(np.interp(x, xs, c[y].to_numpy())) for y in y_cols}
