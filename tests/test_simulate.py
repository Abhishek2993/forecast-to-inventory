"""Hand-checked cases for the inventory simulator."""
import numpy as np

from src import config
from src.simulate import (SimInputs, SsPolicy, NaivePolicy, protection_demand,
                          score, simulate)

DAYS = np.arange(config.VALID_START, config.LAST_DAY + 1)


def _inputs(demand_row, forecast_row=None):
    T = len(demand_row)
    f = np.zeros((1, T)) if forecast_row is None else np.asarray([forecast_row], float)
    return SimInputs(ids=np.array(["A"]), days=DAYS[:T],
                     demand=np.asarray([demand_row], float),
                     price=np.full((1, T), 10.0), forecasts={"m": f},
                     hist_mean=np.array([0.0]), hist_last7=np.zeros((1, 7)))


def test_order_arrives_after_lead_time_and_unmet_demand_is_lost():
    inp = _inputs([1, 1, 1, 1, 1, 1])
    policy = SsPolicy(s=np.zeros((1, 6)), S=np.full((1, 6), 3.0))
    p = config.InventoryParams(lead_time_days=2)
    r = simulate(inp, policy, p)
    # day 0: empty shelf, order 3 after close -> on the shelf on the morning of day 3
    np.testing.assert_array_equal(r.lost[0], [1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(r.on_hand[0], [0, 0, 0, 2, 1, 0])
    np.testing.assert_array_equal(r.order_qty[0], [3, 0, 0, 0, 0, 3])


def test_naive_counts_stock_on_order_and_orders_fixed_quantity():
    inp = _inputs([2, 2, 2, 2])
    inp.hist_last7[:] = 1                      # 7 units sold last week
    r = simulate(inp, NaivePolicy(Q=np.array([10.0]), multiplier=1.0),
                 config.InventoryParams(lead_time_days=2))
    # day 0: IP 0 <= 7 -> order 10; days 1-2: IP 10 > trigger -> no new order
    np.testing.assert_array_equal(r.order_qty[0], [10, 0, 0, 0])
    np.testing.assert_array_equal(r.on_hand[0], [0, 0, 0, 8])


def test_forecasts_are_only_used_when_available():
    inp = _inputs(np.zeros(len(DAYS)), forecast_row=DAYS.astype(float))
    pd_ = protection_demand(inp, "m", horizon=3)
    col = {d: j for j, d in enumerate(DAYS)}
    # end of d_1912: d_1913 is known (origin 1885 covers it); 1914/1915 are not,
    # so the same weekday one week earlier (1907/1908) is used.
    assert pd_[0, col[1912]] == 1913 + 1907 + 1908
    # end of d_1913: the new origin's forecasts for 1914..1916 are available
    assert pd_[0, col[1913]] == 1914 + 1915 + 1916
    # end of d_1940: 1942/1943 lie beyond the data -> 1935/1936
    assert pd_[0, col[1940]] == 1941 + 1935 + 1936


def test_score_counts_test_window_only():
    T = len(DAYS)
    demand = np.ones(T)
    inp = _inputs(demand)
    r = simulate(inp, SsPolicy(np.full((1, T), -1.0), np.zeros((1, T))))  # never orders
    m = score(inp, r)
    assert m["lost_units"] == config.HORIZON          # only the 28 test days count
    assert m["fill_rate"] == 0.0
    assert m["ordering_cost"] == 0.0
