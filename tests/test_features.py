"""No-leakage check: features for the 28 days after a forecast origin must not
depend on any sales observed after that origin."""
import numpy as np
import pandas as pd

from src import config
from src.features import FEATURES, build_features, horizon_rows


def _toy_long(n_items: int = 3, n_days: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_items):
        for d, date in enumerate(dates, start=1):
            rows.append({
                "id": f"ITEM_{i}_CA_1", "item_id": f"ITEM_{i}", "d": d, "date": date,
                "sales": int(rng.poisson(2 + i)), "wday": date.dayofweek, "month": date.month,
                "event_name_1": None, "event_type_1": None, "snap": int(d % 3 == 0),
                "sell_price": 1.0 + 0.1 * (d // 30),
            })
    df = pd.DataFrame(rows)
    for c in ["id", "item_id", "event_name_1", "event_type_1"]:
        df[c] = df[c].astype("category")
    return df


def test_features_do_not_use_sales_after_origin():
    df = _toy_long()
    origin = 150
    scrambled = df.copy()
    after = scrambled["d"] > origin
    scrambled.loc[after, "sales"] = 999  # nonsense future values

    a = horizon_rows(build_features(df), origin)[FEATURES].reset_index(drop=True)
    b = horizon_rows(build_features(scrambled), origin)[FEATURES].reset_index(drop=True)
    assert len(a) == 3 * config.HORIZON
    pd.testing.assert_frame_equal(a, b)


def test_scrambling_is_detected_beyond_horizon():
    """Sanity check of the test itself: one day past the horizon must change."""
    df = _toy_long()
    origin = 150
    scrambled = df.copy()
    scrambled.loc[scrambled["d"] > origin, "sales"] = 999
    a = build_features(df)
    b = build_features(scrambled)
    day = origin + config.HORIZON + 1
    assert not a.loc[a["d"] == day, "lag_28"].equals(b.loc[b["d"] == day, "lag_28"])
