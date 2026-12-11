"""Load the M5 files for one store x department into a tidy long table.

Output (one row per item per day):
    id, item_id, d (int day number), date, sales, sell_price,
    wm_yr_wk, wday, month, year, event_name_1, event_type_1,
    event_name_2, event_type_2, snap (SNAP day for the store's state)

Memory: the full sales file is ~30k rows x 1,947 columns. We read it in chunks
and keep only the rows for the chosen store/department, so peak memory stays
around 1 GB.
"""
from __future__ import annotations

import pandas as pd

from src import config

SALES_FILE = "sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"
ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _check_raw_files() -> None:
    missing = [f for f in (SALES_FILE, CALENDAR_FILE, PRICES_FILE)
               if not (config.RAW_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing M5 files in {config.RAW_DIR}: {missing}. Download them from "
            "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data "
            "(see README, 'Data')."
        )


def load_sales_wide(store_id: str = config.STORE_ID,
                    dept_id: str = config.DEPT_ID) -> pd.DataFrame:
    """Rows of sales_train_evaluation.csv for one store/department (wide)."""
    _check_raw_files()
    chunks = []
    for chunk in pd.read_csv(config.RAW_DIR / SALES_FILE, chunksize=5_000):
        sel = chunk[(chunk["store_id"] == store_id) & (chunk["dept_id"] == dept_id)]
        if len(sel):
            chunks.append(sel)
    wide = pd.concat(chunks, ignore_index=True)
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    wide[day_cols] = wide[day_cols].astype("int16")
    return wide


def load_calendar(state_id: str) -> pd.DataFrame:
    cal = pd.read_csv(config.RAW_DIR / CALENDAR_FILE, parse_dates=["date"])
    cal["d"] = cal["d"].str[2:].astype("int16")
    cal["snap"] = cal[f"snap_{state_id}"].astype("int8")
    keep = ["d", "date", "wm_yr_wk", "wday", "month", "year",
            "event_name_1", "event_type_1", "event_name_2", "event_type_2", "snap"]
    cal = cal[keep].copy()
    for c in ["wday", "month"]:
        cal[c] = cal[c].astype("int8")
    cal["year"] = cal["year"].astype("int16")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype("int32")
    return cal


def load_prices(store_id: str, item_ids: set[str]) -> pd.DataFrame:
    prices = pd.read_csv(config.RAW_DIR / PRICES_FILE,
                         dtype={"wm_yr_wk": "int32", "sell_price": "float32"})
    prices = prices[(prices["store_id"] == store_id) & prices["item_id"].isin(item_ids)]
    return prices[["item_id", "wm_yr_wk", "sell_price"]].reset_index(drop=True)


def load_long(store_id: str = config.STORE_ID,
              dept_id: str = config.DEPT_ID) -> pd.DataFrame:
    """Tidy long table for the chosen store/department.

    Days before an item's first recorded price are dropped: in M5 an item has no
    price before it is introduced in the store, so its zeros there are
    "not on shelf", not "no demand".
    """
    wide = load_sales_wide(store_id, dept_id)
    state_id = wide["state_id"].iloc[0]
    day_cols = [c for c in wide.columns if c.startswith("d_")]

    long = wide.melt(id_vars=["id", "item_id"], value_vars=day_cols,
                     var_name="d", value_name="sales")
    long["d"] = long["d"].str[2:].astype("int16")
    long["sales"] = long["sales"].astype("int16")

    cal = load_calendar(state_id)
    long = long.merge(cal, on="d", how="left")

    prices = load_prices(store_id, set(wide["item_id"]))
    long = long.merge(prices, on=["item_id", "wm_yr_wk"], how="left")

    long = long[long["sell_price"].notna()].copy()
    for c in ["id", "item_id", "event_name_1", "event_type_1",
              "event_name_2", "event_type_2"]:
        long[c] = long[c].astype("category")
    return long.sort_values(["id", "d"]).reset_index(drop=True)


def cached_long() -> pd.DataFrame:
    """Load from a parquet cache if present, else build it."""
    path = config.PROCESSED_DIR / f"{config.STORE_ID}_{config.DEPT_ID}_long.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = load_long()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df
