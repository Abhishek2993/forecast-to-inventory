"""Central configuration: paths, scope, horizon and inventory-cost assumptions.

Every number that drives a result lives here so it can be changed in one place
and is visible in the README.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

SEED = 42

# --- Scope (keeps memory well under 8 GB) -----------------------------------
STORE_ID = "CA_1"
DEPT_ID = "FOODS_3"

# --- Forecast set-up ----------------------------------------------------------
HORIZON = 28  # days forecast ahead
# M5 "evaluation" file has d_1 .. d_1941. The last 28 days (d_1914..d_1941) are
# held out as the TEST period (used for both forecast scoring and the inventory
# simulation). The 28 days before that (d_1886..d_1913) are the VALIDATION
# period used for early stopping / model selection.
LAST_DAY = 1941
TEST_START = LAST_DAY - HORIZON + 1          # 1914
VALID_START = TEST_START - HORIZON           # 1886

# Forecast origins = last day of observed data at forecast time.
TUNE_ORIGIN = VALID_START - HORIZON - 1      # 1857: early stopping on d_1858..1885
VALID_ORIGIN = VALID_START - 1               # 1885: out-of-sample forecasts for d_1886..1913
TEST_ORIGIN = TEST_START - 1                 # 1913: final forecasts for d_1914..1941

TRAIN_HISTORY_DAYS = 3 * 365  # training rows: the 3 years before each origin
MA_WINDOW = 28  # moving-average baseline window (days)
QUANTILES = (0.5, 0.9)

LGB_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "max_bin": 255,
    "num_threads": 4,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
    "seed": SEED,
}
MAX_ROUNDS = 2000
EARLY_STOPPING = 100


@dataclass(frozen=True)
class InventoryParams:
    lead_time_days: int = 2
    review_period_days: int = 1          # daily review
    holding_cost_rate: float = 0.01      # per unit per day, as fraction of price
    margin_rate: float = 0.30            # lost margin per unit of lost sales
    fixed_order_cost: float = 5.0        # $ per order placed (assumption)
    service_levels: tuple[float, ...] = field(
        default=(0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999)
    )


INVENTORY = InventoryParams()

# Naive policy sweep: reorder when stock position <= multiplier x last week's sales.
NAIVE_TRIGGER_MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
NAIVE_DEFAULT_MULTIPLIER = 1.0            # the policy as specified
REPORT_SERVICE_LEVELS = (0.90, 0.95, 0.99)  # highlighted on charts / tables
