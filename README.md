# Forecast-to-Inventory: from demand forecasts to stocking decisions

Does a better demand forecast actually lead to better stocking decisions? This project
forecasts daily demand for 823 grocery items in one Walmart store, turns the forecasts
into reorder decisions, and replays 28 days of **actual** demand to measure stockouts,
inventory and cost.

**Results (28-day out-of-sample test, 823 items):**

* **The forecast matters (a modest, consistent gain).** With the reorder policy held fixed
  and at the same average inventory, using LightGBM forecasts instead of a seasonal-naive
  forecast gave **26.2% fewer stockout days** (95% CI 15.4–36.6%) and **15.6% fewer lost
  units** (95% CI 3.6–30.2%).
* **The policy matters more.** Replacing a rule-of-thumb reorder rule with a forecast-driven
  (s, S) policy cut **total inventory cost by 24.7%** (14.7–30.2% across lead-time and
  order-cost scenarios). Almost all of that comes from the policy design, not from the
  forecast model: on total cost, the three forecasts finish within 2% of each other.

![Service level vs inventory cost](results/service_vs_cost.png)

---

## 1. The business problem

A store manager has to decide every day, for every item, **whether to reorder and how
much**. Too little stock means empty shelves: the sale and its margin are lost. Too much
stock ties up cash and shelf space and, for food, risks spoilage. Forecasts are only
useful if they improve that trade-off.

This project asks two questions in business terms:

1. *Forecast effect:* for the same amount of inventory, does a better forecast reduce
   stockouts?
2. *Policy effect:* how much does a forecast-driven reorder policy save compared with a
   simple rule of thumb?

## 2. Data

[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
(Walmart, 2011-01-29 to 2016-05-22). To keep it laptop-sized, one store and one department
are used:

| | |
|---|---|
| Scope | store `CA_1`, department `FOODS_3` – **823 items**, 1,941 days |
| Rows | 1,280,182 item-days (from each item's first price onward); 42 MB in memory |
| Test window | **2016-04-25 to 2016-05-22** (d_1914–1941), 65,999 units sold |
| Sparsity | 41.4% of item-days have zero sales; median item sells 1.24 units/day |
| Demand types (Syntetos–Boylan, last year) | 490 intermittent, 165 smooth, 144 lumpy, 24 erratic |
| Weekly pattern | weekend days sell 52% more than Tue–Thu |

**Sales are not demand.** 156 of the 261 items that sell at least 2 units a day had at
least one run of 7 or more consecutive zero-sales days in the last year. For items that
normally sell every day, those are almost certainly stockouts. This dataset records only
what was sold, which matters for the limitations below.

Full summary: [`results/data_summary.csv`](results/data_summary.csv).

## 3. Method

```mermaid
flowchart LR
    A[M5 CSVs] --> B["data.py<br/>CA_1 x FOODS_3<br/>823 items, downcast dtypes"]
    B --> C["features.py<br/>lags >= 28 days, rolling means,<br/>calendar, SNAP, price"]
    C --> D["models.py<br/>seasonal naive | moving avg |<br/>LightGBM + P50/P90"]
    D --> E["evaluate.py<br/>RMSE, MAE, MASE, bias,<br/>quantile coverage"]
    D --> F["simulate.py<br/>safety stock from validation errors<br/>-> (s, S) and naive policies"]
    F --> G["day-by-day simulation<br/>on ACTUAL demand, lost sales"]
    G --> H["inventory_results.py<br/>fill rate vs cost, bootstrap CI,<br/>sensitivity"]
```

### Time-based split (no leakage)

```
... training (last 3 years) ...| tuning   | validation | test     |
                               | d1858-85 | d1886-1913 | d1914-41 |
                                 early      out-of-      scored
                                 stopping   sample       once
                                            errors ->
                                            safety stock
```

* Every sales-based feature is lagged by **at least 28 days**, so a single model
  forecasts the whole 28-day horizon from one forecast origin.
  [`tests/test_features.py`](tests/test_features.py) scrambles all sales after the
  origin and checks that no feature in the horizon changes.
* LightGBM is fitted three times per objective: the number of boosting rounds is chosen
  on the tuning window; a model trained up to d_1885 produces genuinely out-of-sample
  validation forecasts, which are used to size safety stock; the final model is trained
  up to d_1913 and scored on the test window.
* Prices and the event/SNAP calendar are treated as known in advance, as in the M5
  competition.

### Forecast models

| Model | Description |
|---|---|
| Seasonal naive | same weekday in the last observed week |
| Moving average | mean of the last 28 days, flat |
| LightGBM | one global model for all items; Tweedie objective; 27 features (lags 28–56, rolling means 7–112 days, weekday, month, events, SNAP, price relative to recent and maximum price, item age) |
| Quantile LightGBM | same features, P50 and P90 |

### Inventory simulation

For every item, day by day over 56 days. The validation window is a warm-up so the
arbitrary starting stock does not affect results; only the 28 test days are scored.

1. Receive orders due today.
2. Serve demand: `sold = min(stock, actual demand)`; the rest is **lost**.
3. After close, review the inventory position (on hand + on order) and order if the
   policy says so. Orders are on the shelf `L + 1` mornings later (lead time `L = 2`).

| Policy | Rule |
|---|---|
| Naive (as specified) | when stock position <= last week's sales, order one average week of sales |
| (s, S) + forecast | `s` = forecast demand over the next `L + 1` days + safety stock; `S = s + EOQ`. Safety stock = `z(service level) x std of the model's own 3-day forecast errors on the validation window` |

The (s, S) policy is run with seasonal-naive, moving-average and LightGBM forecasts. The
policy structure is identical, so differences come from the forecast alone. Curves
sweep the service level from 50% to 99.9% (naive: trigger 0.25x–2x).

### Assumptions (all in [`src/config.py`](src/config.py))

| Parameter | Value |
|---|---|
| Lead time | 2 days (sensitivity: 1, 4) |
| Review period | daily |
| Holding cost | 1% of item price per unit per day |
| Stockout cost | lost margin = 30% of price per unit not sold |
| Fixed ordering cost | $5 per order (sensitivity: $1, $10) – my assumption |
| Random seed | 42 (results are identical on rerun) |

## 4. Results

### Forecast accuracy (test window, 23,044 item-days)

| Model | RMSE | MAE | MASE | Bias (units/day) |
|---|---|---|---|---|
| Seasonal naive | 3.736 | 2.025 | 1.123 | −0.201 |
| Moving average (28 d) | 3.393 | 1.767 | 0.966 | −0.189 |
| **LightGBM** | **3.154** | **1.686** | **0.946** | −0.256 |

* LightGBM improves on seasonal naive by 15.6% (RMSE), 16.7% (MAE) and 15.8% (MASE), but
  on the moving average by only 7.0%, 4.6% and 2.1%.
* Its gain is concentrated in **smooth** items (MASE 0.786 vs 0.848 for the moving
  average); for the 491 **intermittent** items it is essentially a tie (0.989 vs 0.997).
  See [`forecast_metrics_by_class.csv`](results/forecast_metrics_by_class.csv).
* All models **under-forecast**: demand in the test window was 7.1% higher than in the
  previous 28 days. LightGBM forecast 60,096 units against 65,999 actual.
* The P90 forecast covered 87.55% of actual values (target 90%); P50 covered 52.0%.
* Rolling means over 56 and 112 days account for 64.6% of LightGBM's split gain. With lags
  of at least 28 days, the model behaves largely like a well-tuned average.

![Forecast vs actual](results/forecast_vs_actual.png)

### Inventory: policies at a common setting

Naive rule as specified, and the (s, S) policies at a 95% target service level:

| Policy | Fill rate | Stockout days | Lost units | Avg. inventory (units) | Orders | Holding | Ordering | Lost margin | **Total** |
|---|---|---|---|---|---|---|---|---|---|
| Naive rule | 95.3% | 631 | 3,086 | 18,258 | 4,598 | $12,893 | $22,990 | $2,780 | **$38,663** |
| (s, S) seasonal naive | 96.8% | 441 | 2,113 | 19,806 | 1,989 | $13,258 | $9,945 | $1,860 | **$25,063** |
| (s, S) moving avg | 96.1% | 546 | 2,573 | 18,176 | 2,045 | $12,121 | $10,225 | $2,296 | **$24,642** |
| (s, S) LightGBM | 96.3% | 466 | 2,458 | 17,816 | 2,100 | $11,828 | $10,500 | $2,085 | **$24,413** |

Costs are totals over the 28 test days. A "stockout day" is an item-day with unmet demand.
Rows are at the same *target* service level, not the same inventory. For a fair
comparison, see the next table.

![Cost breakdown](results/cost_breakdown.png)

### Headline comparisons

Comparisons are at **equal holding cost**, i.e. equal average inventory value. Values
are read off each policy's curve by linear interpolation. The 95% intervals come from
1,000 bootstrap resamples of the 823 items
([`headline_bootstrap_ci.csv`](results/headline_bootstrap_ci.csv)).

| Comparison | Stockout days | Lost units |
|---|---|---|
| **LightGBM vs seasonal naive, both (s, S) at 95%** | **−26.2%** (CI −36.6% to −15.4%) | **−15.6%** (CI −30.2% to −3.6%) |
| LightGBM vs seasonal naive, both (s, S) at 90% | −20.6% (CI −30.3% to −11.2%) | −13.2% (CI −25.2% to −2.4%) |
| LightGBM vs moving average, both (s, S) at 95% | −20.3% (CI −27.9% to −12.2%) | −10.4% (CI −23.2% to +2.8%) |
| LightGBM (s, S) vs naive rule as specified | −43.1% (CI −57.9% to −23.9%) | −37.3% (CI −64.6% to +3.7%) |

Cost-optimal setting of each policy (lowest holding + ordering + lost margin):

| Policy | Best setting | Fill rate | Total cost |
|---|---|---|---|
| (s, S) seasonal naive | 60% service level | 93.5% | $23,168 |
| (s, S) LightGBM | 70% service level | 93.5% | $23,332 |
| (s, S) moving avg | 60% service level | 91.7% | $23,491 |
| Naive rule | trigger 0.25x | 76.7% | $30,975 |

### Sensitivity ([`sensitivity.csv`](results/sensitivity.csv))

| Scenario | LightGBM vs seasonal naive (s, S) at 95%: stockout days | Total-cost saving, (s, S) LightGBM vs naive rule | LightGBM vs naive rule at equal holding cost: stockout days | Cheapest policy |
|---|---|---|---|---|
| Base (L = 2, $5/order) | −26.2% | 24.7% | −43.1% | (s, S) seasonal naive |
| Lead time 1 day | −22.7% | 22.9% | not comparable* | (s, S) LightGBM |
| Lead time 4 days | −15.4% | 21.2% | **+20.9%** | (s, S) moving avg |
| Order cost $1 | −22.3% | 14.7% | not comparable* | (s, S) LightGBM |
| Order cost $10 | −21.7% | 30.2% | **+37.1%** | (s, S) moving avg |

\* The naive rule's holding cost lies outside the LightGBM curve, and the code never
extrapolates.

## 5. What the results mean

* **A better forecast reduces stockouts at the same inventory, consistently but
  modestly.** Holding the policy fixed, LightGBM forecasts led to 15.4–26.2% fewer
  stockout days than seasonal-naive forecasts in every scenario tested. The improvement
  is larger in stockout days than in lost units, so it mostly helps the many small items.
* **The structure of the policy matters more than the model.** Forecast-driven (s, S)
  lowered total cost by 24.7% compared with the rule of thumb. The saving comes from
  fewer orders (EOQ lot sizes, counting stock already on order) and fewer lost sales,
  partly offset by holding more stock. Even a seasonal-naive forecast captures nearly
  all of it.
* **The "vs. naive at equal inventory" number is fragile.** The 43.1% figure the brief
  asked for is real in the base case but reverses with a 4-day lead time or a $10 order
  cost. The naive rule places 2.2x as many orders as (s, S) LightGBM, spending on ordering instead of inventory,
  so comparing holding cost alone is not neutral. I report it, but not as the headline.
* **Under these costs, high service is expensive.** At 1% of price per day, holding a
  unit for 30 days costs as much as its 30% margin, so the cost-optimal fill rate is only
  about 93.5%. Higher service targets are a business choice that costs money.

## 6. Limitations

* **Lost sales, and demand equals recorded sales.** Unmet demand is assumed to disappear
  (no backorders, no substitution). Historical stockouts make recorded sales understate
  true demand: 156 of 261 fast movers show week-long zero runs. That biases both the
  forecasts and the simulated demand downward.
* **One store, one department, one 28-day window** (late April to May 2016). The bootstrap
  captures variation across items, not across seasons or stores.
* **No supplier or operational constraints:** no supplier capacity limits, case packs,
  minimum order quantities, shelf-space limits or perishability; lead times are fixed and
  every order arrives in full.
* **Assumed costs.** Holding at 1%/day and $5 per order are assumptions; the sensitivity
  table shows which conclusions depend on them. Purchase cost, revenue and goodwill are
  not modelled.
* **Forecasts refresh every 28 days** (two origins). Daily re-forecasting would help all
  models, especially seasonal naive.
* **Safety stock assumes normally distributed errors**, estimated from 26 overlapping
  3-day windows per item. That is noisy, and intermittent demand is not normal. The
  service-level labels are targets, not achieved fill rates.
* **The naive rule is one interpretation** of the brief: it counts stock on order and
  orders one average week. Other variants would score differently.
* Christmas Day (store closed) is excluded from training targets and masked in features.

## 7. Reproduce

Requirements: Python 3.10+; tested with Python 3.13, pandas 3.0, LightGBM 4.7. A full run
takes about 2 minutes and peaked at 890 MB of RAM (measured), so it fits
comfortably on an 8 GB laptop.

```bash
pip install -r requirements.txt
```

Download the data (accept the competition rules on Kaggle first). With the Kaggle CLI:

```bash
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
```

```bash
unzip data/raw/m5-forecasting-accuracy.zip -d data/raw
```

Only `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` are used.

Run everything (writes all charts and tables in `results/`):

```bash
python -m src.run_all
```

Run the tests:

```bash
python -m pytest -q
```

The walkthrough notebook [`notebooks/01_walkthrough.ipynb`](notebooks/01_walkthrough.ipynb)
reruns the analysis step by step with explanations.

## 8. Repository structure

```
src/
  config.py             scope, split, model and cost parameters
  data.py               load one store x department (chunked, downcast)
  explore.py            data summary + EDA charts
  features.py           leakage-safe features
  models.py             seasonal naive, moving average, LightGBM (+ quantiles)
  evaluate.py           forecast metrics + forecast-vs-actual chart
  simulate.py           day-by-day lost-sales simulation, policies
  inventory_results.py  comparisons, bootstrap, sensitivity, charts
  plotting.py           shared chart style
  run_all.py            one command: python -m src.run_all
tests/                  no-leakage and simulator unit tests
notebooks/01_walkthrough.ipynb
results/                charts (PNG) and metrics (CSV)
```

## 9. Resume summary

> Built a demand-forecasting and inventory-simulation pipeline in Python on Walmart M5 data (823 SKUs). A global LightGBM model cut forecast MAE by 16.7% vs. a seasonal-naive baseline, and in a day-by-day (s, S) simulation on actual demand it gave 26.2% fewer stockout days at equal inventory (95% CI 15.4–36.6%).
> Showed that switching from a rule-of-thumb reorder policy to forecast-driven (s, S) reduced total inventory cost by 24.7% (14.7–30.2% across lead-time and order-cost scenarios), mostly through policy design rather than forecast accuracy.
