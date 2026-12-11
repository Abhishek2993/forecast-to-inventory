# Forecast-to-Inventory: from demand forecasts to stocking decisions

> **Status: work in progress.** Data loading is written; forecasting, inventory
> simulation and results are not yet implemented. No results are reported yet.

## Goal
Turn daily demand forecasts for ~800 grocery items (Walmart M5 data, store
`CA_1`, department `FOODS_3`) into reorder decisions, and measure, using actual
demand, whether better forecasts lead to fewer stockouts at the same inventory
cost.

## Data
Download from the Kaggle competition
[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
(accept the competition rules first) and place these files in `data/raw/`:

- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

The data is not included in this repository.

## Planned structure
```
src/
  config.py     # scope, horizon, train/valid/test split, cost assumptions
  data.py       # load one store x department into a tidy long table
  features.py   # lag / rolling / calendar / price features
  models.py     # seasonal naive, moving average, LightGBM (+ quantiles)
  simulate.py   # day-by-day inventory simulation, policies
  evaluate.py   # forecast + inventory metrics, charts
  run_all.py    # one-command reproduction: python -m src.run_all
notebooks/01_walkthrough.ipynb
results/        # charts (PNG) and metrics (CSV)
```
