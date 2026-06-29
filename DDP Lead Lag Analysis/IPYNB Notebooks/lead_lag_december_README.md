# lead_lag_december.ipynb

## Project Overview

Lead-lag study on **NSE NIFTY-basket order-book data for December**, focused on the
Thermal Optimal Path (TOP) estimator and a Kalman-filtered time-varying hedge ratio. It
ingests raw NIFTY order-book files, builds aligned price series, and runs a thermal-optimal-path
search to recover the most likely lead-lag trajectory between instruments, scaling the analysis
up to a 60-day window. A Kalman-filter step estimates a slowly-varying β to track regime
changes in the lead-lag/hedge relationship over the month.

## Features

- **Order-book ingestion** (`process_nifty_orderbook`) for raw NIFTY-basket CSVs.
- **Thermal Optimal Path** (`thermal_optimal_path`) — recovers the most likely time-varying
  lead-lag path between two series.
- **Time-series grid plotting** (`plot_time_series_grid`) for multi-instrument visual
  inspection.
- **60-day analysis** — scales the TOP estimator across a full month of sessions.
- **Kalman filtering** (`apply_kalman_beta`) — dynamic, time-varying hedge-ratio / β estimation.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas
- **Statistics:** statsmodels (`coint`, OLS)
- **Plotting:** matplotlib (dates), seaborn
- **Utilities:** tqdm, csv, datetime
- **Data:** NSE NIFTY order-book CSVs (December sessions)

## Repository Structure

```
DDP Lead Lag Analysis/
└── IPYNB Notebooks/
    ├── lead_lag_december.ipynb       # ← this notebook
    └── lead_lag_december_README.md   # ← this file
    (NSE NIFTY order-book CSVs for December supplied separately)
```

Internal flow: Import Orderbook Data → Analysis (thermal optimal path, time-series grids) →
60-Day Analysis → Kalman Filtering (dynamic β).
