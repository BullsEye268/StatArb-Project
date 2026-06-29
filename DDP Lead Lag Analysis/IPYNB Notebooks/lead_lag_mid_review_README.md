# lead_lag_mid_review.ipynb

## Project Overview

Consolidated **mid-review notebook** that brings the project's main lead-lag estimators
together on a common tick-data set for side-by-side comparison. It loads the raw tick data,
builds a standardised log-return price matrix, and runs three estimators end-to-end — the
Lévy-area signed-area measure, optimal-cluster-path Dynamic Time Warping (OCP-DTW), and the
Thermal Optimal Path (TOP) — each producing a pairwise lead-lag matrix, before a final
analysis section reconciles their rankings. This was the snapshot prepared for the mid-term
project review.

## Features

- **Tick-data loading & price matrix** (`build_price_matrix`, `standardized_log_returns`,
  `get_selected_dates`) over a chosen set of dates.
- **Lévy area estimator** (`levy_area`, `build_lead_lag_matrix`, `run_levy_area`) producing a
  pairwise lead-lag matrix.
- **OCP Dynamic Time Warping** (`dynamic_time_warping`, `prepare_series`, `run_ocp_dtw`).
- **Thermal Optimal Path** (`thermal_optimal_path`, `run_thermal_algo`).
- **Final analysis** — cross-estimator comparison of leadership rankings.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas, SciPy (`spatial.distance.cdist`, `stats.norm`)
- **ML utilities:** scikit-learn (`StandardScaler`)
- **Plotting:** matplotlib, seaborn
- **Utilities:** tqdm, itertools, datetime, os
- **Data:** NSE tick CSVs (multi-instrument, multi-date)

## Repository Structure

```
DDP Lead Lag Analysis/
└── IPYNB Notebooks/
    ├── lead_lag_mid_review.ipynb       # ← this notebook
    └── lead_lag_mid_review_README.md   # ← this file
    (NSE tick CSVs supplied separately)
```

Internal flow: Load the Tick Data → Lévy Area → OCP-DTW → Thermal → Final Analysis.

> Largest notebook in the folder (embedded review figures). Sister exploratory notebooks:
> `lead_lag_trials.ipynb`, `lead_lag_1min_NASDAQ.ipynb`, `lead_lag_5min_NASDAQ.ipynb`.
