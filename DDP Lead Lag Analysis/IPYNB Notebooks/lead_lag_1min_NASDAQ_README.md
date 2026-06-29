# lead_lag_1min_NASDAQ.ipynb

## Project Overview

Lead-lag detection on **NASDAQ equities sampled at 1-minute intervals**. The notebook loads a
folder of price series and compares several lead-lag / leadership estimators — a Lévy-area
signed-area measure, optimal-cluster-path Dynamic Time Warping (OCP-DTW), and the **ADLMLR**
(Asymmetric Dynamic Logistic Multiple Linear Regression) leader–lagger classifier — to rank
which names lead which within a cluster. It serves as the medium-frequency counterpart to the
NSE order-book studies, using a coarser 1-minute grid.

## Features

- **Folder data loader** (`load_csv_data_from_folder`) for multi-symbol NASDAQ CSVs.
- **Lévy area estimator** (`calculate_levy_area`) — signed enclosed area between two paths as a
  lead-lag indicator.
- **OCP Dynamic Time Warping** (`dynamic_time_warping`, `prepare_series`) for non-linear
  temporal alignment.
- **ADLMLR model** — full `ADLMLR` class (log-likelihood, `fit`, `predict_proba`, `predict`)
  with leader–lagger identification and cluster generation.
- **Final aggregation** — lagged-metric computation and `analyseMetrics` to summarise rankings.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas
- **Statistics:** statsmodels (`coint`, OLS via `statsmodels.api`)
- **Plotting:** matplotlib (dates), seaborn
- **Utilities:** tqdm, csv
- **Data:** NASDAQ 1-minute price CSVs (one file per symbol)

## Repository Structure

```
DDP Lead Lag Analysis/
└── IPYNB Notebooks/
    ├── lead_lag_1min_NASDAQ.ipynb       # ← this notebook
    └── lead_lag_1min_NASDAQ_README.md   # ← this file
    (NASDAQ 1-minute CSV folder supplied separately)
```

Internal flow: data load → Lévy area → OCP-DTW → ADLMLR (clusters, fit, predict) → Final
(lagged metrics, `analyseMetrics`).

> Sister notebooks at other frequencies: `lead_lag_5min_NASDAQ.ipynb`,
> `lead_lag_trials.ipynb`, `lead_lag_mid_review.ipynb`.
