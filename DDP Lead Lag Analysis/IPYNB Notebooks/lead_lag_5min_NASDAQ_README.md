# lead_lag_5min_NASDAQ.ipynb

## Project Overview

Lead-lag detection on **NASDAQ equities sampled at 5-minute intervals** — the coarser-grid
companion to `lead_lag_1min_NASDAQ.ipynb`. It runs a battery of lead-lag estimators on a folder
of multi-symbol price series: a Lévy-area signed-area measure, optimal-cluster-path Dynamic
Time Warping (OCP-DTW), the ADLMLR leader–lagger classifier, and the Hayashi–Yoshida /
Hoffmann cross-correlation estimators for non-synchronous data. The aim is to cross-check which
leadership rankings are stable across estimators and sampling frequencies.

## Features

- **Folder data loader** (`load_data_from_folder`) for multi-symbol NASDAQ CSVs.
- **Lévy area estimator** (`calculate_levy_area`).
- **OCP Dynamic Time Warping** (`dynamic_time_warping`, `prepare_series`).
- **ADLMLR pipeline** — cluster generation, feature/target construction, optimal-threshold
  search, and thresholded prediction (`find_lead_lag_pair`, `create_features_and_target`,
  `find_optimal_threshold`, `predict_with_threshold`).
- **Hoffmann / Hayashi–Yoshida estimators** (`hayashi_yoshida_estimator`, `hoffmann_estimator`)
  for non-synchronous cross-correlation.
- **Final aggregation** — lagged-metric computation across the symbol set.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas
- **Statistics:** statsmodels (`coint`, OLS)
- **Plotting:** matplotlib (dates), seaborn
- **Utilities:** tqdm, csv
- **Data:** NASDAQ 5-minute price CSVs (one file per symbol)

## Repository Structure

```
DDP Lead Lag Analysis/
└── IPYNB Notebooks/
    ├── lead_lag_5min_NASDAQ.ipynb       # ← this notebook
    └── lead_lag_5min_NASDAQ_README.md   # ← this file
    (NASDAQ 5-minute CSV folder supplied separately)
```

Internal flow: Trials → 5-min intervals (imports, data load) → Lévy area → OCP-DTW → ADLMLR →
Hoffmann/Hayashi–Yoshida → Final (lagged metrics).

> Sister notebooks: `lead_lag_1min_NASDAQ.ipynb`, `lead_lag_trials.ipynb`,
> `lead_lag_mid_review.ipynb`.
