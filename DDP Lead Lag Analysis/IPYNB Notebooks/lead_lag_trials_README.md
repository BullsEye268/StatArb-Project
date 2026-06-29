# lead_lag_trials.ipynb

## Project Overview

Exploratory **scratchpad notebook** for prototyping lead-lag estimators on banking-sector data
before they were promoted into the main NASDAQ / NSE notebooks. It generates or loads bank
price series and trials three approaches side by side: a Lévy-area measure, the Hoffmann /
Hayashi–Yoshida non-synchronous cross-correlation estimators, and the ADLMLR leader–lagger
classifier. Treat this as a working draft — useful for understanding how each estimator was
developed and tuned.

## Features

- **Bank-data utilities** (`get_bank_data`, `pre_process_bank_df`, `generate_stock_data`,
  `generate_mock_bank_data`) for real and synthetic inputs.
- **Lévy area estimator** (`calculate_levy_area`) and DTW helpers (`dynamic_time_warping`,
  `prepare_series`).
- **Hoffmann estimator** — `hayashi_yoshida_estimator`, `hoffmann_estimator` for
  non-synchronous cross-correlation.
- **ADLMLR experiments** — an `ADLMLR` class plus cluster/feature builders, threshold tuning
  (`find_optimal_threshold`), and `find_lead_lag_pair`.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas
- **Statistics:** statsmodels (`coint`, OLS)
- **Plotting:** matplotlib (dates), seaborn
- **Utilities:** tqdm, csv
- **Data:** banking-sector price CSVs (real or mock-generated)

## Repository Structure

```
DDP Lead Lag Analysis/
└── IPYNB Notebooks/
    ├── lead_lag_trials.ipynb       # ← this notebook
    └── lead_lag_trials_README.md   # ← this file
    (bank price data loaded or synthetically generated in-notebook)
```

Internal flow: bank data prep → Lévy area / DTW → Hoffmann estimator (Hayashi–Yoshida) →
ADLMLR experiments.

> Exploratory; the cleaned-up estimators live in `lead_lag_1min_NASDAQ.ipynb`,
> `lead_lag_5min_NASDAQ.ipynb`, and `lead_lag_mid_review.ipynb`.
