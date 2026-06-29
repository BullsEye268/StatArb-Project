# pair_trading_march.ipynb

## Project Overview

Script-style (function-library) version of the **OU pair-trading backtest** for PFC equity
(14299) vs PFC futures (49962), extended with an **ADLMLR lead-lag trading strategy** layer.
It reproduces the OU + Bertram (2010) statistical-arbitrage pipeline of `ou_pair_trading.ipynb`
— per-day OLS hedge ratio, OU MLE on the first 60% of each session, optimal thresholds, live
order-book + NSE cost model, end-of-day flat — but packages every stage as a reusable function
and adds a Hayashi–Yoshida lead-lag estimator feeding an ADLMLR classifier that gates trades.
Uses the non-interactive `Agg` matplotlib backend so the full figure set renders headless.

## Features

- **OU statistical-arbitrage core** — `discover_file_pairs`, `load_and_clean`, `resample_bars`,
  `build_spread_for_day`, `estimate_ou_mle`, `roundtrip_cost_log_units`, `optimal_thresholds`,
  `backtest_day`, `run_all`, `print_summary`.
- **Figure factory** — `fig1_ou_parameters` … `fig7_bid_ask_spread_profile`, orchestrated by
  `make_all_plots`.
- **Lead-lag overlay** — `load_nse_lob`, `hy_crosscorr_at_lag`, `estimate_lead_lag` (Hayashi–
  Yoshida cross-correlation at lag).
- **ADLMLR strategy** — feature building, training/prediction (`train_adlmlr`, `predict_adlmlr`),
  threshold tuning (`find_best_threshold`), tradeable-mask gating, a `Trade` class, and a
  `walk_forward` runner with `compute_metrics`.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook, script-style cells)
- **Numerics:** NumPy, pandas, SciPy
- **Statistics / ML:** statsmodels, scikit-learn (ADLMLR classifier)
- **Plotting:** matplotlib (`Agg` backend), gridspec
- **Data:** NSE equity & futures order-book CSVs

## Repository Structure

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/
│   ├── pair_trading_march.ipynb       # ← this notebook
│   └── pair_trading_march_README.md   # ← this file
├── results/                           # ← shared OU backtest figures / CSVs
└── (Data/Shaunak Dataset/PFC*, PFCFUT*  …  raw CSVs, supplied separately)
```

Internal flow: file discovery → load/clean/resample → spread → OU MLE → cost model → Bertram
thresholds → backtest → figure factory (`make_all_plots`) → lead-lag estimation →
ADLMLR feature/train/predict → threshold tuning → walk-forward strategy → metrics.

> Notebook-style, cell-annotated equivalent: `ou_pair_trading.ipynb`.
