# ou_pair_trading.ipynb

## Project Overview

End-to-end **Ornstein–Uhlenbeck (OU) pair-trading backtest** for PFC equity (token 14299)
versus PFC futures (token 49962) on NSE order-book data. For each trading day it builds a
log-price spread with a per-day OLS hedge ratio, fits an OU process by MLE on the first 60% of
the session (walk-forward, no lookahead), derives the optimal entry threshold from Bertram
(2010) by maximising expected return per unit time, and backtests the resulting mean-reversion
rule with a realistic transaction-cost model pulled from the live order book plus NSE
statutory charges. All positions are flattened at session end — no overnight exposure. The
notebook is organised cell-by-cell so each stage can be run and inspected independently.

## Features

- **Automatic file discovery & date matching** (`discover_file_pairs`) for single-day or
  full-month folder inputs using the `{token}_{day}_{month}_{year}_OBDATA.csv` convention.
- **Data cleaning & bar resampling** (`load_and_clean`, `resample_bars`, `filter_session`).
- **Spread construction** with per-day OLS hedge ratio β (`build_spread_for_day`).
- **OU MLE estimation** on a walk-forward training window (`estimate_ou_mle`).
- **Live transaction-cost model** — order-book bid-ask half-spread + NSE fixed charges
  (`roundtrip_cost_log_units`).
- **Bertram (2010) optimal thresholds** via first-passage-time integrals (`optimal_thresholds`).
- **Backtest engine** and walk-forward main loop (`backtest_day`, `run_all`).
- **Diagnostics suite** — OU parameters per day, daily spreads with signals, P&L analysis,
  trade diagnostics, cost-vs-threshold surface, spread ACF mean-reversion check, intraday
  bid-ask profile, and a trade-log inspector.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas, SciPy (`integrate.quad`, `optimize.minimize/minimize_scalar`)
- **Statistics:** statsmodels (ADF test, ACF)
- **Plotting:** matplotlib, seaborn
- **Data:** NSE equity & futures order-book CSVs

## Repository Structure

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/
│   ├── ou_pair_trading.ipynb       # ← this notebook
│   └── ou_pair_trading_README.md   # ← this file
├── Markdown Files/ou_pair_trading.md   # rendered narrative export
├── results/                            # ← outputs: ou_parameters.csv, trade_log.csv,
│                                       #   fig1_ou_parameters.png … fig7_bidask_profile.png
└── (Data/Shaunak Dataset/PFC*, PFCFUT*  …  raw CSVs, supplied separately)
```

Internal flow: Cell 1 set paths → 2 imports/constants → 3 file discovery → 4 load/clean →
5 spread → 6 OU MLE → 7 cost model → 8 Bertram thresholds → 9 backtest engine → 10 walk-forward
loop → 11 run → 12 summary → 13–19 plots → 20 trade-log inspection.

> Cell 1 (`EQUITY_PATH`, `FUTURES_PATH`, `OUT_DIR`) is the only cell you must edit.
> `pair_trading_march.ipynb` is the script-style equivalent of this backtest.
