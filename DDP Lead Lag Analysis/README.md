# DDP Lead-Lag Analysis

Master's thesis project on high-frequency lead-lag estimation and statistical-arbitrage
pair trading on Indian equity / futures order-book data (NSE).

## Project Overview

The work studies how price information propagates between related instruments at sub-second
resolution, and whether the detected lead-lag structure can be turned into a tradeable
mean-reverting spread. Three complementary estimators are implemented end-to-end and
benchmarked on raw NSE tick / order-book data:

1. **Wavelet (Hayashi–Koike, 2018)** — scale-by-scale cross-covariance of Haar wavelet
   coefficients computed by previous-tick sampling on non-synchronous ticks.
2. **Timestamp CPCF (Shiotani, Hayashi & Koike, 2026)** — kernel estimator of the
   cross-pair correlation function of the bivariate point process formed by best-quote
   update timestamps, together with the Dobrev–Schaumburg baseline and Lepski-rule
   bandwidth selection.
3. **OU pair-trading backtest (Bertram, 2010)** — per-day OLS hedge ratio, Ornstein–Uhlenbeck
   fit on the log-price spread, optimal entry threshold from Bertram's expected-return-per-
   unit-time, full transaction-cost model from the live order book + NSE charges.

## Features

- Non-synchronous tick handling via previous-tick sampling (price branch) and direct
  event-time processing (point-process branch).
- Wavelet lead-lag estimator at multiple Haar scales with cross-correlation surfaces.
- Kernel CPCF estimator with Lepski adaptive bandwidth and DS-bucket contrast.
- Walk-forward OU calibration and Bertram-optimal threshold trading rule.
- Realistic cost model: live bid-ask half-spread + NSE statutory charges, end-of-session
  flat-to-zero positions.
- Reproducible figure pipeline — every plot in the report regenerates from a notebook cell.

## Tech Stack

- **Language:** Python 3.11+
- **Notebooks:** Jupyter / JupyterLab
- **Numerics:** NumPy, pandas, SciPy
- **Statistics:** statsmodels (ADF, ACF, OLS)
- **Plotting:** matplotlib, seaborn
- **Data:** NSE order-book CSVs (`{token}_{day}_{month}_{year}_OBDATA.csv`)

## Repository Structure

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/             # All analysis notebooks (source code)
│   ├── JUNE_CPCF_leadlag.ipynb              # Timestamp CPCF estimator
│   ├── JUNE_wavelet_leadlag_enhanced.ipynb  # Wavelet (HK 2018) estimator
│   ├── ou_pair_trading.ipynb                # OU + Bertram backtest
│   ├── wavelet_leadlag_updated.ipynb        # Earlier wavelet iteration
│   ├── pair_trading_march.ipynb             # Earlier pair-trading iteration
│   ├── lead_lag_*.ipynb                     # Exploratory / mid-review notebooks
│   └── trials.ipynb
├── Markdown Files/              # Notebook exports (read-only narrative)
├── Plots/                       # Generated figures used in the report
│   └── backtest_results/
├── results/                     # OU parameters CSV, trade log, key figures
├── README.md                    # This file
└── SETUP.md                     # Installation and run instructions
```

The compiled thesis PDF and presentation live one level up in `../PDFs/` alongside the
reference papers (Hayashi–Koike 1612.01232, Shiotani et al. 2601.01871, related 2412.12458).

## Screenshots

Selected figures from the analysis (see `Plots/` and `results/` for the full set):

- `Plots/CLAUDE_summary.png` — combined lead-lag summary panel.
- `Plots/CLAUDE_curves_stacked.png` — wavelet cross-correlation curves across scales.
- `Plots/cpcf_panel.png`, `Plots/final_cpcf.png` — kernel CPCF estimate and peak.
- `Plots/ds_vs_cpcf.png` — Dobrev–Schaumburg vs. kernel CPCF contrast.
- `Plots/lepski.png` — Lepski bandwidth selection diagnostic.
- `results/fig1_ou_parameters.png`, `results/fig2_daily_spreads.png` — OU fit diagnostics.
- `results/fig5_cost_threshold.png`, `results/fig6_spread_acf.png`,
  `results/fig7_bidask_profile.png` — backtest diagnostics.

## References

- Hayashi, T. & Koike, Y. (2018). _Wavelet-based methods for high-frequency lead-lag
  analysis._ SIAM J. Financial Mathematics. arXiv:1612.01232.
- Shiotani, K., Hayashi, T. & Koike, Y. (2026). _Lead-lag estimation of non-synchronously
  observed point processes._ arXiv:2601.01871.
- Bertram, W. K. (2010). _Analytic solutions for optimal statistical arbitrage trading._
  Physica A 389.
