# wavelet_leadlag_updated.ipynb

## Project Overview

Earlier (v1, dark-theme) implementation of the **wavelet-based high-frequency lead-lag
estimator** of Hayashi & Koike (2018, arXiv:1612.01232). It estimates the lead-lag time
scale-by-scale from Haar wavelet coefficients of non-synchronous tick data, with the lag at
scale $j$ taken as the maximiser of the absolute wavelet cross-correlation
$\hat\rho^{(j)}_{XY}(\theta)$. This notebook is the predecessor of
`JUNE_wavelet_leadlag_enhanced.ipynb`; the core estimator is identical, the difference being a
dark visual theme and a smaller plotting/testing surface.

## Features

- **Core estimator** — `previous_tick_sample`, `haar_coefficients`, `wavelet_leadlag_curve`
  on a uniform previous-tick grid (the HK fix for non-synchronicity).
- **Dark-theme visualisation library** — tick overview, coefficient energy, stacked curves,
  heatmap, summary panel, coefficient scatter, pairwise matrix, leadership ranking.
- **Synthetic validation** — lagged correlated Brownian motions, Poisson sampling, three
  scenarios.
- **Real single-pair analysis** and a **basket pairwise scan** (`pairwise_leadlag_matrix`).
- **Parameter tuning guide.**

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas
- **Plotting:** matplotlib (gridspec, ticker, patches, TwoSlopeNorm) — dark PALETTE
- **Data:** NSE tick / mid-price CSVs

## Repository Structure

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/
│   ├── wavelet_leadlag_updated.ipynb      # ← this notebook
│   └── wavelet_leadlag_updated_README.md  # ← this file
├── Plots/                                 # curves_stacked.png, heatmap.png, summary.png,
│                                          #   scatter.png, energy.png, tick_overview.png …
└── (Data/ …  raw NSE tick CSVs, supplied separately)
```

Internal section flow: `0` Imports & global style → `1` Core estimator → `2` Visualisation
library → `3` Synthetic validation (three-scenario grid) → `4` Real tick data, single pair →
`5` Basket pairwise scan → `6` Parameter tuning guide.

> Superseded by `JUNE_wavelet_leadlag_enhanced.ipynb` (light theme + expanded tooling).
