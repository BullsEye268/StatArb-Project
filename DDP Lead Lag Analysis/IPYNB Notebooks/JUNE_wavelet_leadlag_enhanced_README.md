# JUNE_wavelet_leadlag_enhanced.ipynb

## Project Overview

Enhanced, presentation-ready implementation of the **wavelet-based high-frequency lead-lag
estimator** of Hayashi & Koike (2018, arXiv:1612.01232 / SIAM J. Financial Mathematics). The
estimator works scale-by-scale on non-synchronous, irregularly-observed tick data using Haar
wavelet coefficients and previous-tick sampling on a uniform grid. The lag at each scale $j$
is the shift that maximises the absolute wavelet cross-correlation
$\hat\rho^{(j)}_{XY}(\theta)$. This "enhanced" version keeps the v1 core estimator intact but
adds a full light-theme visualisation library and a basket-wide pairwise scan, producing the
figures used in the thesis report.

## Features

- **Core estimator** — `previous_tick_sample`, `haar_coefficients`, `wavelet_leadlag_curve`
  computing the multi-scale cross-correlation surface; sign convention positive ⇒ X leads Y.
- **Rich visualisation library** — tick overview, coefficient-energy, stacked curves, heatmap,
  summary panel, coefficient scatter, pairwise matrix, leadership ranking; light theme with
  citation annotations.
- **Synthetic validation** — lagged correlated Brownian motions with Poisson sampling across a
  three-scenario grid.
- **Real single-pair analysis** plus a **basket pairwise lead-lag scan**
  (`pairwise_leadlag_matrix`).
- **Parameter tuning guide** and a self-contained testing runner.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas
- **Plotting:** matplotlib (gridspec, ticker, patches, TwoSlopeNorm)
- **Data:** NSE tick / mid-price CSVs (previous-tick sampled to a uniform grid)

## Repository Structure

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/
│   ├── JUNE_wavelet_leadlag_enhanced.ipynb     # ← this notebook
│   └── JUNE_wavelet_leadlag_enhanced_README.md # ← this file
├── Markdown Files/JUNE_wavelet_leadlag_enhanced.md   # rendered narrative export
├── Plots/                                            # CLAUDE_curves_stacked.png,
│                                                     #   CLAUDE_heatmap.png, CLAUDE_summary.png,
│                                                     #   CLAUDE_scatter.png, CLAUDE_energy.png …
└── (Data/ …  raw NSE tick CSVs, supplied separately)
```

Internal section flow: `0` Imports & global style → `1` Core estimator (unchanged from v1) →
`2` Visualisation library → `3` Synthetic validation (three-scenario grid) → `4` Real tick
data, single pair → `5` Basket pairwise scan → `6` Parameter tuning guide → `7` Testing.

> Related: `wavelet_leadlag_updated.ipynb` is the earlier dark-theme version of this same
> estimator.
