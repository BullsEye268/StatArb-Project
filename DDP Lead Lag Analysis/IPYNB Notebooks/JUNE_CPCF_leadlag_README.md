# JUNE_CPCF_leadlag.ipynb

## Project Overview

Reference implementation of the **timestamp-based lead-lag estimators** of Shiotani, Hayashi
& Koike (2026, arXiv:2601.01871), applied to high-frequency NSE order-book data. Unlike the
return/price-based wavelet approach, this pipeline operates **directly on raw event
timestamps** (best-quote updates), modelling the two instruments as a stationary bivariate
point process and estimating the lead-lag time as the maximiser of the cross-pair correlation
function (CPCF). It builds three estimators in sequence — a Dobrev–Schaumburg baseline, the
kernel CPCF, and a Lepski self-tuning bandwidth rule — and validates them against synthetic
processes with a known true lag before applying them to a real ticker pair.

## Features

- **Dual data branch:** mid-price loader (`load_tick_csv`) and best-quote event-timestamp
  extractor (`load_event_timestamps`, `preprocess_pair`) sharing one CSV reader.
- **Dobrev–Schaumburg (DS) estimator** — bucket-based cross-market activity contrast
  $X^{\mathrm{rel}}_h(\ell)$ across multiple bucket sizes $h$, used as a discrete baseline.
- **Kernel CPCF estimator** — kernel density estimate $\hat g_h(u)$ with a fast prefix-sum
  evaluator validated against the naive $O(n_1 n_2)$ sum; lead-lag is `cpcf_argmax`.
- **Lepski bandwidth selection** — data-driven $\hat h$ via maximiser-stability rule.
- **Synthetic generators** — Poisson, lagged-pair, and Neyman–Scott cluster processes for
  ground-truth validation; RMSE-vs-window-length study (paper Fig. 2 style).
- **Reproducibility** — seeded RNG (`default_rng(42)`); paper Figure 1 comparison panel.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Numerics:** NumPy, pandas, SciPy
- **Plotting:** matplotlib
- **Data:** NSE best-quote order-book CSVs (nanosecond timestamps, converted to seconds)

## Repository Structure

This notebook's place and its inputs/outputs within the project:

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/
│   ├── JUNE_CPCF_leadlag.ipynb        # ← this notebook
│   └── JUNE_CPCF_leadlag_README.md    # ← this file
├── Markdown Files/JUNE_CPCF_leadlag.md   # rendered narrative export
├── Plots/                                 # cpcf_panel.png, final_cpcf.png,
│                                          #   ds_vs_cpcf.png, lepski.png, raster.png …
└── (Data/ …  raw NSE order-book CSVs, supplied separately)
```

Internal section flow: `0` Setup → `1` Data pipeline → `1b` Synthetic generators / `get_pair`
switch → `1c` Raw event-stream visualisation → `2` DS estimator → `3` Kernel CPCF →
`4` Lepski selection → `5` DS-vs-CPCF comparison → `6` Synthetic validation → `7` End-to-end
application to a ticker pair.
