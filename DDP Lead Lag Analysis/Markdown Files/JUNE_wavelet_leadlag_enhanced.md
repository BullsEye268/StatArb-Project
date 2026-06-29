# Wavelet-Based High-Frequency Lead-Lag Analysis

### Hayashi & Koike (2018) — arXiv:1612.01232 / SIAM J. Financial Mathematics

---

The estimator works scale-by-scale on **non-synchronous, irregularly-observed** tick data. The core object is the wavelet cross-covariance at scale $j$ and time-shift $\theta$:

$$\widehat{V}_{XY}^{(j)}(\theta) = \sum_k \widehat{d}_{X,j,k}\,\widehat{d}_{Y,j,k}^{(\theta)}, \qquad \widehat{\rho}_{XY}^{(j)}(\theta) = \frac{\widehat{V}_{XY}^{(j)}(\theta)}{\sqrt{\widehat{V}_{XX}^{(j)}(0)\,\widehat{V}_{YY}^{(j)}(0)}}$$

The lag estimate at scale $j$ is $\theta_j^* = \arg\max_\theta |\widehat{\rho}_{XY}^{(j)}(\theta)|$.
**Positive** $\theta^*$ → $X$ leads $Y$. **Negative** → $Y$ leads $X$.

We use **Haar wavelets**: at scale $j$ the coefficient $d_{X,j,k}$ is the normalised difference between the average price in the second and first halves of a block of $2^j$ samples, evaluated via **previous-tick sampling** on a uniform grid (the HK solution to non-synchronicity).

## 0 · Imports & global style

```python
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
from typing import Sequence

# ── Global style ──────────────────────────────────────────────────────────────
PALETTE = {
    'bg':      '#0f1117',
    'panel':   '#1a1d27',
    'border':  '#2a2d3d',
    'text':    '#e8eaf0',
    'subtext': '#8b90a8',
    'accent':  '#4f8ef7',
    'green':   '#3ecf8e',
    'red':     '#f05f6e',
    'yellow':  '#f5c842',
    'purple':  '#9b6dff',
    'teal':    '#20c9c0',
}

mpl.rcParams.update({
    'figure.facecolor':   PALETTE['bg'],
    'axes.facecolor':     PALETTE['panel'],
    'axes.edgecolor':     PALETTE['border'],
    'axes.labelcolor':    PALETTE['text'],
    'axes.titlecolor':    PALETTE['text'],
    'axes.titlesize':     13,
    'axes.labelsize':     11,
    'axes.grid':          True,
    'grid.color':         PALETTE['border'],
    'grid.linewidth':     0.6,
    'grid.alpha':         0.7,
    'xtick.color':        PALETTE['subtext'],
    'ytick.color':        PALETTE['subtext'],
    'xtick.labelsize':    9,
    'ytick.labelsize':    9,
    'legend.facecolor':   PALETTE['panel'],
    'legend.edgecolor':   PALETTE['border'],
    'legend.labelcolor':  PALETTE['text'],
    'legend.fontsize':    8.5,
    'figure.dpi':         120,
    'savefig.dpi':        180,
    'font.family':        'DejaVu Sans',
    'text.color':         PALETTE['text'],
})

# Custom diverging cmap (navy → white → crimson)
CORR_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    'corr', ['#1e3a6e', '#3a6bc4', '#a8c4f0', '#f5f5f5', '#f0a0a8', '#c43a52', '#6e1e2a'])

# Scale colourmap — viridis-like but on dark background
SCALE_COLORS = plt.get_cmap('plasma')

print('Style applied. Ready.')
```

## 1 · Core estimator (unchanged from v1)

```python
def load_tick_csv_LEGACY(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[(df['bid_price_L0'] > 0) & (df['ask_price_L0'] > 0)].copy()
    df['mid'] = 0.5 * (df['bid_price_L0'] + df['ask_price_L0'])
    df = df.drop_duplicates(subset='timestamp', keep='last')
    return df[['timestamp', 'mid']].sort_values('timestamp').reset_index(drop=True)

from pathlib import Path
import pandas as pd

def load_tick_csv(
    path: str | Path,
    price_type: str = "mid",
    trade_changes_only: bool = False,
) -> pd.DataFrame:

    df = pd.read_csv(path)

    # Find active trading period
    mask_trade = (df['ltp'] != 0) & (df['ltq'] != 0)

    if not mask_trade.any():
        raise ValueError(f"No trades found in {path}")

    start_idx = mask_trade.idxmax()

    trade_change = (
        df['ltp'].ne(df['ltp'].shift()) |
        df['ltq'].ne(df['ltq'].shift())
    )

    end_idx = trade_change[trade_change].index[-1]

    # Always trim to active trading period
    mask = (
        (df.index >= start_idx) &
        (df.index <= end_idx)
    )

    # Optionally keep only trade updates
    if trade_changes_only:
        mask &= trade_change

    df = df.loc[mask].copy()

    # Keep only valid quotes
    df = df[
        (df["bid_price_L0"] > 0) &
        (df["ask_price_L0"] > 0)
    ].copy()

    if price_type == "bid":
        df["price"] = df["bid_price_L0"]

    elif price_type == "ask":
        df["price"] = df["ask_price_L0"]

    elif price_type == "mid":
        df["price"] = 0.5 * (
            df["bid_price_L0"] +
            df["ask_price_L0"]
        )

    else:
        raise ValueError(
            f"Invalid price_type='{price_type}'. "
            "Must be one of {'bid', 'ask', 'mid'}."
        )

    df = df.drop_duplicates(
        subset="timestamp",
        keep="last"
    )

    return (
        df[["timestamp", "price"]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

def previous_tick_sample(df: pd.DataFrame, grid_ns: np.ndarray) -> np.ndarray:
    ts  = df['timestamp'].to_numpy()
    px  = df['price'].to_numpy()
    idx = np.searchsorted(ts, grid_ns, side='right') - 1
    return np.where(idx >= 0, px[np.clip(idx, 0, len(px) - 1)], np.nan)

def haar_coefficients(x: np.ndarray, j: int, dt: float) -> np.ndarray:
    block   = 2 ** j
    half    = block // 2
    n_blocks = len(x) // block
    if n_blocks == 0:
        return np.zeros(0)
    xt = x[: n_blocks * block].reshape(n_blocks, block)
    norm = np.sqrt(block * dt)
    return (xt[:, half:].mean(1) - xt[:, :half].mean(1)) * norm / dt

def wavelet_leadlag_curve(
    df_x: pd.DataFrame,
    df_y: pd.DataFrame,
    *,
    dt_seconds: float = 0.1,
    scales: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    lag_grid_seconds: np.ndarray | None = None,
) -> dict:
    if lag_grid_seconds is None:
        lag_grid_seconds = np.arange(-30.0, 30.0 + dt_seconds, dt_seconds)

    dt_ns = int(dt_seconds * 1e9)
    t0 = max(df_x['timestamp'].iloc[0],  df_y['timestamp'].iloc[0])
    t1 = min(df_x['timestamp'].iloc[-1], df_y['timestamp'].iloc[-1])
    grid_x = np.arange(t0, t1, dt_ns)
    if len(grid_x) < max(scales) ** 2:
        raise ValueError('Overlap window too short for the requested scales.')

    px_x       = previous_tick_sample(df_x, grid_x)
    dX_by_scale = {j: haar_coefficients(px_x, j, dt_seconds) for j in scales}
    var_X       = {j: np.nanmean(dX_by_scale[j] ** 2) for j in scales}

    corr = np.full((len(scales), len(lag_grid_seconds)), np.nan)
    cov  = np.full_like(corr, np.nan)

    for li, lag_s in enumerate(lag_grid_seconds):
        px_y = previous_tick_sample(df_y, grid_x + int(lag_s * 1e9))
        for si, j in enumerate(scales):
            dY   = haar_coefficients(px_y, j, dt_seconds)
            dX   = dX_by_scale[j]
            n    = min(len(dX), len(dY))
            mask = ~(np.isnan(dX[:n]) | np.isnan(dY[:n]))
            if mask.sum() < 8:
                continue
            cv       = np.mean(dX[:n][mask] * dY[:n][mask])
            vy       = np.mean(dY[:n][mask] ** 2)
            cov[si, li]  = cv
            denom    = np.sqrt(var_X[j] * vy)
            corr[si, li] = cv / denom if denom > 0 else np.nan

    peak_idx    = np.nanargmax(np.abs(corr), axis=1)
    optimal_lags = lag_grid_seconds[peak_idx]
    peak_corr   = corr[np.arange(len(scales)), peak_idx]

    return dict(lags=lag_grid_seconds, scales=np.array(scales), corr=corr,
                cov=cov, optimal_lags=optimal_lags, peak_corr=peak_corr,
                dt_seconds=dt_seconds)

def simulate_lagged_brownians(T=36000., dt_fine=0.01, lag_seconds=2.0,
                               rho=0.15, lambda_x=4., lambda_y=4., seed=1):
    rng = np.random.default_rng(seed)
    n   = int(T / dt_fine)
    Z   = rng.standard_normal((n, 2))
    Z[:, 1] = rho * Z[:, 0] + np.sqrt(1 - rho**2) * Z[:, 1]
    X      = np.cumsum(Z[:, 0]) * np.sqrt(dt_fine) * 5 + 100.
    Y_full = np.cumsum(Z[:, 1]) * np.sqrt(dt_fine) * 5 + 100.
    shift  = int(lag_seconds / dt_fine)
    Y      = np.empty_like(Y_full)
    if shift > 0:
        Y[shift:] = Y_full[:-shift]; Y[:shift] = Y_full[:shift]
    elif shift < 0:
        s = -shift; Y[:-s] = Y_full[s:]; Y[-s:] = Y_full[-s:]
    else:
        Y = Y_full.copy()

    def poisson_pick(rate):
        ts = np.cumsum(rng.exponential(1/rate, size=int(T*rate*1.5)))
        return ts[ts < T - 1]

    ts_x, ts_y = poisson_pick(lambda_x), poisson_pick(lambda_y)
    ix = np.clip((ts_x / dt_fine).astype(int), 0, n-1)
    iy = np.clip((ts_y / dt_fine).astype(int), 0, n-1)
    return (pd.DataFrame({'timestamp': (ts_x*1e9).astype(np.int64), 'price': X[ix]}),
            pd.DataFrame({'timestamp': (ts_y*1e9).astype(np.int64), 'price': Y[iy]}))
```

## 2 · Visualisation library

All plots are defined here and called later so cells stay concise.

```python
# ─────────────────────────────────────────────────────────────────────────────
# Helper: axis spine / tick aesthetics
# ─────────────────────────────────────────────────────────────────────────────
def _style_ax(ax, xlabel='', ylabel='', title=''):
    ax.set_facecolor(PALETTE['panel'])
    for sp in ax.spines.values():
        sp.set_edgecolor(PALETTE['border'])
    ax.tick_params(colors=PALETTE['subtext'])
    if xlabel: ax.set_xlabel(xlabel, color=PALETTE['text'])
    if ylabel: ax.set_ylabel(ylabel, color=PALETTE['text'])
    if title:  ax.set_title(title,  color=PALETTE['text'], pad=10)

# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 · Tick timeline — raw data overview
# ─────────────────────────────────────────────────────────────────────────────
def plot_tick_overview_LEGACY(df_x, df_y, name_x='X', name_y='Y', max_ticks=4000):
    """Price path + tick-arrival-rate over time for two assets."""
    def prep(df, n):
        d = df.iloc[::max(1, len(df)//n)].copy()
        d['t_s'] = (d['timestamp'] - df['timestamp'].iloc[0]) / 1e9
        return d

    dx, dy = prep(df_x, max_ticks), prep(df_y, max_ticks)

    fig = plt.figure(figsize=(15, 8), facecolor=PALETTE['bg'])
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35,
                            height_ratios=[2.5, 1, 1])

    # — Price paths (shared)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(dx['t_s'], dx['price'], color=PALETTE['accent'],  lw=0.8, label=name_x, alpha=0.9)
    ax0.plot(dy['t_s'], dy['price'], color=PALETTE['yellow'], lw=0.8, label=name_y, alpha=0.9)
    ax0.set_xlim(0, max(dx['t_s'].iloc[-1], dy['t_s'].iloc[-1]))
    ax0.legend(loc='upper right')
    ax0.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'{v:,.0f}'))
    _style_ax(ax0, xlabel='Time (s from start)', ylabel='Mid-price', title='Price paths')

    # — Spread  (ask - bid)
    for col, (df_raw, name, c) in enumerate(
            [(df_x, name_x, PALETTE['accent']), (df_y, name_y, PALETTE['yellow'])]):
        d = df_raw.copy()
        d['t_s'] = (d['timestamp'] - df_raw['timestamp'].iloc[0]) / 1e9
        ax = fig.add_subplot(gs[1, col])
        inter = np.diff(d['timestamp'].values) / 1e6   # ms
        ax.fill_between(d['t_s'].values[1:], inter, color=c, alpha=0.35, lw=0)
        ax.plot(d['t_s'].values[1:], inter, color=c, lw=0.4, alpha=0.6)
        ax.set_ylim(0, np.percentile(inter, 98))
        _style_ax(ax, xlabel='Time (s)', ylabel='Inter-tick gap (ms)', title=f'{name} — tick gaps')

    # — Histograms of inter-tick gaps
    for col, (df_raw, name, c) in enumerate(
            [(df_x, name_x, PALETTE['accent']), (df_y, name_y, PALETTE['yellow'])]):
        inter = np.diff(df_raw['timestamp'].values) / 1e6
        ax = fig.add_subplot(gs[2, col])
        bins = np.linspace(0, np.percentile(inter, 97), 60)
        ax.hist(inter, bins=bins, color=c, alpha=0.75, edgecolor='none')
        med = np.median(inter)
        ax.axvline(med, color='white', lw=1.2, ls='--', label=f'median {med:.1f} ms')
        ax.legend()
        _style_ax(ax, xlabel='Inter-tick gap (ms)', ylabel='Count',
                  title=f'{name} — gap distribution')

    fig.suptitle('Tick data overview', color=PALETTE['text'], fontsize=15, y=0.98)
    plt.savefig('./Plots/CLAUDE_tick_overview.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()

def plot_tick_overview(
    df_x,
    df_y,
    name_x='X',
    name_y='Y',
    max_price_points=5000,
    max_gap_points=5000,
):

    def prepare_price(df, n):
        step = max(1, len(df) // n)
        ts = df['timestamp'].values[::step]
        px = df['price'].values[::step]
        t_s = (ts - ts[0]) / 1e9
        px = 100 * px / px[0]  # normalize to start at 100
        return t_s, px

    def prepare_gaps(df, n):
        ts = df['timestamp'].values
        inter = np.diff(ts) / 1e6
        t_s = (ts[1:] - ts[0]) / 1e9
        step = max(1, len(inter) // n)
        return t_s[::step], inter[::step], inter

    tx, px = prepare_price(df_x, max_price_points)
    ty, py = prepare_price(df_y, max_price_points)

    gx_t, gx_gap, gx_all = prepare_gaps(df_x, max_gap_points)
    gy_t, gy_gap, gy_all = prepare_gaps(df_y, max_gap_points)

    fig = plt.figure(figsize=(15, 8), facecolor=PALETTE['bg'])
    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        hspace=0.55, wspace=0.35,
        height_ratios=[2.5, 1, 1]
    )

    # Price paths
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(tx, px, color=PALETTE['accent'], lw=0.8, label=name_x, alpha=0.9)
    ax0.plot(ty, py, color=PALETTE['yellow'], lw=0.8, label=name_y, alpha=0.9)
    ax0.legend(loc='upper right')
    _style_ax(
        ax0,
        xlabel='Time (s from start)',
        ylabel='Normalized price (start=100)',
        title='Normalized price paths'
    )

    # Tick gaps
    gap_data = [
        (gx_t, gx_gap, gx_all, name_x, PALETTE['accent']),
        (gy_t, gy_gap, gy_all, name_y, PALETTE['yellow']),
    ]

    for col, (t_s, inter_ds, inter_all, name, color) in enumerate(gap_data):
        ax = fig.add_subplot(gs[1, col])
        ax.plot(t_s, inter_ds, color=color, lw=0.5, alpha=0.7)
        ax.set_ylim(0, np.percentile(inter_all, 98))
        _style_ax(
            ax,
            xlabel='Time (s)',
            ylabel='Inter-tick gap (ms)',
            title=f'{name} — tick gaps'
        )

    # Gap histograms
    for col, (inter, name, color) in enumerate([
        (gx_all, name_x, PALETTE['accent']),
        (gy_all, name_y, PALETTE['yellow']),
    ]):
        ax = fig.add_subplot(gs[2, col])

        upper = np.percentile(inter, 97)

        ax.hist(
            inter,
            bins=60,
            range=(0, upper),
            color=color,
            alpha=0.75,
            edgecolor='none'
        )

        med = np.median(inter)
        ax.axvline(
            med,
            color='white',
            lw=1.2,
            ls='--',
            label=f'median {med:.1f} ms'
        )

        ax.legend()

        _style_ax(
            ax,
            xlabel='Inter-tick gap (ms)',
            ylabel='Count',
            title=f'{name} — gap distribution'
        )

    fig.suptitle(
        'Tick data overview',
        color=PALETTE['text'],
        fontsize=15,
        y=0.98
    )

    plt.savefig(
        './Plots/CLAUDE_tick_overview.png',
        bbox_inches='tight',
        facecolor=PALETTE['bg']
    )

    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 · Wavelet coefficient energy by scale
# ─────────────────────────────────────────────────────────────────────────────
def plot_coefficient_energy(df_x, df_y, name_x='X', name_y='Y',
                            scales=range(1, 11), dt_seconds=0.1):
    """Bar chart of Var(d_{j}) by scale — shows where price variation lives."""
    dt_ns  = int(dt_seconds * 1e9)
    t0     = max(df_x['timestamp'].iloc[0], df_y['timestamp'].iloc[0])
    t1     = min(df_x['timestamp'].iloc[-1], df_y['timestamp'].iloc[-1])
    grid   = np.arange(t0, t1, dt_ns)
    px_x   = previous_tick_sample(df_x, grid)
    px_y   = previous_tick_sample(df_y, grid)

    var_x, var_y, horizons = [], [], []
    for j in scales:
        dx = haar_coefficients(px_x, j, dt_seconds)
        dy = haar_coefficients(px_y, j, dt_seconds)
        var_x.append(np.nanvar(dx))
        var_y.append(np.nanvar(dy))
        horizons.append((2**j) * dt_seconds)

    xs    = np.arange(len(scales))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 4.5), facecolor=PALETTE['bg'])
    ax.bar(xs - width/2, var_x, width, color=PALETTE['accent'], alpha=0.85, label=name_x)
    ax.bar(xs + width/2, var_y, width, color=PALETTE['yellow'], alpha=0.85, label=name_y)
    ax.set_xticks(xs)
    ax.set_xticklabels([f'j={j}\n~{h:g}s' for j, h in zip(scales, horizons)])
    ax.legend()
    ax.set_yscale('log')
    _style_ax(ax, xlabel='Scale', ylabel='Var(Haar coeff)  [log scale]',
              title='Wavelet energy spectrum — where does price variance live?')
    ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation())
    plt.tight_layout()
    plt.savefig('./Plots/CLAUDE_energy.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 · Multi-scale correlation curves (stacked subplots, one per scale)
# ─────────────────────────────────────────────────────────────────────────────
def plot_curves_stacked(result, name_x='X', name_y='Y'):
    """Individual correlation-vs-lag curve per scale, vertically stacked."""
    scales  = result['scales']
    lags    = result['lags']
    n       = len(scales)
    dt      = result['dt_seconds']

    fig, axes = plt.subplots(n, 1, figsize=(13, 2.4 * n), facecolor=PALETTE['bg'],
                             sharex=True)
    if n == 1: axes = [axes]

    for si, (j, ax) in enumerate(zip(scales, axes)):
        horizon = (2**j) * dt
        c       = SCALE_COLORS(si / max(1, n - 1))
        corr    = result['corr'][si]
        ol      = result['optimal_lags'][si]
        pc      = result['peak_corr'][si]

        # Fill area under curve
        ax.fill_between(lags, corr, 0,
                        where=corr > 0, color=PALETTE['green'], alpha=0.18, lw=0)
        ax.fill_between(lags, corr, 0,
                        where=corr < 0, color=PALETTE['red'],   alpha=0.18, lw=0)
        ax.plot(lags, corr, color=c, lw=1.5, alpha=0.95)

        # Mark peak
        ax.axvline(ol, color='white', lw=1.0, ls='--', alpha=0.8)
        ax.axvline(0,  color=PALETTE['border'], lw=0.7, alpha=0.6)
        ax.axhline(0,  color=PALETTE['border'], lw=0.5, alpha=0.5)

        # Peak label
        y_range = np.nanmax(np.abs(corr)) if not np.all(np.isnan(corr)) else 1
        sign_label = f'{name_x} leads' if ol > 0 else (f'{name_y} leads' if ol < 0 else 'sync')
        ax.text(ol, np.nanmax(corr) * 0.82,
                f'  θ*={ol:+.2f}s\n  ρ={pc:.3f}\n  ({sign_label})',
                color='white', fontsize=7.5, va='top')

        # Right-side scale label
        ax.text(1.002, 0.5, f'j={j}\n~{horizon:g}s', transform=ax.transAxes,
                color=c, fontsize=8.5, va='center')
        ax.set_ylabel(r'$\hat{\rho}^{(j)}$', color=PALETTE['subtext'])
        _style_ax(ax)

    axes[-1].set_xlabel(
        f'lag θ (s)     [ positive → {name_x} leads {name_y} ]',
        color=PALETTE['text'])
    fig.suptitle(f'Wavelet lead-lag correlation curves  |  {name_x} vs {name_y}',
                 color=PALETTE['text'], fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig('./Plots/CLAUDE_curves_stacked.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 · Correlation heatmap (the HK 2018 headline figure)
# ─────────────────────────────────────────────────────────────────────────────
def plot_heatmap(result, name_x='X', name_y='Y'):
    scales   = result['scales']
    lags     = result['lags']
    dt       = result['dt_seconds']
    horizons = (2**scales) * dt
    corr     = result['corr']

    vmax = np.nanmax(np.abs(corr))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, (ax, cax) = plt.subplots(
        1, 2, figsize=(13, 5), facecolor=PALETTE['bg'],
        gridspec_kw={'width_ratios': [30, 1], 'wspace': 0.03})

    im = ax.imshow(
        corr, aspect='auto', origin='lower', cmap=CORR_CMAP, norm=norm,
        extent=[lags[0], lags[-1], -0.5, len(scales) - 0.5])

    ax.set_yticks(np.arange(len(scales)))
    ax.set_yticklabels([f'j={j}  ({h:g}s)' for j, h in zip(scales, horizons)],
                       color=PALETTE['text'])

    # Peak markers + peak-lag spine
    ax.plot(result['optimal_lags'], np.arange(len(scales)),
            color='white', lw=1.5, ls='--', alpha=0.6, label='peak lag path')
    ax.scatter(result['optimal_lags'], np.arange(len(scales)),
               c=[PALETTE['green'] if l > 0 else PALETTE['red'] for l in result['optimal_lags']],
               s=50, zorder=5, edgecolors='white', linewidths=0.5, label='θ*')

    ax.axvline(0, color='white', lw=0.8, alpha=0.4, ls=':')
    ax.set_xlabel(f'lag θ (s)   [ +ve : {name_x} leads {name_y} ]', color=PALETTE['text'])
    ax.set_ylabel('Haar scale  j', color=PALETTE['text'])
    ax.set_title(f'Multi-scale lead-lag correlation map  |  {name_x} vs {name_y}',
                 color=PALETTE['text'], pad=12)
    ax.legend(loc='upper right', fontsize=8)
    _style_ax(ax)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r'$\widehat{\rho}^{(j)}_{XY}(\theta)$', color=PALETTE['text'])
    cb.ax.yaxis.set_tick_params(color=PALETTE['subtext'])
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=PALETTE['subtext'])

    plt.savefig('./Plots/CLAUDE_heatmap.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 · Optimal lag vs scale + peak correlation (side-by-side summary)
# ─────────────────────────────────────────────────────────────────────────────
def plot_summary_panel(result, name_x='X', name_y='Y'):
    scales   = result['scales']
    horizons = (2**scales) * result['dt_seconds']
    ol       = result['optimal_lags']
    pc       = result['peak_corr']
    xs       = np.arange(len(scales))
    xlabels  = [f'j={j}\n~{h:g}s' for j, h in zip(scales, horizons)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=PALETTE['bg'])

    # — Optimal lag bar chart
    ax = axes[0]
    colors = [PALETTE['green'] if v > 0 else PALETTE['red'] for v in ol]
    bars = ax.bar(xs, ol, color=colors, alpha=0.82, edgecolor=PALETTE['border'], linewidth=0.5)
    ax.axhline(0, color='white', lw=0.8, alpha=0.5)
    for i, (b, rho) in enumerate(zip(bars, pc)):
        y = b.get_height()
        va = 'bottom' if y >= 0 else 'top'
        offset = 0.01 * (max(np.abs(ol)) or 1) * (1 if y >= 0 else -1)
        ax.text(b.get_x() + b.get_width()/2, y + offset,
                f'{y:+.2f}s\nρ={rho:.3f}', ha='center', va=va,
                fontsize=7.5, color='white')
    green_patch = mpatches.Patch(color=PALETTE['green'], label=f'{name_x} leads {name_y}')
    red_patch   = mpatches.Patch(color=PALETTE['red'],   label=f'{name_y} leads {name_x}')
    ax.legend(handles=[green_patch, red_patch], fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    _style_ax(ax, ylabel='Optimal lag θ* (s)', title='Optimal lag per scale')

    # — Peak |ρ| lollipop
    ax = axes[1]
    c_lollipop = [PALETTE['green'] if v > 0 else PALETTE['red'] for v in ol]
    ax.vlines(xs, 0, np.abs(pc), color=c_lollipop, lw=2.5, alpha=0.7)
    ax.scatter(xs, np.abs(pc), color=c_lollipop, s=60, zorder=5)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color=PALETTE['border'], lw=0.8, ls='--', alpha=0.6, label='ρ = 0.5')
    ax.legend(fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(xlabels)
    _style_ax(ax, ylabel='|peak correlation|', title='Lead-lag signal strength per scale')

    fig.suptitle(f'Lead-lag summary  |  {name_x} vs {name_y}', color=PALETTE['text'], fontsize=14)
    plt.tight_layout()
    plt.savefig('./Plots/CLAUDE_summary.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Plot 6 · Coefficient scatter at a chosen scale (X_k vs Y_k at lag θ*)
# ─────────────────────────────────────────────────────────────────────────────
def plot_coefficient_scatter(df_x, df_y, result, scale_j=5,
                              name_x='X', name_y='Y'):
    """Scatter of d_{X,j,k} vs d_{Y,j,k}(θ*) showing the linear dependence."""
    dt     = result['dt_seconds']
    dt_ns  = int(dt * 1e9)
    t0     = max(df_x['timestamp'].iloc[0], df_y['timestamp'].iloc[0])
    t1     = min(df_x['timestamp'].iloc[-1], df_y['timestamp'].iloc[-1])
    grid   = np.arange(t0, t1, dt_ns)
    si     = list(result['scales']).index(scale_j)
    ol     = result['optimal_lags'][si]

    px_x   = previous_tick_sample(df_x, grid)
    px_y   = previous_tick_sample(df_y, grid + int(ol * 1e9))
    dX     = haar_coefficients(px_x, scale_j, dt)
    dY     = haar_coefficients(px_y, scale_j, dt)
    n      = min(len(dX), len(dY))
    mask   = ~(np.isnan(dX[:n]) | np.isnan(dY[:n]))
    dx, dy = dX[:n][mask], dY[:n][mask]

    # Hexbin density
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=PALETTE['bg'])
    hb = ax.hexbin(dx, dy, gridsize=55, cmap='plasma', bins='log',
                   linewidths=0.2, mincnt=1)
    # OLS line
    m = np.cov(dx, dy)[0, 1] / np.var(dx)
    xl = np.array([dx.min(), dx.max()])
    ax.plot(xl, m * xl, color='white', lw=1.5, ls='--', alpha=0.8, label=f'OLS slope={m:.3f}')
    ax.axhline(0, color=PALETTE['border'], lw=0.5, alpha=0.5)
    ax.axvline(0, color=PALETTE['border'], lw=0.5, alpha=0.5)
    ax.legend(fontsize=8)
    cb = fig.colorbar(hb, ax=ax, pad=0.01)
    cb.set_label('log10(count)', color=PALETTE['text'])
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=PALETTE['subtext'])
    _style_ax(ax,
              xlabel=f'd_{{X,j={scale_j},k}}  (Haar coeff {name_x})',
              ylabel=f'd_{{Y,j={scale_j},k}}(θ*={ol:+.2f}s)  ({name_y})',
              title=f'Coefficient scatter at scale j={scale_j}  (horizon ~{(2**scale_j)*dt:g}s)  |  {name_x} vs {name_y}')
    plt.tight_layout()
    plt.savefig('./Plots/CLAUDE_scatter.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()
    print(f'  n_pairs = {mask.sum():,}  |  ρ = {np.corrcoef(dx,dy)[0,1]:.4f}')

# ─────────────────────────────────────────────────────────────────────────────
# Plot 7 · Pairwise lead-lag matrix heatmaps (lag + correlation)
# ─────────────────────────────────────────────────────────────────────────────
def plot_pairwise_matrix(names, lag_mat, rho_mat):
    n = len(names)
    fig, axes = plt.subplots(1, 2, figsize=(max(8, n*1.1 + 2), max(6, n*0.9)),
                             facecolor=PALETTE['bg'])

    for ax, mat, title, cmap, fmt in [
        (axes[0], lag_mat, 'Optimal lag θ* (s)\n[ +ve = row leads col ]',
         'RdBu_r', '.2f'),
        (axes[1], np.abs(rho_mat), 'Peak |ρ|', 'viridis', '.3f'),
    ]:
        vmax = np.nanmax(np.abs(mat))
        if cmap == 'RdBu_r':
            kwargs = dict(cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            kwargs = dict(cmap=cmap, vmin=0, vmax=vmax)
        im = ax.imshow(np.nan_to_num(mat), **kwargs)
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=45, ha='right', color=PALETTE['text'])
        ax.set_yticklabels(names, color=PALETTE['text'])
        # Annotate cells
        for i in range(n):
            for j in range(n):
                v = mat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f'{v:{fmt}}', ha='center', va='center',
                            fontsize=8, color='white' if abs(v) > 0.5 * vmax else PALETTE['text'])
        _style_ax(ax, title=title)
        fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

    fig.suptitle('Pairwise lead-lag matrix', color=PALETTE['text'], fontsize=14)
    plt.tight_layout()
    plt.savefig('./Plots/CLAUDE_pairwise.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# Plot 8 · Leadership ranking bar chart
# ─────────────────────────────────────────────────────────────────────────────
def plot_leadership_ranking(names, lag_mat, rho_mat):
    """Weighted leadership score = Σ_j sign(lag_{i,j}) * |ρ_{i,j}| for each asset i."""
    score = pd.Series(
        np.nansum(np.sign(lag_mat) * np.abs(rho_mat), axis=1),
        index=names
    ).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(max(6, len(names)*0.9), 5), facecolor=PALETTE['bg'])
    colors = [PALETTE['green'] if v >= 0 else PALETTE['red'] for v in score.values]
    bars = ax.barh(score.index, score.values, color=colors, alpha=0.82,
                   edgecolor=PALETTE['border'], linewidth=0.5)
    ax.axvline(0, color='white', lw=0.8, alpha=0.5)
    for bar, v in zip(bars, score.values):
        ax.text(v + 0.01 * (max(score) - min(score) + 1e-6) * np.sign(v),
                bar.get_y() + bar.get_height()/2,
                f'{v:+.2f}', va='center', fontsize=9, color='white')
    _style_ax(ax, xlabel='Leadership score  (higher = stronger leader)',
              title='Asset leadership ranking  [ weighted by peak |ρ| ]')
    plt.tight_layout()
    plt.savefig('./Plots/CLAUDE_leadership.png', bbox_inches='tight', facecolor=PALETTE['bg'])
    plt.show()
    return score

print('All visualisation functions defined.')
```

## 3 · Synthetic validation

We run the estimator on three known-lag scenarios before touching real data. The true lag is marked on every plot — correct recovery validates the implementation.

```python
# Simulate: X leads Y by 2 s, ρ = 0.70, Poisson ticks @ 4 Hz each
df_xs, df_ys = simulate_lagged_brownians(T=36000., lag_seconds=2.0, rho=0.04,
                                          lambda_x=4., lambda_y=4., seed=42)
print(f'Simulated: X = {len(df_xs):,} ticks | Y = {len(df_ys):,} ticks | true lag = +2.0 s')

# Tick overview
plot_tick_overview(df_xs, df_ys, name_x='X (sim)', name_y='Y (sim)')
```

```python
# Wavelet energy spectrum
plot_coefficient_energy(df_xs, df_ys, name_x='X (sim)', name_y='Y (sim)',
                        scales=range(1, 9), dt_seconds=0.5)
```

```python
# Run estimator
SCALES_SIM = (1, 2, 3, 4, 5, 6)
res_sim = wavelet_leadlag_curve(
    df_xs, df_ys,
    dt_seconds=0.5,
    scales=SCALES_SIM,
    lag_grid_seconds=np.arange(-8, 8.25, 0.25),
)
print('Optimal lags per scale (true = +2.0 s):', np.round(res_sim['optimal_lags'], 2))
print('Peak |ρ|:                               ', np.round(res_sim['peak_corr'], 3))
```

```python
# Stacked correlation curves
plot_curves_stacked(res_sim, name_x='X (sim)', name_y='Y (sim)')
```

```python
# HK 2018 headline plot — heatmap
plot_heatmap(res_sim, name_x='X (sim)', name_y='Y (sim)')
```

```python
# Lag + strength summary bars
plot_summary_panel(res_sim, name_x='X (sim)', name_y='Y (sim)')
```

```python
# Coefficient scatter at scale j=4 (horizon = 2^4 × 0.5 s = 8 s)
plot_coefficient_scatter(df_xs, df_ys, res_sim, scale_j=4,
                          name_x='X (sim)', name_y='Y (sim)')
```

### Three-scenario grid

Quick overlay comparison — X leads Y (+2 s), Y leads X (−1.5 s), zero lag — shown as a single summary bar chart to confirm sign correctness.

```python
scenarios = [
    dict(lag=+2.0, rho=0.70, seed=42, label='+2.0 s  (X leads)'),
    dict(lag=-1.5, rho=0.60, seed=7,  label='−1.5 s  (Y leads)'),
    dict(lag=+0.0, rho=0.70, seed=11, label='0 s  (sync)'),
]
LAGS_CHK = np.arange(-5, 5.25, 0.25)
SCALES_CHK = (1, 2, 3, 4, 5)

fig, axes = plt.subplots(len(scenarios), len(SCALES_CHK),
                          figsize=(16, 2.8 * len(scenarios)), facecolor=PALETTE['bg'],
                          sharex='col')

for row, sc in enumerate(scenarios):
    dx, dy = simulate_lagged_brownians(T=3600., lag_seconds=sc['lag'],
                                        rho=sc['rho'], seed=sc['seed'])
    res = wavelet_leadlag_curve(dx, dy, dt_seconds=0.5,
                                 scales=SCALES_CHK, lag_grid_seconds=LAGS_CHK)
    for col, j in enumerate(SCALES_CHK):
        ax  = axes[row][col]
        c   = SCALE_COLORS(col / max(1, len(SCALES_CHK)-1))
        corr = res['corr'][col]
        ax.fill_between(LAGS_CHK, corr, 0, where=corr>0,
                         color=PALETTE['green'], alpha=0.2, lw=0)
        ax.fill_between(LAGS_CHK, corr, 0, where=corr<0,
                         color=PALETTE['red'],   alpha=0.2, lw=0)
        ax.plot(LAGS_CHK, corr, color=c, lw=1.4)
        ax.axvline(sc['lag'], color='white', lw=0.9, ls='--', alpha=0.7)
        ax.axvline(0, color=PALETTE['border'], lw=0.5, alpha=0.5)
        ax.axhline(0, color=PALETTE['border'], lw=0.4, alpha=0.4)
        if row == 0: ax.set_title(f'j={j}  (~{(2**j)*0.5:g}s)', color=PALETTE['text'], fontsize=9)
        if col == 0: ax.set_ylabel(sc['label'], color=PALETTE['text'], fontsize=8)
        _style_ax(ax)

fig.suptitle('Validation: three known-lag scenarios across scales\n(white dashed = true lag)',
              color=PALETTE['text'], fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('./Plots/CLAUDE_validation_grid.png', bbox_inches='tight', facecolor=PALETTE['bg'])
plt.show()
```

## 4 · Real tick data — single pair analysis

Point `DATA_DIR`, `FILE_X`, `FILE_Y` at your CSVs and run all cells below.

```python
# ── EDIT THESE ────────────────────────────────────────────────────────────────
# DATA_DIR = Path('./data')
FILE_X   = './Data/Shaunak Dataset/GOLDBEES_2_2026/14428_2_2_2026_OBDATA.csv'
FILE_Y   = './Data/Shaunak Dataset/NIFTYBEES_2_2026/10576_2_2_2026_OBDATA.csv'

DT_SECONDS    = 0.05          # uniform grid spacing — set to ~3× median inter-tick gap
SCALES        = tuple(range(1, 11))   # j=1..10 → 0.1 s to ~51 s horizons
LAG_RANGE_S   = 3.0           # search ± this many seconds
LAG_STEP_S    = 0.05          # resolution of lag grid
# ──────────────────────────────────────────────────────────────────────────────

df_x = load_tick_csv(FILE_X)
df_y = load_tick_csv(FILE_Y)

for nm, df in [(FILE_X, df_x), (FILE_Y, df_y)]:
    span = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]) / 1e9
    med  = np.median(np.diff(df['timestamp'].values)) / 1e6
    print(f'{nm:25s}  {len(df):>8,} ticks   span={span:,.0f}s   median gap={med:.2f}ms')
```

```python
# Raw data overview
NAME_X = FILE_X.replace('.csv', '')
NAME_Y = FILE_Y.replace('.csv', '')
plot_tick_overview(df_x, df_y, name_x=NAME_X, name_y=NAME_Y)
```

```python
# Wavelet energy spectrum (tells you which scales carry signal)
plot_coefficient_energy(df_x, df_y, name_x=NAME_X, name_y=NAME_Y,
                         scales=SCALES, dt_seconds=DT_SECONDS)
```

```python
# Run the estimator
lag_grid = np.arange(-LAG_RANGE_S, LAG_RANGE_S + LAG_STEP_S, LAG_STEP_S)
result = wavelet_leadlag_curve(
    df_x, df_y,
    dt_seconds=DT_SECONDS,
    scales=SCALES,
    lag_grid_seconds=lag_grid,
)

# Numeric summary
summary = pd.DataFrame({
    'scale_j':      result['scales'],
    'horizon_s':    (2**result['scales']) * result['dt_seconds'],
    'optimal_lag_s': result['optimal_lags'],
    'peak_rho':     result['peak_corr'],
    'leader':       [NAME_X if l > 0 else (NAME_Y if l < 0 else 'sync')
                     for l in result['optimal_lags']],
})
print(summary.to_string(index=False))
```

```python
# Stacked per-scale curves
plot_curves_stacked(result, name_x=NAME_X, name_y=NAME_Y)
```

```python
# Heatmap (HK 2018 headline figure)
plot_heatmap(result, name_x=NAME_X, name_y=NAME_Y)
```

```python
# Summary bars
plot_summary_panel(result, name_x=NAME_X, name_y=NAME_Y)
```

```python
# Coefficient scatter — choose scale where signal is strongest
best_j = result['scales'][np.argmax(np.abs(result['peak_corr']))]
print(f'Strongest signal at j={best_j}  (horizon ~{(2**best_j)*DT_SECONDS:g}s)')
plot_coefficient_scatter(df_x, df_y, result, scale_j=best_j,
                          name_x=NAME_X, name_y=NAME_Y)
```

## 5 · Basket pairwise scan

Scores all pairs in a folder, produces the lead-lag matrix heatmaps and the leadership ranking.

```python
def pairwise_leadlag_matrix(
    files: list[Path],
    *,
    reference_scale: int = 5,
    dt_seconds: float = 0.05,
    scales=(1, 2, 3, 4, 5, 6, 7, 8),
    lag_grid_seconds=np.arange(-3., 3.05, 0.05),
):
    names = [f.stem for f in files]
    dfs   = {n: load_tick_csv(f) for n, f in zip(names, files)}
    n     = len(names)
    lag_mat = np.full((n, n), np.nan)
    rho_mat = np.full((n, n), np.nan)
    for i in range(n):
        for k in range(i + 1, n):
            try:
                res = wavelet_leadlag_curve(
                    dfs[names[i]], dfs[names[k]],
                    dt_seconds=dt_seconds, scales=scales,
                    lag_grid_seconds=lag_grid_seconds,
                )
            except Exception as e:
                print(f'  skipped {names[i]} vs {names[k]}: {e}')
                continue
            si = list(scales).index(reference_scale)
            lag_mat[i, k] =  res['optimal_lags'][si]
            lag_mat[k, i] = -res['optimal_lags'][si]
            rho_mat[i, k] = rho_mat[k, i] = res['peak_corr'][si]
            print(f'  {names[i]:15s} vs {names[k]:15s}  lag={res["optimal_lags"][si]:+.2f}s  |ρ|={abs(res["peak_corr"][si]):.3f}')
    return names, lag_mat, rho_mat

# ── Uncomment and run when you have multiple CSVs in DATA_DIR: ────────────────
# files = sorted(DATA_DIR.glob('*.csv'))
# names, lag_mat, rho_mat = pairwise_leadlag_matrix(files, reference_scale=5,
#                                                    dt_seconds=DT_SECONDS)
# plot_pairwise_matrix(names, lag_mat, rho_mat)
# scores = plot_leadership_ranking(names, lag_mat, rho_mat)
# print(scores.sort_values(ascending=False))
# ─────────────────────────────────────────────────────────────────────────────

# Demo on 4 simulated assets to show what the output looks like
print('Demo: 4-asset pairwise matrix (simulated)')
SIM_ASSETS = [
    dict(lag=0.0,  rho=0.0,  seed=1),   # A — exogenous
    dict(lag=2.0,  rho=0.65, seed=2),   # B lags A by 2 s
    dict(lag=1.0,  rho=0.55, seed=3),   # C lags A by 1 s
    dict(lag=-1.0, rho=0.5,  seed=4),   # D leads A by 1 s
]
dfs_demo = []
df_ref, _ = simulate_lagged_brownians(T=3600., lag_seconds=0., rho=0., seed=99)
for sc in SIM_ASSETS:
    dx, _ = simulate_lagged_brownians(T=3600., lag_seconds=sc['lag'],
                                       rho=sc['rho'], seed=sc['seed'])
    dfs_demo.append(dx)

demo_names = ['Asset_A', 'Asset_B', 'Asset_C', 'Asset_D']
n_d = len(demo_names)
lag_demo = np.full((n_d, n_d), np.nan)
rho_demo = np.full((n_d, n_d), np.nan)

LAG_G = np.arange(-6, 6.5, 0.5)
for i in range(n_d):
    for k in range(i+1, n_d):
        res = wavelet_leadlag_curve(dfs_demo[i], dfs_demo[k],
                                     dt_seconds=0.5, scales=(1,2,3,4,5),
                                     lag_grid_seconds=LAG_G)
        si = 2   # reference scale j=3
        lag_demo[i, k] =  res['optimal_lags'][si]
        lag_demo[k, i] = -res['optimal_lags'][si]
        rho_demo[i, k] = rho_demo[k, i] = abs(res['peak_corr'][si])

plot_pairwise_matrix(demo_names, lag_demo, rho_demo)
scores = plot_leadership_ranking(demo_names, lag_demo, rho_demo)
```

## 6 · Parameter tuning guide

| Parameter      | Rule of thumb                                                 | Effect of going too small                  | Effect of going too large                                    |
| -------------- | ------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------ |
| `dt_seconds`   | ~3–5× median inter-tick gap                                   | Previous-tick noise dominates coefficients | Lose resolution at small scales (j=1 horizon >> typical lag) |
| `scales` max   | Horizon $2^j \Delta t$ should not exceed ~10% of total window | —                                          | Coefficients estimated from too few blocks (high variance)   |
| lag grid range | Cover your expected lag + 30%                                 | Miss the peak                              | Slow (compute cost linear in grid size)                      |
| lag grid step  | ~ `dt_seconds`                                                | —                                          | Coarse: discrete jump artefacts in the lag path              |

**Reading the output:**

- **Flat, featureless curve** at all scales → no stable lead-lag; assets move synchronously or independently.
- **Sharp, consistent peak** across scales → robust lead-lag.
- **Peak migrates with scale** → different agents act at different horizons (the HK paper's core finding for index vs ETF pairs).
- **Sign flip between scales** → the shorter-horizon leader becomes a follower at longer horizons — common in ETF vs futures markets.

**Comparison with your other methods:**

- vs **Lévy area** (method 1): Lévy area gives one number per pair; wavelets give a _function of scale_, so you see _when_ the lead-lag lives.
- vs **OCP/DTW** (method 2): wavelets are $O(N \cdot N_{\text{lags}})$, DTW is $O(N^2)$ — wavelets are orders of magnitude faster.
- vs **Hoffmann/HY** (method 3): the $j=1$ wavelet curve is morally equivalent to the HY cross-correlation; higher scales are the new information.

## 7. Testing

```python
import datetime as dt
from pathlib import Path

BASE_DIR = Path("./Data/Shaunak Dataset")

COMPANY_CONFIG = {
    "GOLDBEES": {
        "aliases": ["goldbees", "gold", "gb"],
        "folder": "GOLDBEES_{month}_{year}",
        "filename": "14428_{day}_{month}_{year}_OBDATA.csv"
    },
    "NIFTYBEES": {
        "aliases": ["niftybees", "nifty", "nb"],
        "folder": "NIFTYBEES_{month}_{year}",
        "filename": "10576_{day}_{month}_{year}_OBDATA.csv"
    },
    "RELIANCE": {
        "aliases": ["reliance", "ril"],
        "folder": "RELIANCE_3M_{year}",
        "filename": "RELIANCE_{year}_{month:02d}_{day:02d}_OBDATA.csv"
    }
}

def get_file_path(company: str, date):
    """
    Parameters
    ----------
    company : str
        Company name or alias. ('goldbees', 'niftybees', 'reliance')
    date : str | datetime
        Date in 'YYYY-MM-DD' format or datetime object.

    Returns
    -------
    pathlib.Path
        Path to the requested file.

    Raises
    ------
    ValueError
        If company is unknown.
    FileNotFoundError
        If expected file does not exist.
    """

    # Parse date
    if isinstance(date, str):
        date = dt.datetime.strptime(date, "%Y-%m-%d")

    year = date.year
    month = date.month
    day = date.day

    company_lower = company.lower()

    config = None
    for info in COMPANY_CONFIG.values():
        if company_lower in info["aliases"]:
            config = info
            break

    if config is None:
        valid = [
            alias
            for info in COMPANY_CONFIG.values()
            for alias in info["aliases"]
        ]
        raise ValueError(
            f"Unknown company '{company}'. Valid options: {valid}"
        )

    folder = config["folder"].format(
        year=year,
        month=month,
        day=day
    )

    filename = config["filename"].format(
        year=year,
        month=month,
        day=day
    )

    path = BASE_DIR / folder / filename

    if not path.exists():
        raise FileNotFoundError(
            f"No file found for {company} on {date.strftime('%Y-%m-%d')}.\n"
            f"Expected path: {path}"
        )

    return str(path)
```

```python
load_tick_csv(get_file_path('ril', '2026-02-04'), price_type='bid')
```

```python

DT_SECONDS    = 0.05          # uniform grid spacing — set to ~3× median inter-tick gap
SCALES        = tuple(range(1, 11))   # j=1..10 → 0.1 s to ~51 s horizons
LAG_RANGE_S   = 3.0           # search ± this many seconds
LAG_STEP_S    = 0.05          # resolution of lag grid
# ──────────────────────────────────────────────────────────────────────────────

df_x = load_tick_csv(FILE_X)
df_y = load_tick_csv(FILE_Z)

for nm, df in [(FILE_X, df_x), (FILE_Y, df_y)]:
    span = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]) / 1e9
    med  = np.median(np.diff(df['timestamp'].values)) / 1e6
    print(f'{nm:25s}  {len(df):>8,} ticks   span={span:,.0f}s   median gap={med:.2f}ms')

# Raw data overview
NAME_X = FILE_X.replace('.csv', '')
NAME_Y = FILE_Y.replace('.csv', '')
# plot_tick_overview(df_x, df_y, name_x=NAME_X, name_y=NAME_Y)

# Wavelet energy spectrum (tells you which scales carry signal)
plot_coefficient_energy(df_x, df_y, name_x=NAME_X, name_y=NAME_Y,
                         scales=SCALES, dt_seconds=DT_SECONDS)

# Run the estimator
lag_grid = np.arange(-LAG_RANGE_S, LAG_RANGE_S + LAG_STEP_S, LAG_STEP_S)
result = wavelet_leadlag_curve(
    df_x, df_y,
    dt_seconds=DT_SECONDS,
    scales=SCALES,
    lag_grid_seconds=lag_grid,
)

# Numeric summary
summary = pd.DataFrame({
    'scale_j':      result['scales'],
    'horizon_s':    (2**result['scales']) * result['dt_seconds'],
    'optimal_lag_s': result['optimal_lags'],
    'peak_rho':     result['peak_corr'],
    'leader':       [NAME_X if l > 0 else (NAME_Y if l < 0 else 'sync')
                     for l in result['optimal_lags']],
})
print(summary.to_string(index=False))

# Stacked per-scale curves
plot_curves_stacked(result, name_x=NAME_X, name_y=NAME_Y)

# Heatmap (HK 2018 headline figure)
plot_heatmap(result, name_x=NAME_X, name_y=NAME_Y)

# Summary bars
plot_summary_panel(result, name_x=NAME_X, name_y=NAME_Y)

# Coefficient scatter — choose scale where signal is strongest
best_j = result['scales'][np.argmax(np.abs(result['peak_corr']))]
print(f'Strongest signal at j={best_j}  (horizon ~{(2**best_j)*DT_SECONDS:g}s)')
plot_coefficient_scatter(df_x, df_y, result, scale_j=best_j,
                          name_x=NAME_X, name_y=NAME_Y)
```

```python
def runner(
    ticker_X,
    ticker_Y,
    curdate,
    trade_changes_only=False,
    csv_method='mid',
    dt_seconds=0.05,
    scales=tuple(range(1, 11)),
    lag_range_s=3.0,
    lag_step_s=0.05,
):
    # Print configuration

    FILE_X   = get_file_path(ticker_X, curdate)
    FILE_Y   = get_file_path(ticker_Y, curdate)

    print("\n=== RUN CONFIGURATION ===")
    print(f"FILE_X         : {FILE_X}")
    print(f"FILE_Y         : {FILE_Y}")
    print(f"CSV_METHOD     : {csv_method}")
    print(f"TRADE_CHANGES  : {trade_changes_only}")
    print(f"DT_SECONDS     : {dt_seconds}")
    print(f"SCALES         : {scales}")
    print(f"LAG_RANGE_S    : {lag_range_s}")
    print(f"LAG_STEP_S     : {lag_step_s}")
    print("=" * 30)

    df_x = load_tick_csv(FILE_X, price_type=csv_method, trade_changes_only=trade_changes_only)
    df_y = load_tick_csv(FILE_Y, price_type=csv_method, trade_changes_only=trade_changes_only)

    for nm, df in [(FILE_X, df_x), (FILE_Y, df_y)]:
        span = (df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]) / 1e9
        med = np.median(np.diff(df['timestamp'].values)) / 1e6
        print(
            f'{nm:25s}  {len(df):>8,} ticks   '
            f'span={span:,.0f}s   median gap={med:.2f}ms'
        )

    # Raw data overview
    NAME_X = Path(FILE_X).stem
    NAME_Y = Path(FILE_Y).stem

    plot_tick_overview(df_x, df_y, name_x=NAME_X, name_y=NAME_Y)

    # Wavelet energy spectrum
    plot_coefficient_energy(
        df_x,
        df_y,
        name_x=NAME_X,
        name_y=NAME_Y,
        scales=scales,
        dt_seconds=dt_seconds,
    )

    # Run the estimator
    lag_grid = np.arange(
        -lag_range_s,
        lag_range_s + lag_step_s,
        lag_step_s,
    )

    result = wavelet_leadlag_curve(
        df_x,
        df_y,
        dt_seconds=dt_seconds,
        scales=scales,
        lag_grid_seconds=lag_grid,
    )

    # Numeric summary
    summary = pd.DataFrame({
        'scale_j': result['scales'],
        'horizon_s': (2 ** result['scales']) * result['dt_seconds'],
        'optimal_lag_s': result['optimal_lags'],
        'peak_rho': result['peak_corr'],
        'leader': [
            NAME_X if l > 0 else
            (NAME_Y if l < 0 else 'sync')
            for l in result['optimal_lags']
        ],
    })

    print(summary.to_string(index=False))

    # Plots
    plot_curves_stacked(result, name_x=NAME_X, name_y=NAME_Y)
    plot_heatmap(result, name_x=NAME_X, name_y=NAME_Y)
    plot_summary_panel(result, name_x=NAME_X, name_y=NAME_Y)

    # Coefficient scatter
    best_j = result['scales'][np.argmax(np.abs(result['peak_corr']))]

    print(
        f'\nStrongest signal at j={best_j} '
        f'(horizon ~{(2**best_j)*dt_seconds:g}s)'
    )

    plot_coefficient_scatter(
        df_x,
        df_y,
        result,
        scale_j=best_j,
        name_x=NAME_X,
        name_y=NAME_Y,
    )

    return result, summary
```

```python
# 'goldbees', 'niftybees', 'reliance'

curdate = '2026-02-02'
ticker_X = 'goldbees'
ticker_Y = 'reliance'

result, summary = runner(
    ticker_X=ticker_X,
    ticker_Y=ticker_Y,
    curdate=curdate,
    trade_changes_only=False,
    csv_method='bid',
    dt_seconds=0.1,
    scales=(1, 2, 3, 4, 5, 6),
    lag_range_s=5.0,
    lag_step_s=0.1,
)
```

```python
# 'goldbees', 'niftybees', 'reliance'

curdate = '2026-02-02'
ticker_X = 'goldbees'
ticker_Y = 'reliance'

result, summary = runner(
    ticker_X=ticker_X,
    ticker_Y=ticker_Y,
    curdate=curdate,
    trade_changes_only=True,
    csv_method='bid',
    dt_seconds=0.1,
    scales=(1, 2, 3, 4, 5, 6),
    lag_range_s=5.0,
    lag_step_s=0.1,
)
```

```python
# 'goldbees', 'niftybees', 'reliance'

curdate = '2026-02-11'
ticker_X = 'reliance'
ticker_Y = 'goldbees'

result, summary = runner(
    ticker_X=ticker_X,
    ticker_Y=ticker_Y,
    curdate=curdate,
    csv_method='bid',
    dt_seconds=0.1,
    scales=(1, 2, 3, 4, 5, 6),
    lag_range_s=5.0,
    lag_step_s=0.1,
)
```

```python
# 'goldbees', 'niftybees', 'reliance'

curdate = '2026-02-11'
ticker_X = 'goldbees'
ticker_Y = 'reliance'

result, summary = runner(
    ticker_X=ticker_X,
    ticker_Y=ticker_Y,
    curdate=curdate,
    csv_method='bid',
    dt_seconds=0.1,
    scales=(1, 2, 3, 4, 5, 6),
    lag_range_s=5.0,
    lag_step_s=0.1,
)
```

```python
df_x
```

```python

```
