# Lead-Lag Estimation of Non-Synchronously Observed Point Processes

### Implementation of Shiotani, Hayashi & Koike (2026), arXiv:2601.01871

This notebook implements the timestamp-based lead-lag estimators from the paper, for use on
high-frequency NSE order-book data. The pipeline operates **directly on raw event timestamps**
(best-quote updates), _not_ on mid-price series — this is the conceptual break from a
Hayashi-Koike wavelet / cross-covariance estimator, which works on returns.

We build three things in sequence:

1. **DS (Dobrev-Schaumburg) estimator** — a bucket-based cross-market activity measure
   $X^{\mathrm{rel}}_h(\ell)$. Simple, discrete, our baseline / sanity check.
2. **Kernel CPCF estimator** — a kernel density estimate $\hat g_h(u)$ of the
   _Cross-Pair Correlation Function_ of the bivariate point process. Its maximiser is the
   lead-lag time $\hat\theta_h$. This is the paper's main contribution.
3. **Lepski bandwidth selection** — a data-driven, self-tuning rule that picks $\hat h$.

**The estimands.** Model the two timestamp sequences $\mathcal T_1=(t^1_i)$, $\mathcal T_2=(t^2_j)$
as a simple stationary bivariate point process $N=(N_1,N_2)$ with intensities $\lambda_1,\lambda_2$.
The cross-intensity $\lambda_{12}$ and CPCF $g$ are

$$
\mathbb E\!\left[N_1(A_1)N_2(A_2)\right]=\int_{A_1\times A_2}\lambda_{12}(y-x)\,dx\,dy,
\qquad
g(u)=\frac{\lambda_{12}(u)}{\lambda_1\lambda_2}.
$$

The **prevailing lead-lag time** $\theta^\*$ is the location of the sharpest peak of $g$.

**Sign convention (used throughout).** $\hat\theta>0 \;\Rightarrow\;$ **Asset 1 leads Asset 2**
by $\hat\theta$ seconds (asset-2 events tend to follow asset-1 events at lag $\theta$, so
$y-x\approx\theta>0$ at the peak).

> **Unit discipline.** Raw timestamps are nanoseconds; the estimator works in **seconds**
> (`float64`) measured from session open, so that $T\approx 21600$ for a 6-hour session and the
> bandwidths $h$ are in seconds. We convert **once**, at the data boundary. A $10^9$ mismatch
> silently produces nonsense.

## 0. Setup

```python
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

rng_global = np.random.default_rng(42)

# ---- plot style -----------------------------------------------------
plt.rcParams.update({
    "figure.figsize": (9, 4.2), "figure.dpi": 110,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.7,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False, "axes.axisbelow": True,
})
C_DS    = "#c1121f"   # red  -> DS contrast (matches Fig.1 of the paper)
C_KERN  = "#1d4e89"   # blue -> kernel CPCF
C_TRUE  = "#2a9d8f"   # teal -> ground truth / reference
C_ACCENT= "#e09f3e"

NS_PER_SEC = 1_000_000_000          # nanoseconds per second
US, MS = 1e-6, 1e-3                 # seconds in a microsecond / millisecond
print("Setup complete.")
```

## 1. Data pipeline

Two branches share the same CSV reader:

- **Price branch** (`load_tick_csv`) — your existing mid-price extractor, kept here so the
  wavelet / cross-covariance pipeline can live in the same notebook.
- **Event branch** (`load_event_timestamps`) — extracts **best-quote-update** timestamps:
  any change in `bid_price_L0` _or_ `ask_price_L0` is an event. This is the input the CPCF
  estimator actually needs.

Preprocessing for the event branch (following the paper):

- place both assets on a **common time origin** (seconds from session open);
- **discard the first and last 15 minutes** of the session (open/close non-stationarity);
- **deduplicate ties** — keep only the first event per nanosecond per asset (the framework
  assumes a _simple_ point process, i.e. no simultaneous events);
- return sorted `float64` second-arrays $\mathcal T_1,\mathcal T_2$ and the window length $T$.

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
        print(
            f"No file found for {company} on {date.strftime('%Y-%m-%d')}.\n"
            f"Expected path: {path}"
        )
        # raise FileNotFoundError()
        return './okaynonexists/temp.csv'

    return str(path)
```

```python
def load_tick_csv(path, price_type="mid", trade_changes_only=False):
    """PRICE branch (unchanged from your pipeline): returns [timestamp, price]."""
    df = pd.read_csv(path)
    mask_trade = (df["ltp"] != 0) & (df["ltq"] != 0)
    if not mask_trade.any():
        raise ValueError(f"No trades found in {path}")
    start_idx = mask_trade.idxmax()
    trade_change = (df["ltp"].ne(df["ltp"].shift()) | df["ltq"].ne(df["ltq"].shift()))
    end_idx = trade_change[trade_change].index[-1]
    mask = (df.index >= start_idx) & (df.index <= end_idx)
    if trade_changes_only:
        mask &= trade_change
    df = df.loc[mask].copy()
    df = df[(df["bid_price_L0"] > 0) & (df["ask_price_L0"] > 0)].copy()
    if price_type == "bid":
        df["price"] = df["bid_price_L0"]
    elif price_type == "ask":
        df["price"] = df["ask_price_L0"]
    elif price_type == "mid":
        df["price"] = 0.5 * (df["bid_price_L0"] + df["ask_price_L0"])
    else:
        raise ValueError("price_type must be 'bid', 'ask' or 'mid'")
    df = df.drop_duplicates(subset="timestamp", keep="last")
    return df[["timestamp", "price"]].sort_values("timestamp").reset_index(drop=True)

def load_event_timestamps(path):
    """EVENT branch: nanosecond timestamps of best-quote updates (sorted int64 ns).

    An event = any change of the best bid OR best ask price. Returns raw ns so the
    caller can put two assets on a common origin before converting to seconds.
    """
    df = pd.read_csv(path)
    df = df[(df["bid_price_L0"] > 0) & (df["ask_price_L0"] > 0)].copy()
    df = df.sort_values("timestamp").reset_index(drop=True)
    changed = (df["bid_price_L0"].ne(df["bid_price_L0"].shift()) |
               df["ask_price_L0"].ne(df["ask_price_L0"].shift()))
    changed.iloc[0] = True                     # first valid quote is an event
    ts = df.loc[changed, "timestamp"].to_numpy(dtype=np.int64)
    return np.unique(ts)                        # sorted, unique ns

def preprocess_pair(ts1_ns, ts2_ns, trim_minutes=15.0, session_open_ns=None,
                    session_close_ns=None):
    """Put two ns event-streams on a common second-origin, trim edges, dedup ties.

    Returns t1, t2 (float64 seconds from window start) and T (window length, s).
    If session bounds are not given they are inferred from the data span.
    """
    lo = session_open_ns  if session_open_ns  is not None else min(ts1_ns.min(), ts2_ns.min())
    hi = session_close_ns if session_close_ns is not None else max(ts1_ns.max(), ts2_ns.max())
    trim = int(trim_minutes * 60 * NS_PER_SEC)
    w_lo, w_hi = lo + trim, hi - trim
    def _prep(ts):
        ts = ts[(ts >= w_lo) & (ts <= w_hi)]
        ts = np.unique(ts)                                   # first per ns (ties)
        return (ts - w_lo).astype(np.float64) / NS_PER_SEC   # seconds from window open
    t1, t2 = _prep(ts1_ns), _prep(ts2_ns)
    T = (w_hi - w_lo) / NS_PER_SEC
    return t1, t2, T

print("Loaders defined.")
```

### 1b. Synthetic generators + a `get_pair()` switch

So every cell renders out-of-the-box, `get_pair()` uses **real CSVs if you point it at them**;
otherwise, it falls back to a synthetic bivariate process with a _known_ lead-lag $\theta^{*}$.
Edit `DATA` below to plug in your tickers.

Two synthetic models:

- `simulate_lagged_pair` — the minimal valid test from the brief:
  $\mathcal{T}_2=\{t+\theta^{*}+\varepsilon_i:\,t\in\mathcal{T}_1\}$, with $\mathcal{T}_1$ a Poisson process. A clean CPCF spike at $\theta^{*}$.
- `simulate_neyman_scott` — a correlated parent process plus independent background on each
  side (Neyman–Scott). Gives a realistic CPCF: flat baseline $\approx 1$ with a bump at $\theta^{*}$.

```python
def simulate_poisson(rate, T, rng):
    n = rng.poisson(rate * T)
    return np.sort(rng.uniform(0, T, n))

def simulate_lagged_pair(rate, T, theta, jitter_sd, rng):
    """T2 = T1 + theta + eps  (minimal known-shift test)."""
    t1 = simulate_poisson(rate, T, rng)
    t2 = t1 + theta + rng.normal(0, jitter_sd, t1.size)
    t2 = np.sort(t2[(t2 >= 0) & (t2 <= T)])
    return t1, t2

def simulate_neyman_scott(T, theta, rng, rate_parent=3.0, jit1=2e-4, jit2=2e-4,
                          rate_bg1=1.0, rate_bg2=1.0):
    """Correlated parents (asset1 leads asset2 by theta) + independent background."""
    npar = rng.poisson(rate_parent * T)
    parents = rng.uniform(0, T, npar)
    a1 = parents + rng.normal(0, jit1, npar)
    a2 = parents + theta + rng.normal(0, jit2, npar)
    bg1 = rng.uniform(0, T, rng.poisson(rate_bg1 * T))
    bg2 = rng.uniform(0, T, rng.poisson(rate_bg2 * T))
    t1 = np.sort(np.concatenate([a1, bg1])); t1 = t1[(t1 >= 0) & (t1 <= T)]
    t2 = np.sort(np.concatenate([a2, bg2])); t2 = t2[(t2 >= 0) & (t2 <= T)]
    return t1, t2

# ----------------------------------------------------------------------
# EDIT THIS to use your real data. Point to two order-book CSVs (a co-moving
# pair, e.g. PFC equity vs PFC futures). If the files are absent, we fall back
# to synthetic data so the whole notebook still runs.
# ----------------------------------------------------------------------

curdate = '2026-02-16'
DATA = {
    "asset1_csv": Path(get_file_path('goldbees', curdate)),   # <-- edit
    "asset2_csv": Path(get_file_path('reliance', curdate)),   # <-- edit
    "label1": "Asset 1",
    "label2": "Asset 2",
}
SYNTH_THETA = 1.5e-3   # true lead-lag (s) used by the synthetic fallback (1.5 ms)

def get_pair(verbose=True):
    """Return (t1, t2, T, meta). Real CSVs if present, else synthetic fallback."""
    p1, p2 = DATA["asset1_csv"], DATA["asset2_csv"]
    if p1.exists() and p2.exists():
        ts1 = load_event_timestamps(p1)
        ts2 = load_event_timestamps(p2)
        t1, t2, T = preprocess_pair(ts1, ts2)
        meta = {"source": "real", "label1": DATA["label1"], "label2": DATA["label2"],
                "theta_true": None}
        if verbose:
            print(f"[real]  {DATA['label1']}: n1={t1.size:,}   "
                  f"{DATA['label2']}: n2={t2.size:,}   T={T:.1f}s")
        return t1, t2, T, meta
    T = 6 * 3600.0   # 6h session, like the paper's T = 21600 s
    rng = np.random.default_rng(2024)
    t1, t2 = simulate_neyman_scott(T, SYNTH_THETA, rng,
                                   rate_parent=2.5, rate_bg1=1.5, rate_bg2=1.5,
                                   jit1=1.5e-4, jit2=1.5e-4)
    meta = {"source": "synthetic", "label1": "Synth A (leader)",
            "label2": "Synth B (follower)", "theta_true": SYNTH_THETA}
    if verbose:
        print(f"[synthetic]  n1={t1.size:,}  n2={t2.size:,}  T={T:.0f}s  "
              f"theta*={SYNTH_THETA*1e3:.3f} ms")
    return t1, t2, T, meta

t1, t2, T, meta = get_pair()
```

### 1c. Visualise the raw event streams

```python
def event_rate(t, T, n_bins=300):
    edges = np.linspace(0, T, n_bins + 1)
    counts, _ = np.histogram(t, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, counts / (edges[1] - edges[0])

fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True)
for a, t, lab, c in [(ax[0], t1, meta["label1"], C_KERN),
                     (ax[1], t2, meta["label2"], C_DS)]:
    cen, rate = event_rate(t, T)
    a.fill_between(cen / 3600, rate, color=c, alpha=0.30)
    a.plot(cen / 3600, rate, color=c, lw=1.0)
    a.set_ylabel("events / s")
    a.set_title(f"{lab}   (n = {t.size:,})", loc="left")
ax[1].set_xlabel("session time (hours from window open)")
fig.suptitle("Best-quote-update intensity over the session", y=0.99, fontweight="bold")
fig.tight_layout()
plt.show()

# zoom: event raster over a 2-second window in the middle of the session
t0 = T / 2
win = 2.0
fig, ax = plt.subplots(figsize=(9.5, 1.9))
m1 = (t1 >= t0) & (t1 < t0 + win)
m2 = (t2 >= t0) & (t2 < t0 + win)
ax.vlines((t1[m1] - t0), 0.55, 0.95, color=C_KERN, lw=0.8)
ax.vlines((t2[m2] - t0), 0.05, 0.45, color=C_DS, lw=0.8)
ax.set_yticks([0.25, 0.75]); ax.set_yticklabels([meta["label2"], meta["label1"]])
ax.set_xlabel("seconds within a 2 s window"); ax.set_ylim(0, 1)
ax.set_title("Event raster (non-synchronous arrivals)", loc="left")
ax.grid(False)
fig.tight_layout(); plt.show()
```

## 2. The DS (Dobrev-Schaumburg) estimator

Partition $[0,T]$ into buckets $I^h_k=(kh,(k+1)h]$. The **raw** and **relative** cross-market
activity at integer offset $\ell$ are

$$
X^{\mathrm{raw}}_h(\ell)=\!\!\sum_{k=|\ell|}^{T/h-1-|\ell|}\!\!
   \mathbf 1\{N_1(I^h_k)>0,\;N_2(I^h_{k+\ell})>0\},
\qquad
X^{\mathrm{rel}}_h(\ell)=\frac{X^{\mathrm{raw}}_h(\ell)}
   {\min\!\Big(\sum_k \mathbf 1\{N_1(I^h_k)>0\},\ \sum_k \mathbf 1\{N_2(I^h_{k+\ell})>0\}\Big)} .
$$

The estimator is $\hat\theta_{\mathrm{DS}}=\hat\ell\,h$ with $\hat\ell\in\arg\max_\ell X^{\mathrm{rel}}_h(\ell)$
over the search grid $G_h=\{\ell\in\mathbb Z:|\ell h|\le r\}$.

**Fast computation.** $X^{\mathrm{raw}}_h(\ell)$ is the cross-correlation of the two binary
_bucket-occupancy_ sequences: it equals the histogram, over occupied-bucket pairs $(k_1,k_2)$,
of the integer lag $k_2-k_1$. We collect those lag differences with the same binary-search trick
used later for the kernel estimator, so the whole DS curve costs one pass — no $T/h$ dense array
(which would be $2.16\times10^{10}$ buckets at $h=1\,\mu s$).

```python
def relevant_differences(t1, t2, a, b):
    """Sorted array of d = y - x (x in t1, y in t2) with d in [a, b].
    Vectorised binary-search range expansion -- the Appendix B core primitive."""
    t1 = np.asarray(t1); t2 = np.asarray(t2)
    if t1.size == 0 or t2.size == 0:
        return np.empty(0)
    lo = np.searchsorted(t2, t1 + a, "left")
    hi = np.searchsorted(t2, t1 + b, "right")
    counts = hi - lo
    total = int(counts.sum())
    if total == 0:
        return np.empty(0)
    rep_lo = np.repeat(lo, counts)
    intra = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    d = t2[rep_lo + intra] - np.repeat(t1, counts)
    d.sort()
    return d

def _count_in_range(sorted_arr, lo, hi):
    if hi < lo:
        return 0
    return int(np.searchsorted(sorted_arr, hi, "right")
               - np.searchsorted(sorted_arr, lo, "left"))

def ds_contrast(t1, t2, h, r, T):
    """Return (lags_seconds, X_rel, X_raw, theta_hat_DS)."""
    L = int(round(r / h))
    a1 = np.unique(np.floor(t1 / h).astype(np.int64))
    a2 = np.unique(np.floor(t2 / h).astype(np.int64))
    K = int(np.ceil(T / h))
    d = relevant_differences(a1.astype(float), a2.astype(float), -L, L)
    d = np.round(d).astype(np.int64)
    Xraw = np.bincount(d + L, minlength=2 * L + 1).astype(float)
    lags = np.arange(-L, L + 1)
    m1 = np.empty(2 * L + 1); m2 = np.empty(2 * L + 1)
    for i, l in enumerate(lags):                      # marginal active buckets in window
        lo, hi = abs(l), K - 1 - abs(l)
        m1[i] = _count_in_range(a1, lo, hi)
        m2[i] = _count_in_range(a2, lo + l, hi + l)
    denom = np.minimum(m1, m2)
    Xrel = np.where(denom > 0, Xraw / denom, 0.0)
    theta = lags[int(np.argmax(Xrel))] * h
    return lags * h, Xrel, Xraw, theta

print("DS estimator defined.")
```

### 2a. DS contrast across bucket sizes $h$

The bucket width $h$ is the DS estimator's main knob. We sweep
$h\in\{1\,\mu s,10\,\mu s,100\,\mu s,1\,ms\}$ over a search range $r$. Watch two things: the
_sharpness_ of the peak, and how the peak location snaps to multiples of $h$ (the discretisation
that motivates the kernel estimator).

```python
r_search = 10 * MS                      # paper uses r = 10 ms (NASDAQ-BATS)
h_grid_ds = [1*US, 10*US, 100*US, 1*MS]

fig, ax = plt.subplots(figsize=(9.5, 4.6))
for h, alpha in zip(h_grid_ds, np.linspace(0.45, 1.0, len(h_grid_ds))):
    lags_s, Xrel, _, th = ds_contrast(t1, t2, h, r_search, T)
    ax.plot(lags_s / MS, Xrel, color=C_DS, alpha=alpha, lw=1.4,
            label=f"h = {h*1e6:>5.0f} us   ->  $\\hat\\theta$ = {th*1e3:+.3f} ms")
    ax.plot(th / MS, Xrel.max(), "o", color=C_DS, alpha=alpha, ms=6)
if meta["theta_true"] is not None:
    ax.axvline(meta["theta_true"] / MS, color=C_TRUE, ls="--", lw=1.4,
               label=f"true $\\theta^*$ = {meta['theta_true']*1e3:.3f} ms")
ax.set_xlabel("lag $\\ell h$  (ms)"); ax.set_ylabel("$X^{\\mathrm{rel}}_h(\\ell)$")
ax.set_title("DS relative cross-market activity vs bucket size", loc="left")
ax.set_xlim(-r_search/MS, r_search/MS); ax.legend(fontsize=9, loc="upper left")
fig.tight_layout(); plt.show()
```

### 2b. Sanity check — recover a manually injected offset

Take asset 1, make a copy shifted by a _known_ constant (so there is no other lead-lag structure),
and confirm the DS contrast peaks exactly there. This isolates the bucketing/offset bookkeeping
before we trust it on real data.

```python
inject = 250 * US                        # known 250 us offset
t2_shift = np.sort(t1 + inject)          # clean self-shift: true lag == inject
t2_shift = t2_shift[(t2_shift >= 0) & (t2_shift <= T)]
lags_s, Xrel, _, th = ds_contrast(t1, t2_shift, h=10*US, r=2*MS, T=T)

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(lags_s / US, Xrel, color=C_DS, lw=1.4)
ax.axvline(inject / US, color=C_TRUE, ls="--", lw=1.5,
           label=f"injected offset = {inject*1e6:.0f} us")
ax.axvline(th / US, color="k", ls=":", lw=1.3,
           label=f"DS peak = {th*1e6:+.1f} us")
ax.set_xlabel("lag (us)"); ax.set_ylabel("$X^{\\mathrm{rel}}_h(\\ell)$")
ax.set_title("DS sanity check: injected vs recovered offset", loc="left")
ax.set_xlim(-2*MS/US, 2*MS/US); ax.legend(fontsize=9)
fig.tight_layout(); plt.show()
print(f"Injected {inject*1e6:.0f} us   ->   DS recovered {th*1e6:+.1f} us")
```

## 3. The kernel CPCF estimator

The paper's estimator is a kernel density estimate of the CPCF:

$$
\hat g_h(u)=\frac{T}{n_1 n_2}\sum_{x\in\mathcal T_1}\sum_{y\in\mathcal T_2}
   K_h(y-x-u),\qquad K_h(t)=\tfrac1h K\!\big(\tfrac th\big),\qquad u\in[-r,r],
$$

with the **triangular kernel** $K_{\mathrm{tri}}(z)=(1-|z|)\mathbf 1_{[-1,1]}(z)$. The estimator is
$\hat\theta_h\in\arg\max_{u\in[-r,r]}\hat g_h(u)$.

**Two computational ideas from Appendix B:**

1. _Don't form all $O(n_1 n_2)$ pairs._ Only differences $d=y-x\in[-r-h,\,r+h]$ can contribute;
   collect them by binary search (`relevant_differences`).
2. _Exact maximiser via kinks._ For the triangular kernel $\hat g_h$ is **piecewise linear**, so
   its maximum sits at a kink. The kink set is
   $U_{\mathrm{kink}}=\big(D\cup(D{+}h)\cup(D{-}h)\cup\{-r,r\}\big)\cap[-r,r]$ where
   $D=\{y-x\}$. Evaluating $\hat g_h$ only there gives the exact $\hat\theta_h$ — no dense grid.

We evaluate $\hat g_h$ on an arbitrary query set in closed form using **prefix sums** of the
sorted differences (the triangular weight $\sum_d(1-|d-u|/h)$ over a window reduces to counts and
partial sums), which is exact and avoids ever materialising the $O(M\times|D|)$ weight matrix.

```python
def cpcf_eval_at(query_u, D, h, T, n1, n2):
    """Exact g_hat_h(query) for the triangular kernel, via prefix sums of sorted D.
    D must be sorted and cover [min(query)-h, max(query)+h]. Scales to any h."""
    q = np.atleast_1d(np.asarray(query_u, float))
    if D.size == 0:
        return np.zeros(q.size)
    P = np.concatenate([[0.0], np.cumsum(D)])          # prefix sums
    lo  = np.searchsorted(D, q - h, "left")
    hi  = np.searchsorted(D, q + h, "right")
    mid = np.clip(np.searchsorted(D, q, "left"), lo, hi)
    cL, cR = mid - lo, hi - mid
    sumL, sumR = P[mid] - P[lo], P[hi] - P[mid]
    # left  (d<=u): 1 - (u-d)/h ;  right (d>u): 1 - (d-u)/h
    kL = cL - (q * cL - sumL) / h
    kR = cR - (sumR - q * cR) / h
    return (kL + kR) / h * (T / (n1 * n2))

def cpcf_naive(query_u, t1, t2, h, T):
    """O(n1*n2) reference for small arrays (correctness check only)."""
    q = np.atleast_1d(np.asarray(query_u, float))
    diffs = (t2[None, :] - t1[:, None]).ravel()
    K = lambda z: np.maximum(0.0, 1 - np.abs(z))
    out = np.array([K((diffs - u) / h).sum() / h for u in q])
    return out * T / (t1.size * t2.size)

def cpcf_kink_eval(t1, t2, h, r):
    """Evaluate g_hat_h on its exact kink set. Returns (cand, vals, D)."""
    D = relevant_differences(t1, t2, -r - h, r + h)
    cand = np.concatenate([D, D + h, D - h, np.array([-r, r])])
    cand = cand[(cand >= -r) & (cand <= r)]
    cand = np.unique(cand) if cand.size else np.array([0.0])
    vals = cpcf_eval_at(cand, D, h, T=globals().get("_T_eval", 1.0),
                        n1=t1.size, n2=t2.size)
    return cand, vals, D

def cpcf_argmax(t1, t2, h, r, T, tol=1e-9):
    """Exact maximiser of g_hat_h over [-r,r]; returns (theta_hat, M_set, max_val)."""
    D = relevant_differences(t1, t2, -r - h, r + h)
    cand = np.concatenate([D, D + h, D - h, np.array([-r, r])])
    cand = cand[(cand >= -r) & (cand <= r)]
    cand = np.unique(cand) if cand.size else np.array([0.0])
    vals = cpcf_eval_at(cand, D, h, T, t1.size, t2.size)
    vmax = float(vals.max())
    M = cand[vals >= vmax - tol * max(1.0, abs(vmax))]
    return float(M.min()), M, vmax        # tie-break: minimum maximiser

print("Kernel CPCF estimator defined.")
```

### 3a. Correctness: fast prefix-sum evaluator vs the naive $O(n_1n_2)$ sum

```python
_rng = np.random.default_rng(0); _T = 100.0
_t1 = np.sort(_rng.uniform(0, _T, 200))
_t2 = np.sort(_t1 + 0.05 + _rng.normal(0, 5e-3, _t1.size)); _t2 = _t2[(_t2>=0)&(_t2<=_T)]
_h, _q = 0.02, np.linspace(-0.2, 0.2, 401)
_D = relevant_differences(_t1, _t2, _q.min()-_h, _q.max()+_h)
g_fast  = cpcf_eval_at(_q, _D, _h, _T, _t1.size, _t2.size)
g_naive = cpcf_naive(_q, _t1, _t2, _h, _T)
print(f"max |fast - naive| = {np.max(np.abs(g_fast-g_naive)):.2e}   (machine precision -> OK)")
assert np.allclose(g_fast, g_naive, atol=1e-9)
```

### 3b. The CPCF $\hat g_h(u)$ across bandwidths

Smaller $h$ resolves a sharper, taller peak but is noisier; larger $h$ smooths it. Note $\hat g_h$
fluctuates around a baseline of $\approx 1$ away from the peak — that is the independent part of
the two processes (where $\lambda_{12}\approx\lambda_1\lambda_2$, so $g\approx 1$). This is the
event-process analogue of the wavelet "$\rho$-by-scale" plots, but on the CPCF rather than returns.

```python
h_grid_k = [1*US, 10*US, 100*US, 1*MS]
u_plot = np.linspace(-r_search, r_search, 4000)

fig, ax = plt.subplots(figsize=(9.5, 4.8))
peaks = []
for h, alpha in zip(h_grid_k, np.linspace(0.40, 1.0, len(h_grid_k))):
    D = relevant_differences(t1, t2, u_plot.min()-h, u_plot.max()+h)
    g = cpcf_eval_at(u_plot, D, h, T, t1.size, t2.size)
    th, _, _ = cpcf_argmax(t1, t2, h, r_search, T)
    peaks.append((h, th))
    ax.plot(u_plot / MS, g, color=C_KERN, alpha=alpha, lw=1.5,
            label=f"h = {h*1e6:>5.0f} us  ->  $\\hat\\theta_h$ = {th*1e3:+.3f} ms")
    g_at = cpcf_eval_at(np.array([th]), D, h, T, t1.size, t2.size)[0]
    ax.plot(th / MS, g_at, "o", color=C_KERN, alpha=alpha, ms=6)
ax.axhline(1.0, color="grey", ls=":", lw=1, label="baseline $g\\approx 1$ (independent)")
if meta["theta_true"] is not None:
    ax.axvline(meta["theta_true"] / MS, color=C_TRUE, ls="--", lw=1.4,
               label=f"true $\\theta^*$ = {meta['theta_true']*1e3:.3f} ms")
ax.set_xlabel("lag $u$  (ms)"); ax.set_ylabel("$\\hat g_h(u)$")
ax.set_title("Kernel CPCF estimate across bandwidths", loc="left")
ax.set_xlim(-r_search/MS, r_search/MS); ax.legend(fontsize=9, loc="upper left")
fig.tight_layout(); plt.show()
```

## 4. Lepski bandwidth selection

The adaptive, self-tuning rule. Over a candidate grid $H_T$, let
$M_h=\arg\max_{u\in[-r,r]}\hat g_h(u)$ be the maximiser set at bandwidth $h$. Define the
set-distance $\bar d(M_h,M_{h'})=\sup\{|x-y|:x\in M_h,\,y\in M_{h'}\}$. Lepski's choice is

$$
\hat h=\min\Big\{h\in H_T:\ \bar d(M_h,M_{h'})\le A_T\,h'\ \text{for all }h'\in H_T,\ h'\ge h\Big\},
$$

i.e. the **smallest** bandwidth whose maximiser stays consistent with every coarser one. We use
$A_T=\log\log T$ (the paper shows the constant in front is not critical), the empirical grid
$H_T=\{1\,\mu s,10\,\mu s,100\,\mu s,1\,ms\}$, and the **minimum** maximiser as the tie-break. The
final estimate is $\hat\theta_{\hat h}=\min M_{\hat h}$.

```python
def maximizer_set(t1, t2, h, r, T, tol=1e-9):
    _, M, _ = cpcf_argmax(t1, t2, h, r, T, tol=tol)
    return M

def lepski_select(t1, t2, H, r, T, A_T=None, tol=1e-9, verbose=True):
    """Lepski-type bandwidth selection. Returns (h_hat, theta_hat, info)."""
    H = sorted(H)
    if A_T is None:
        A_T = np.log(np.log(T))
    Msets = {h: maximizer_set(t1, t2, h, r, T, tol) for h in H}
    def dbar(Ma, Mb):
        return float(np.max(np.abs(Ma[:, None] - Mb[None, :])))
    rows, h_hat = [], H[-1]
    chosen_found = False
    for h in H:                                        # ascending: smallest first
        checks = [(hp, dbar(Msets[h], Msets[hp]), A_T * hp) for hp in H if hp >= h]
        ok = all(d <= thr for _, d, thr in checks)
        rows.append((h, float(np.min(Msets[h])), ok))
        if ok and not chosen_found:
            h_hat, chosen_found = h, True
    theta_hat = float(np.min(Msets[h_hat]))
    info = {"A_T": A_T, "Msets": Msets, "rows": rows, "H": H}
    if verbose:
        print(f"A_T = log log T = {A_T:.3f}")
        for h, thm, ok in rows:
            mark = " <-- selected" if (h == h_hat) else ""
            print(f"  h = {h*1e6:7.1f} us   min M_h = {thm*1e3:+.4f} ms   "
                  f"stable={str(ok):5s}{mark}")
        print(f"\nLepski:  h_hat = {h_hat*1e6:.1f} us   "
              f"theta_hat = {theta_hat*1e3:+.4f} ms")
    return h_hat, theta_hat, info

H_T = [1*US, 10*US, 100*US, 1*MS]
h_hat, theta_lepski, lep_info = lepski_select(t1, t2, H_T, r_search, T)
```

### 4a. Visualising the selection: maximiser stability vs bandwidth

```python
H = lep_info["H"]; A_T = lep_info["A_T"]
hs   = np.array(H)
thms = np.array([float(np.min(lep_info["Msets"][h])) for h in H])

fig, ax = plt.subplots(figsize=(9, 4.4))
# tolerance band A_T * h around each bandwidth's maximiser (in ms)
ax.fill_between(hs*1e6, (thms - A_T*hs)/MS, (thms + A_T*hs)/MS,
                color=C_KERN, alpha=0.12, label="$\\pm A_T\\,h$ band")
ax.plot(hs*1e6, thms/MS, "o-", color=C_KERN, lw=1.6, ms=7, label="$\\min M_h$")
ax.axhline(theta_lepski/MS, color=C_ACCENT, ls="-", lw=1.6,
           label=f"$\\hat\\theta_{{\\hat h}}$ = {theta_lepski*1e3:+.3f} ms")
ax.axvline(h_hat*1e6, color=C_ACCENT, ls="--", lw=1.3,
           label=f"selected $\\hat h$ = {h_hat*1e6:.0f} us")
if meta["theta_true"] is not None:
    ax.axhline(meta["theta_true"]/MS, color=C_TRUE, ls="--", lw=1.4,
               label=f"true $\\theta^*$ = {meta['theta_true']*1e3:.3f} ms")
ax.set_xscale("log")
ax.set_xlabel("bandwidth $h$  (us, log scale)"); ax.set_ylabel("maximiser  (ms)")
ax.set_title("Lepski selection: maximiser stability across bandwidths", loc="left")
ax.legend(fontsize=9, loc="best")
fig.tight_layout(); plt.show()
```

## 5. Comparison panel — DS vs kernel CPCF (paper Figure 1)

The natural thesis figure: the DS contrast $X^{\mathrm{rel}}_h(\ell)$ in **red** against the kernel
CPCF $\hat g_{\hat h}(u)$ at the Lepski-selected bandwidth in **blue**, on shared axes. The DS curve
is jagged and discretised; the kernel curve is smooth with a clean, continuously-located peak — the
whole point of the paper.

```python
h_ds_cmp = 1*US                                  # DS at its finest bucket (paper)
lags_s, Xrel, _, th_ds = ds_contrast(t1, t2, h_ds_cmp, r_search, T)
u_cmp = np.linspace(-r_search, r_search, 5000)
D = relevant_differences(t1, t2, u_cmp.min()-h_hat, u_cmp.max()+h_hat)
g_cmp = cpcf_eval_at(u_cmp, D, h_hat, T, t1.size, t2.size)

fig, ax1 = plt.subplots(figsize=(10, 4.8))
ax1.plot(lags_s/MS, Xrel, color=C_DS, lw=1.0, alpha=0.9,
         label=f"DS $X^{{\\mathrm{{rel}}}}_h$  (h={h_ds_cmp*1e6:.0f} us)")
ax1.set_xlabel("lag  (ms)"); ax1.set_ylabel("$X^{\\mathrm{rel}}_h(\\ell)$", color=C_DS)
ax1.tick_params(axis="y", labelcolor=C_DS)

ax2 = ax1.twinx(); ax2.grid(False)
ax2.plot(u_cmp/MS, g_cmp, color=C_KERN, lw=1.8,
         label=f"kernel $\\hat g_{{\\hat h}}$  ($\\hat h$={h_hat*1e6:.0f} us)")
ax2.set_ylabel("$\\hat g_{\\hat h}(u)$", color=C_KERN)
ax2.tick_params(axis="y", labelcolor=C_KERN)

ax1.axvline(th_ds/MS, color=C_DS, ls=":", lw=1.3)
ax2.axvline(theta_lepski/MS, color=C_KERN, ls="--", lw=1.4)
if meta["theta_true"] is not None:
    ax1.axvline(meta["theta_true"]/MS, color=C_TRUE, ls="--", lw=1.4)

lines = ax1.get_lines()[:1] + ax2.get_lines()[:1]
ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9)
ax1.set_xlim(-r_search/MS, r_search/MS)
ax1.set_title("Contrast functions: DS (red) vs kernel CPCF (blue)", loc="left")
fig.tight_layout(); plt.show()

print(f"DS      theta_hat = {th_ds*1e3:+.4f} ms")
print(f"Kernel  theta_hat = {theta_lepski*1e3:+.4f} ms  (Lepski h_hat = {h_hat*1e6:.0f} us)")
if meta["theta_true"] is not None:
    print(f"truth   theta*    = {meta['theta_true']*1e3:+.4f} ms")
```

## 6. Synthetic validation with a known $\theta^{*}$

We now stress-test both estimators against ground truth. First, the minimal known-shift model
$\mathcal{T}_2=\{t+\theta^{*}+\varepsilon\}$ (clean CPCF spike), then an RMSE comparison across
observation-window lengths $T$—echoing the paper's Figure 2, where the Lepski-selected kernel
estimator should match or beat the best DS bucket size _without manual tuning_.

```python
rng = np.random.default_rng(11)
T_syn = 4000.0
theta_star = 0.63e-3                        # 0.63 ms (deliberately off the 100us DS grid)
t1s, t2s = simulate_lagged_pair(rate=4.0, T=T_syn, theta=theta_star,
                                jitter_sd=8e-5, rng=rng)
r_syn = 5*MS
u = np.linspace(-r_syn, r_syn, 4000)
D = relevant_differences(t1s, t2s, u.min()-10*US, u.max()+10*US)
g_demo = cpcf_eval_at(u, D, 10*US, T_syn, t1s.size, t2s.size)
th_k, _, _ = cpcf_argmax(t1s, t2s, 10*US, r_syn, T_syn)
_, _, _, th_d = ds_contrast(t1s, t2s, 10*US, r_syn, T_syn)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(u/MS, g_demo, color=C_KERN, lw=1.6, label="$\\hat g_h(u)$  (h=10 us)")
ax.axvline(theta_star/MS, color=C_TRUE, ls="--", lw=1.5,
           label=f"true $\\theta^*$ = {theta_star*1e3:.3f} ms")
ax.axvline(th_k/MS, color=C_KERN, ls=":", lw=1.3,
           label=f"kernel $\\hat\\theta$ = {th_k*1e3:.3f} ms")
ax.axvline(th_d/MS, color=C_DS, ls=":", lw=1.3,
           label=f"DS $\\hat\\theta$ = {th_d*1e3:.3f} ms")
ax.set_xlabel("lag $u$ (ms)"); ax.set_ylabel("$\\hat g_h(u)$")
ax.set_title("Known-shift recovery (Poisson leader + jitter)", loc="left")
ax.set_xlim(-r_syn/MS, r_syn/MS); ax.legend(fontsize=9)
fig.tight_layout(); plt.show()
```

### 6a. RMSE vs window length $T$ — DS grid vs Lepski (paper Fig. 2 style)

```python
T_list = [1000, 2000, 4000, 8000]
h_ds_list = [1*US, 10*US, 100*US, 1*MS]
n_rep = 12
theta_star = 0.63e-3
r_mc = 5*MS

def rmse(est, truth):
    e = np.asarray(est) - truth
    return float(np.sqrt(np.mean(e**2)))

ds_rmse  = {h: [] for h in h_ds_list}
lep_rmse = []
rng = np.random.default_rng(2025)
for T_mc in T_list:
    ds_acc = {h: [] for h in h_ds_list}; lep_acc = []
    for _ in range(n_rep):
        a, b = simulate_neyman_scott(T_mc, theta_star, rng, rate_parent=3.0,
                                     rate_bg1=1.0, rate_bg2=1.0, jit1=1e-4, jit2=1e-4)
        for h in h_ds_list:
            ds_acc[h].append(ds_contrast(a, b, h, r_mc, T_mc)[3])
        _, th_lep, _ = lepski_select(a, b, h_ds_list, r_mc, T_mc, verbose=False)
        lep_acc.append(th_lep)
    for h in h_ds_list:
        ds_rmse[h].append(rmse(ds_acc[h], theta_star))
    lep_rmse.append(rmse(lep_acc, theta_star))

fig, ax = plt.subplots(figsize=(9, 4.6))
for h, c in zip(h_ds_list, plt.cm.Reds(np.linspace(0.45, 0.95, len(h_ds_list)))):
    ax.plot(T_list, np.array(ds_rmse[h])*1e6, "o--", color=c, lw=1.3, ms=6,
            label=f"DS  h={h*1e6:.0f} us")
ax.plot(T_list, np.array(lep_rmse)*1e6, "s-", color=C_KERN, lw=2.0, ms=7,
        label="Kernel + Lepski")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("observation window  T  (s, log)")
ax.set_ylabel("RMSE of $\\hat\\theta$  (us, log)")
ax.set_title("Estimator accuracy vs sample size", loc="left")
ax.legend(fontsize=9, ncol=2)
fig.tight_layout(); plt.show()

print("RMSE (us):")
for h in h_ds_list:
    print(f"  DS h={h*1e6:6.0f}us : " + "  ".join(f"{v*1e6:7.1f}" for v in ds_rmse[h]))
print("  Kernel+Lepski : " + "  ".join(f"{v*1e6:7.1f}" for v in lep_rmse))
print("  (columns: T =", T_list, ")")
```

## 7. End-to-end application to a ticker pair

Pulls it all together on the configured pair (real if you set `DATA`, else synthetic). Produces the
final lead-lag estimate and a summary figure. To run on your data: set the two CSV paths in the
`DATA` dict (Section 1b) and, if you know the exchange clock, pass `session_open_ns`/
`session_close_ns` to `preprocess_pair`. For a co-moving NSE pair (e.g. PFC equity vs PFC futures),
a search range $r$ of a few milliseconds is usually ample.

```python
def run_leadlag(t1, t2, T, label1, label2, r=10*MS, H=None, theta_true=None):
    if H is None:
        H = [1*US, 10*US, 100*US, 1*MS]
    h_hat, theta_hat, info = lepski_select(t1, t2, H, r, T, verbose=False)
    _, _, _, theta_ds = ds_contrast(t1, t2, 1*US, r, T)
    lead = label1 if theta_hat > 0 else label2
    follow = label2 if theta_hat > 0 else label1
    print("="*60)
    print(f"  {label1}  vs  {label2}")
    print(f"  n1 = {t1.size:,}   n2 = {t2.size:,}   T = {T:.1f}s")
    print("-"*60)
    print(f"  DS (h=1us)        theta = {theta_ds*1e6:+.1f} us")
    print(f"  Kernel + Lepski   theta = {theta_hat*1e6:+.1f} us   (h_hat={h_hat*1e6:.0f}us)")
    if theta_true is not None:
        print(f"  ground truth      theta = {theta_true*1e6:+.1f} us")
    print(f"  => {lead} LEADS {follow} by {abs(theta_hat)*1e6:.1f} us")
    print("="*60)
    return h_hat, theta_hat

h_hat, theta_hat = run_leadlag(t1, t2, T, meta["label1"], meta["label2"],
                               r=r_search, H=H_T, theta_true=meta["theta_true"])

# final summary figure
u = np.linspace(-r_search, r_search, 5000)
D = relevant_differences(t1, t2, u.min()-h_hat, u.max()+h_hat)
g = cpcf_eval_at(u, D, h_hat, T, t1.size, t2.size)
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.plot(u/MS, g, color=C_KERN, lw=1.8, label=f"$\\hat g_{{\\hat h}}(u)$, $\\hat h$={h_hat*1e6:.0f}us")
ax.axvline(theta_hat/MS, color=C_ACCENT, lw=1.8,
           label=f"$\\hat\\theta$ = {theta_hat*1e3:+.4f} ms")
ax.axvline(0, color="grey", lw=0.8)
if meta["theta_true"] is not None:
    ax.axvline(meta["theta_true"]/MS, color=C_TRUE, ls="--", lw=1.4,
               label=f"true $\\theta^*$ = {meta['theta_true']*1e3:.3f} ms")
ax.fill_betweenx([g.min(), g.max()], 0, theta_hat/MS, color=C_ACCENT, alpha=0.08)
ax.set_xlabel("lag $u$ (ms)"); ax.set_ylabel("$\\hat g_{\\hat h}(u)$")
ttl = f"{meta['label1']} leads {meta['label2']}" if theta_hat > 0 else \
      f"{meta['label2']} leads {meta['label1']}"
ax.set_title(f"Lead-lag CPCF — {ttl} by {abs(theta_hat)*1e6:.1f} us", loc="left")
ax.set_xlim(-r_search/MS, r_search/MS); ax.legend(fontsize=9)
fig.tight_layout(); plt.show()
```

## 8. Notes, gotchas & extensions

- **Units.** Everything internal is in **seconds**; nanoseconds appear only inside the loaders.
  Keep it that way — a $10^9$ slip is silent.
- **The CPCF is not a price cross-correlation.** It is the cross-intensity of the two _event_
  processes, normalised by $\lambda_1\lambda_2$. Do not feed it returns; do not mix it with the
  wavelet estimator's outputs.
- **Normalisation $T/(n_1n_2)$** must be applied or the Lepski comparison misbehaves; it is baked
  into `cpcf_eval_at`. Away from the peak $\hat g_h\to 1$, which is a free correctness check.
- **Search range $r$.** Too large and the tails go flat and noisy. Set $r$ from what your
  Hoffmann-Rosenbaum-Yoshida / Hayashi-Koike estimates suggest as a plausible lag; a few ms is
  typical for a tightly-coupled NSE pair.
- **Thin tick data.** The DS estimator degrades when events are sparse (its curve gets jagged) —
  exactly the regime where the kernel estimator wins most visibly. If a real pair is very thin,
  expect the DS / kernel gap in Section 5 to widen.
- **Performance.** `relevant_differences` materialises all pairs with $|y-x|\le r+h$. For very
  active pairs and large $r$ this can be large; shrink $r$, or process the session in
  sub-windows and pool the difference arrays (the CPCF is additive over disjoint pairs once
  scaled by the same $T/(n_1n_2)$).
- **Exact vs grid maximiser.** `cpcf_argmax` uses the exact kink set (Appendix B). The dense-grid
  plots are for visualisation; the reported $\hat\theta$ values come from the kink maximiser.
- **Extensions worth trying for the thesis:** cross-validated bandwidth (Appendix C) as an
  alternative to Lepski; the uniform kernel (cross-correlation histogram) vs triangular; and a
  time-of-day stability scan by re-running `run_leadlag` on disjoint intra-session windows.
