# OU Pair Trading Backtest

## PFC Equity (14299) vs PFC Futures (49962)

**Strategy overview:**

- Spread = log(Futures mid) − β · log(Equity mid), with per-day OLS hedge ratio β
- Fit an Ornstein–Uhlenbeck process to the spread on the first 60% of each day (walk-forward)
- Derive optimal entry threshold a\* via Bertram (2010): maximise expected return per unit time
- Transaction costs pulled directly from the live orderbook bid-ask + NSE fixed charges
- All positions closed at session end — no overnight exposure

**Filename convention expected:** `{token}_{day}_{month}_{year}_OBDATA.csv`

---

## Cell 1 — ⚙️ SET YOUR FILE PATHS HERE

This is the **only cell you need to edit.**

**Single day:** point `EQUITY_PATH` and `FUTURES_PATH` at the two CSV files directly.
**All of December:** point them at two folders — one containing all equity CSVs, one containing all futures CSVs. Files are matched by date automatically.

```python
# ─────────────────────────────────────────────────────────────────────────────
# SET THESE THREE PATHS BEFORE RUNNING
# ─────────────────────────────────────────────────────────────────────────────

# Single day — point at the actual CSV files:
EQUITY_PATH  = "./Data/Shaunak Dataset/PFC (1)/"
FUTURES_PATH = "./Data/Shaunak Dataset/PFCFUT (3)/"

# Multi-day — point at folders instead:
# EQUITY_PATH  = "path/to/equity_folder/"
# FUTURES_PATH = "path/to/futures_folder/"

# Output folder (created automatically if it doesn't exist)
OUT_DIR = "./results"
# ─────────────────────────────────────────────────────────────────────────────

```

## Cell 2 — Imports & Constants

```python
import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import seaborn as sns
from scipy.optimize import minimize, minimize_scalar
from scipy.integrate import quad
from scipy.stats import norm as sp_norm
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='muted')
%matplotlib inline
plt.rcParams['figure.dpi'] = 120

# ── Instrument constants ──────────────────────────────────────────────────────
EQUITY_TOKEN  = '14299'
FUTURES_TOKEN = '49962'
LOT_SIZE      = 1300          # PFC futures lot size (shares per lot)
RESAMPLE_FREQ = '5s'          # resample tick data to 5-second bars
SESSION_START = pd.Timestamp('09:15:00').time()
SESSION_END   = pd.Timestamp('15:25:00').time()

# ── NSE per-side fixed costs (basis points) ───────────────────────────────────
BROK_EQ      = 2.0    # brokerage equity
BROK_FUT     = 2.0    # brokerage futures
EXCH_EQ      = 0.50   # exchange + SEBI equity
EXCH_FUT     = 0.25   # exchange + SEBI futures
STT_EQ_INTRA = 2.5    # intraday equity STT (0.025%, both sides)
STT_FUT      = 1.25   # futures STT (0.0125%, sell side)

COLORS = {
    'blue':   '#4C72B0',
    'orange': '#DD8452',
    'green':  '#55A868',
    'red':    '#C44E52',
    'purple': '#8172B2',
    'brown':  '#937860',
}
print("Imports OK")

```

## Cell 3 — File Discovery

```python
def discover_file_pairs(equity_path, futures_path):
    """
    Accepts either two file paths (single day) or two directories (multi-day).
    Multi-day: matches files by date parsed from {token}_{d}_{m}_{y}_OBDATA.csv.
    """
    def is_csv(p): return len(p)>4 and p[-4:] == '.csv'
    def is_dir(p):  return os.path.isdir(p)

    # Case A: both are files
    if is_csv(equity_path) and is_csv(futures_path):
        def extract_date(fpath):
            m = re.search(r'_(\d+)_(\d+)_(\d+)_OBDATA', os.path.basename(fpath), re.I)
            if m:
                d, mo, y = m.group(1), m.group(2), m.group(3)
                try:
                    return pd.Timestamp(f"{y}-{int(mo):02d}-{int(d):02d}").date()
                except Exception:
                    pass
            return pd.Timestamp.today().date()

        date = extract_date(equity_path)
        pairs = [{'date': date, 'eq': equity_path, 'fut': futures_path}]
        print(f"Single-day mode: {date}")
        print(f"  EQ  = {equity_path}")
        print(f"  FUT = {futures_path}")
        return pairs

    # # Case B: both are directories
    if is_dir(equity_path) and is_dir(futures_path):
        pattern = re.compile(r'^(\d+)_(\d+)_(\d+)_(\d+)_OBDATA\.csv$', re.IGNORECASE)
        eq_files, fut_files = {}, {}

        for fname in os.listdir(equity_path):
            m = pattern.match(fname)
            if m:
                token, d, mo, y = m.groups()
                try:
                    date = pd.Timestamp(f"{y}-{int(mo):02d}-{int(d):02d}").date()
                    eq_files[date] = os.path.join(equity_path, fname)
                except Exception:
                    pass

        for fname in os.listdir(futures_path):
            m = pattern.match(fname)
            if m:
                token, d, mo, y = m.groups()
                try:
                    date = pd.Timestamp(f"{y}-{int(mo):02d}-{int(d):02d}").date()
                    fut_files[date] = os.path.join(futures_path, fname)
                except Exception:
                    pass

        common = sorted(set(eq_files) & set(fut_files))
        pairs  = [{'date': d, 'eq': eq_files[d], 'fut': fut_files[d]} for d in common]
        print(f"Multi-day mode: found {len(pairs)} date pair(s)")
        for p in pairs:
            print(f"  {p['date']}  EQ={os.path.basename(p['eq'])}  FUT={os.path.basename(p['fut'])}")
        return pairs

    raise ValueError(
        f"Both paths must be files or both must be directories.\n"
        f"  equity_path  = '{equity_path}'\n"
        f"  futures_path = '{futures_path}'"
    )

```

```python
discover_file_pairs(EQUITY_PATH, FUTURES_PATH)
```

## Cell 4 — Data Loading & Cleaning

```python
def load_and_clean(fpath, token):
    """
    Load one CSV, parse nanosecond timestamps to IST, compute mid-price
    and bid-ask half-spread in bps.
    Mid = (bid_L0 + ask_L0) / 2, with LTP fallback when one side is zero.
    """
    df = pd.read_csv(fpath)
    df['dt'] = (pd.to_datetime(df['timestamp'], unit='ns', utc=True)
                  .dt.tz_convert('Asia/Kolkata'))
    df = df.sort_values('dt').reset_index(drop=True)

    bid = df['bid_price_L0'].replace(0.0, np.nan)
    ask = df['ask_price_L0'].replace(0.0, np.nan)
    ltp = df['ltp'].replace(0.0, np.nan)

    mid = (bid + ask) / 2.0
    mid = mid.fillna(ltp)
    df['mid'] = mid

    # Half-spread in bps; clip extreme values during book-build phase
    spread_bps = (ask - bid) / ((bid + ask) / 2) * 10000 / 2
    df['half_spread_bps'] = spread_bps.clip(0, 500)

    df = df.set_index('dt')
    return df[['mid', 'half_spread_bps', 'ltp']]

def resample_bars(df, freq):
    """Resample tick data to regular bars; use last mid and median half-spread."""
    bars = df.resample(freq).agg(
        mid=('mid', 'last'),
        half_spread_bps=('half_spread_bps', 'median'),
        tick_count=('mid', 'count'),
    )
    bars = bars.dropna(subset=['mid'])
    return bars[bars['mid'] > 0]

def filter_session(df):
    """Keep only market hours (09:15 – 15:25 IST)."""
    t = df.index.time
    return df[(t >= SESSION_START) & (t <= SESSION_END)]

```

## Cell 5 — Spread Construction

The spread is defined as:

$$X_t = \log(F_t) - \hat{\beta} \cdot \log(S_t) - \hat{\alpha}$$

where $\hat{\beta}$ and $\hat{\alpha}$ are estimated by OLS per day.

```python
def build_spread_for_day(eq_bars, fut_bars):
    """
    Align equity and futures bars on the same timestamps.
    Estimate hedge ratio beta via OLS: log(Fut) = alpha + beta * log(Eq).
    Spread = log(Fut) - beta*log(Eq) - alpha.
    """
    combined = pd.DataFrame({
        'eq_mid':  eq_bars['mid'],
        'fut_mid': fut_bars['mid'],
        'eq_hs':   eq_bars['half_spread_bps'],
        'fut_hs':  fut_bars['half_spread_bps'],
    }).dropna(subset=['eq_mid', 'fut_mid'])

    if len(combined) < 40:
        return None

    log_eq  = np.log(combined['eq_mid'])
    log_fut = np.log(combined['fut_mid'])

    X = sm.add_constant(log_eq.values)
    ols = sm.OLS(log_fut.values, X).fit()
    alpha_ols, beta_ols = ols.params[0], ols.params[1]

    combined['log_eq']  = log_eq
    combined['log_fut'] = log_fut
    combined['spread']  = log_fut - beta_ols * log_eq - alpha_ols
    combined['beta']    = beta_ols
    combined['alpha']   = alpha_ols
    combined['eq_hs']   = combined['eq_hs'].fillna(combined['eq_hs'].median())
    combined['fut_hs']  = combined['fut_hs'].fillna(combined['fut_hs'].median())

    return combined

```

## Cell 6 — OU Parameter Estimation (MLE)

The spread $X_t$ follows:

$$dX_t = \mu(\theta - X_t)\,dt + \sigma\,dB_t$$

Sampled at interval $\Delta t$, the exact transition density is:

$$X_{t+\Delta t} \mid X_t \sim \mathcal{N}\!\left(\theta + (X_t - \theta)e^{-\mu\Delta t},\; \frac{\sigma^2(1 - e^{-2\mu\Delta t})}{2\mu}\right)$$

Parameters $(\mu, \theta, \sigma)$ are estimated by maximising the log-likelihood.

```python
def estimate_ou_mle(spread, dt):
    """
    Exact MLE for OU parameters from discretely-observed spread.
    dt: observation interval as fraction of a trading day.
    Returns dict with mu, theta, sigma, sigma_eq, half_life_bars, half_life_sec.
    """
    if len(spread) < 25:
        return None
    x, y = spread[:-1], spread[1:]

    def neg_ll(params):
        mu, theta, sigma = params
        if mu <= 1e-6 or sigma <= 1e-6:
            return 1e12
        e  = np.exp(-mu * dt)
        e2 = np.exp(-2 * mu * dt)
        mn = theta + (x - theta) * e
        vr = sigma**2 * (1 - e2) / (2 * mu)
        if vr <= 0:
            return 1e12
        return 0.5 * np.sum(np.log(2 * np.pi * vr) + (y - mn)**2 / vr)

    # OLS warm-start for the optimiser
    try:
        sl, ic = np.polyfit(x, y, 1)
        mu0 = max(-np.log(max(sl, 1e-8)) / dt, 1e-3)
        th0 = ic / (1 - sl) if abs(1 - sl) > 1e-6 else float(np.mean(spread))
        sg0 = max(np.std(y - sl * x - ic) / np.sqrt(dt), 1e-6)
    except Exception:
        mu0, th0, sg0 = 1.0, float(np.mean(spread)), float(np.std(spread))

    res = minimize(neg_ll, x0=[mu0, th0, sg0], method='Nelder-Mead',
                   options={'xatol': 1e-10, 'fatol': 1e-10, 'maxiter': 20000})

    mu, theta, sigma = res.x
    if mu <= 0 or sigma <= 0:
        return None

    dt_sec   = dt * 6.25 * 3600        # seconds per bar
    hl_bars  = np.log(2) / mu           # half-life in bars
    hl_sec   = hl_bars * dt_sec / dt    # half-life in wall-clock seconds
    sigma_eq = sigma / np.sqrt(2 * mu)  # equilibrium standard deviation

    return dict(mu=mu, theta=theta, sigma=sigma,
                sigma_eq=sigma_eq, half_life_bars=hl_bars, half_life_sec=hl_sec)

```

## Cell 7 — Transaction Cost Model

Total round-trip cost in log-spread units:

$$c = 2 \left( c^{\text{fut}}_{\text{log}} + \beta \cdot c^{\text{eq}}_{\text{log}} \right)$$

where each leg's cost in bps = half-spread + brokerage + exchange fee + STT.

```python
def roundtrip_cost_log_units(eq_mid, fut_mid, eq_hs_bps, fut_hs_bps, beta):
    """
    Total round-trip transaction cost expressed in log-spread units.
    Covers: effective bid-ask spread (from orderbook) + NSE fixed charges.
    """
    eq_hs_bps  = eq_hs_bps  if np.isfinite(eq_hs_bps)  else 5.0
    fut_hs_bps = fut_hs_bps if np.isfinite(fut_hs_bps) else 5.0

    eq_cost_bps  = eq_hs_bps  + BROK_EQ  + EXCH_EQ  + STT_EQ_INTRA
    fut_cost_bps = fut_hs_bps + BROK_FUT + EXCH_FUT + STT_FUT

    # bps → log units (bps / 10000 ≈ log difference for small values)
    eq_cost_log  = eq_cost_bps  / 10000
    fut_cost_log = fut_cost_bps / 10000

    # Spread = log_fut - beta*log_eq  →  cost in spread units; ×2 for round-trip
    return 2 * (fut_cost_log + beta * eq_cost_log)

```

## Cell 8 — Optimal Entry Threshold (Bertram 2010)

Maximise expected return per unit time:

$$\rho(a) = \frac{a - c}{\mathbb{E}[\tau(a \to 0)]}$$

where $\mathbb{E}[\tau(a \to 0)]$ is the first-passage time of the OU process from entry $a$ to the mean $\theta = 0$, computed via the Ricciardi–Sato integral formula.

```python
def _first_passage_time(start, target, sigma_eq, mu):
    """
    Expected first-passage time E[tau | X_0=start → target] for OU with theta=0.
    Uses the Ricciardi-Sato integral formula.
    """
    if abs(start - target) < 1e-12:
        return 0.0

    def integrand(u):
        z = u / sigma_eq
        return np.exp(z**2 / 2) * sp_norm.cdf(z)

    lo, hi = min(start, target), max(start, target)
    val, _ = quad(integrand, lo, hi, limit=300, epsabs=1e-9, epsrel=1e-9)
    sgn = 1 if start > target else -1
    return sgn * np.sqrt(2 * np.pi) / (sigma_eq * mu) * val

def optimal_thresholds(mu, theta, sigma, cost_c):
    """
    Find a* = argmax rho(a) via grid search + bounded refinement.
    Returns a_star, rho_star, and whether the strategy is profitable.
    """
    sigma_eq = sigma / np.sqrt(2 * mu)

    def rho(a):
        profit = a - cost_c
        if profit <= 0:
            return -np.inf
        try:
            tau = _first_passage_time(a, 0.0, sigma_eq, mu)
        except Exception:
            return -np.inf
        return profit / tau if tau > 1e-12 else -np.inf

    a_grid   = np.linspace(cost_c * 1.05, sigma_eq * 5, 80)
    rho_grid = np.array([rho(a) for a in a_grid])
    valid    = rho_grid > -np.inf

    if not valid.any():
        return dict(a_star=np.nan, b_star=0.0, rho_star=0.0,
                    profitable=False, sigma_eq=sigma_eq, cost_c=cost_c)

    best_a = a_grid[np.argmax(rho_grid)]
    best_r = rho_grid[np.argmax(rho_grid)]

    try:
        res = minimize_scalar(lambda a: -rho(a),
                              bounds=(cost_c * 1.001, sigma_eq * 6),
                              method='bounded')
        if np.isfinite(res.fun) and -res.fun > best_r:
            best_a, best_r = res.x, -res.fun
    except Exception:
        pass

    return dict(a_star=best_a, b_star=0.0, rho_star=best_r,
                profitable=best_r > 0, sigma_eq=sigma_eq, cost_c=cost_c)

```

## Cell 9 — Backtest Engine

**Entry:** $|X_t - \theta| > a^*$
**Exit:** $|X_t - \theta| < 0.10 \cdot a^*$ (mean reversion) **or** stop-loss at $3 \times a^*$ **or** end of session

```python
def backtest_day(day_df, ou, thresh):
    """
    Simulate trading on the test portion of one day.
    Entry when spread deviates beyond a_star, exit at near-mean or stop-loss.
    All trades are for 1 lot (1300 shares).
    """
    EXIT_BAND = 0.10   # exit within 10% of theta
    STOP_MULT = 3.0    # stop-loss at 3x entry threshold

    theta  = ou['theta']
    a_star = thresh['a_star']
    trades = []
    pos    = None

    rows = list(day_df.iterrows())
    for i, (ts, row) in enumerate(rows):
        sp = row['spread']
        if not np.isfinite(sp):
            continue

        cost_here = roundtrip_cost_log_units(
            row['eq_mid'], row['fut_mid'],
            row['eq_hs'], row['fut_hs'], row['beta'])

        dev     = sp - theta
        is_last = (i == len(rows) - 1)

        if pos is None:
            # Entry
            if abs(dev) > a_star:
                pos = dict(
                    entry_time=ts, entry_spread=sp,
                    entry_eq_mid=row['eq_mid'], entry_fut_mid=row['fut_mid'],
                    direction=(-1 if dev > 0 else +1),  # SHORT if spread too high
                    cost_entry=cost_here,
                    beta=row['beta'], theta=theta, a_star=a_star,
                    bar_idx=i,
                )
        else:
            # Exit
            at_mean = abs(sp - theta) < EXIT_BAND * a_star
            stop    = abs(sp - theta) > STOP_MULT * a_star
            eod     = is_last

            if at_mean or stop or eod:
                gross   = pos['direction'] * (pos['entry_spread'] - sp)
                net_pnl = gross - pos['cost_entry'] - cost_here
                pnl_inr = net_pnl * pos['entry_fut_mid'] * LOT_SIZE

                trades.append(dict(
                    entry_time    = pos['entry_time'],
                    exit_time     = ts,
                    direction     = 'SHORT' if pos['direction'] == -1 else 'LONG',
                    entry_spread  = pos['entry_spread'],
                    exit_spread   = sp,
                    theta         = theta,
                    a_star        = a_star,
                    entry_eq_mid  = pos['entry_eq_mid'],
                    entry_fut_mid = pos['entry_fut_mid'],
                    exit_eq_mid   = row['eq_mid'],
                    exit_fut_mid  = row['fut_mid'],
                    gross_log     = gross,
                    cost_log      = pos['cost_entry'] + cost_here,
                    net_pnl_log   = net_pnl,
                    pnl_inr       = pnl_inr,
                    exit_reason   = 'mean' if at_mean else ('stop' if stop else 'eod'),
                    duration_bars = i - pos['bar_idx'],
                ))
                pos = None

    return trades

```

## Cell 10 — Main Loop (Walk-Forward Backtest)

```python
def run_all(equity_path, futures_path, out_dir):
    """
    For each date pair:
      1. Load & clean both CSVs
      2. Resample to 5s bars, filter to market hours
      3. Build log-spread with OLS hedge ratio
      4. Estimate OU params on first 60% of day (train)
      5. Compute optimal thresholds from cost model
      6. Trade on remaining 40% (test)
    """
    os.makedirs(out_dir, exist_ok=True)
    pairs = discover_file_pairs(equity_path, futures_path)
    if not pairs:
        raise FileNotFoundError("No matching equity+futures file pairs found.")

    all_trades    = []
    ou_log        = []
    daily_spreads = {}
    daily_dfs     = {}

    for p in pairs:
        date = p['date']
        print(f"\n{'─'*55}")
        print(f"Processing {date} ...")

        eq_raw  = load_and_clean(p['eq'],  EQUITY_TOKEN)
        fut_raw = load_and_clean(p['fut'], FUTURES_TOKEN)

        eq_bars  = filter_session(resample_bars(eq_raw,  RESAMPLE_FREQ))
        fut_bars = filter_session(resample_bars(fut_raw, RESAMPLE_FREQ))

        day_df = build_spread_for_day(eq_bars, fut_bars)
        if day_df is None:
            print("  Skipped — insufficient overlapping bars.")
            continue

        daily_spreads[date] = day_df['spread'].copy()
        daily_dfs[date]     = day_df.copy()

        adf_p = adfuller(day_df['spread'].dropna(), autolag='AIC')[1]
        print(f"  Bars: {len(day_df)} | ADF p={adf_p:.4f} "
              f"{'✓ stationary' if adf_p < 0.05 else '✗ non-stationary'}")

        split = int(len(day_df) * 0.60)
        train = day_df.iloc[:split]
        test  = day_df.iloc[split:]

        dt_frac = pd.Timedelta(RESAMPLE_FREQ).total_seconds() / (6.25 * 3600)
        ou = estimate_ou_mle(train['spread'].values, dt=dt_frac)
        if ou is None:
            print("  OU estimation failed.")
            continue

        beta_med    = test['beta'].median()
        eq_hs_med   = test['eq_hs'].median()
        fut_hs_med  = test['fut_hs'].median()
        eq_mid_med  = test['eq_mid'].median()
        fut_mid_med = test['fut_mid'].median()

        cost_c = roundtrip_cost_log_units(
            eq_mid_med, fut_mid_med, eq_hs_med, fut_hs_med, beta_med)

        thresh = optimal_thresholds(ou['mu'], ou['theta'], ou['sigma'], cost_c)

        print(f"  μ={ou['mu']:.4f}  σ={ou['sigma']:.6f}  "
              f"σ_eq={ou['sigma_eq']:.6f}  HL={ou['half_life_sec']:.0f}s")
        print(f"  cost_c={cost_c:.6f}  a*={thresh['a_star']:.6f}  "
              f"ρ*={thresh['rho_star']:.6f}  profitable={thresh['profitable']}")

        ou_log.append(dict(
            date=str(date), n_bars=len(day_df), adf_pval=adf_p,
            mu=ou['mu'], theta=ou['theta'], sigma=ou['sigma'],
            sigma_eq=ou['sigma_eq'], half_life_sec=ou['half_life_sec'],
            beta=beta_med, cost_c_log=cost_c,
            a_star=thresh['a_star'], rho_star=thresh['rho_star'],
            profitable=thresh['profitable'],
        ))

        if not thresh['profitable'] or not np.isfinite(thresh['a_star']):
            print("  No profitable threshold — skipping trading.")
            continue

        day_trades = backtest_day(test, ou, thresh)
        for t in day_trades:
            t['date'] = str(date)
        all_trades.extend(day_trades)
        print(f"  Trades: {len(day_trades)}")

    trade_df = pd.DataFrame(all_trades)
    ou_df    = pd.DataFrame(ou_log)

    if not trade_df.empty:
        trade_df['cumulative_pnl_inr'] = trade_df['pnl_inr'].cumsum()

    trade_df.to_csv(os.path.join(out_dir, 'trade_log.csv'), index=False)
    ou_df.to_csv(   os.path.join(out_dir, 'ou_parameters.csv'), index=False)
    print(f"\nCSVs saved to {out_dir}")

    return trade_df, ou_df, daily_spreads, daily_dfs

```

## Cell 11 — Run the Backtest

```python
trade_df, ou_df, daily_spreads, daily_dfs = run_all(EQUITY_PATH, FUTURES_PATH, OUT_DIR)
print(f"\nDays processed : {len(ou_df)}")
print(f"Total trades   : {len(trade_df)}")
if not trade_df.empty:
    print(f"Total P&L      : ₹{trade_df['pnl_inr'].sum():,.0f}")

```

## Cell 12 — Results Summary

```python
def print_summary(trade_df, ou_df):
    print("\n" + "═"*58)
    print("  BACKTEST RESULTS SUMMARY")
    print("═"*58)

    if not ou_df.empty:
        print("\n── OU Parameters ──────────────────────────────────────")
        for col, label in [
            ('mu',           'μ (speed)         '),
            ('half_life_sec','Half-life (sec)   '),
            ('sigma',        'σ (diffusion)     '),
            ('sigma_eq',     'σ_eq              '),
            ('a_star',       'a* (entry thresh) '),
            ('cost_c_log',   'Round-trip cost   '),
        ]:
            v = ou_df[col].dropna()
            if len(v):
                print(f"  {label}: mean={v.mean():.5f}  std={v.std():.5f}  "
                      f"[{v.min():.5f}, {v.max():.5f}]")
        print(f"  Profitable days : {ou_df['profitable'].sum()} / {len(ou_df)}")

    print("\n── Trade Statistics ────────────────────────────────────")
    if trade_df.empty:
        print("  No trades executed.")
        return

    n      = len(trade_df)
    wins   = (trade_df['pnl_inr'] > 0).sum()
    total  = trade_df['pnl_inr'].sum()
    avg    = trade_df['pnl_inr'].mean()
    std    = trade_df['pnl_inr'].std()
    mdd    = (trade_df['cumulative_pnl_inr'].cummax() - trade_df['cumulative_pnl_inr']).max()
    dur    = trade_df['duration_bars'] * pd.Timedelta(RESAMPLE_FREQ).total_seconds()
    sharpe = avg / std * np.sqrt(n) if std > 0 else 0

    print(f"  Total trades    : {n}")
    print(f"  Win rate        : {wins/n*100:.1f}%  ({wins}W / {n-wins}L)")
    print(f"  Total P&L       : ₹{total:,.0f}")
    print(f"  Avg P&L/trade   : ₹{avg:,.0f}")
    print(f"  Std P&L/trade   : ₹{std:,.0f}")
    print(f"  Best trade      : ₹{trade_df['pnl_inr'].max():,.0f}")
    print(f"  Worst trade     : ₹{trade_df['pnl_inr'].min():,.0f}")
    print(f"  Max drawdown    : ₹{mdd:,.0f}")
    print(f"  Avg duration    : {dur.mean():.0f}s ({dur.mean()/60:.1f} min)")
    print(f"  Exit breakdown  : {trade_df['exit_reason'].value_counts().to_dict()}")
    print(f"  In-sample Sharpe: {sharpe:.2f}")
    print("═"*58)

print_summary(trade_df, ou_df)

```

## Cell 13 — Plot: OU Parameters per Day

```python
if not ou_df.empty:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle('OU Parameters per Day — PFC Equity vs Futures',
                 fontsize=14, fontweight='bold', y=1.01)

    dates_str = [str(d)[:10] for d in ou_df['date']]
    x = np.arange(len(ou_df))

    specs = [
        (axes[0,0], 'mu',           'μ — Mean-Reversion Speed',   'μ',         COLORS['blue']),
        (axes[0,1], 'sigma',        'σ — OU Diffusion',            'σ',         COLORS['orange']),
        (axes[0,2], 'sigma_eq',     'σ_eq — Equilibrium Std',      'σ_eq',      COLORS['green']),
        (axes[1,0], 'half_life_sec','Half-Life (seconds)',          'seconds',   COLORS['red']),
        (axes[1,1], 'a_star',       'a* — Optimal Entry Threshold','log units', COLORS['purple']),
        (axes[1,2], 'cost_c_log',   'Round-Trip Cost (log units)', 'log units', COLORS['brown']),
    ]

    for ax, col, title, ylabel, color in specs:
        vals = ou_df[col].fillna(0).values
        bars = ax.bar(x, vals, color=color, alpha=0.78, edgecolor='white', width=0.6)
        mean_v = ou_df[col].dropna().mean()
        ax.axhline(mean_v, color='crimson', lw=1.5, ls='--', label=f'mean={mean_v:.4g}')
        for b in bars:
            h = b.get_height()
            ax.annotate(f'{h:.3g}', xy=(b.get_x() + b.get_width()/2, h),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(dates_str, rotation=45, ha='right', fontsize=7.5)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig1_ou_parameters.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 14 — Plot: Daily Spreads with Trade Signals

```python
if daily_spreads:
    dates = sorted(daily_spreads.keys())
    n = len(dates)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 4.5 * nrows), squeeze=False)
    fig.suptitle('Daily Spread with OU Thresholds and Trade Signals',
                 fontsize=13, fontweight='bold')

    for idx, date in enumerate(dates):
        ax = axes[idx // ncols][idx % ncols]
        sp = daily_spreads[date]
        ax.plot(sp.index, sp.values, lw=0.7, color='steelblue', alpha=0.85)

        row = ou_df[ou_df['date'] == str(date)]
        if not row.empty:
            theta  = row['theta'].values[0]
            a_star = row['a_star'].values[0]
            if np.isfinite(a_star):
                ax.axhline(theta + a_star, color='red',   lw=1.2, ls='--', alpha=0.85,
                           label=f'+a*={a_star:.4f}')
                ax.axhline(theta - a_star, color='green', lw=1.2, ls='--', alpha=0.85,
                           label='-a*')
            ax.axhline(theta, color='black', lw=0.8, ls=':', alpha=0.6, label='θ')

        # Train/test split line
        day_df_ = daily_dfs.get(date)
        if day_df_ is not None:
            split_t = day_df_.index[int(len(day_df_) * 0.60)]
            ax.axvline(split_t, color='orange', lw=1.2, ls='--', alpha=0.7,
                       label='train|test')

        # Trade markers
        if not trade_df.empty:
            day_tr = trade_df[trade_df['date'] == str(date)]
            for _, tr in day_tr.iterrows():
                win    = tr['pnl_inr'] > 0
                color  = 'limegreen' if win else 'tomato'
                marker = 'v' if tr['direction'] == 'SHORT' else '^'
                ax.plot(tr['entry_time'], tr['entry_spread'],
                        marker=marker, color=color, ms=9, zorder=6,
                        markeredgecolor='black', markeredgewidth=0.5)
                ax.plot(tr['exit_time'],  tr['exit_spread'],
                        marker='x', color=color, ms=7, zorder=6, lw=2)
                ax.plot([tr['entry_time'], tr['exit_time']],
                        [tr['entry_spread'], tr['exit_spread']],
                        color=color, lw=1.0, alpha=0.5)

        ax.set_title(str(date), fontsize=10, fontweight='bold')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.tick_params(axis='x', labelsize=7.5, rotation=30)
        ax.tick_params(axis='y', labelsize=7.5)
        ax.legend(fontsize=6.5, loc='upper right', ncol=2)
        ax.set_ylabel('log-spread', fontsize=8)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig2_daily_spreads.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 15 — Plot: P&L Analysis

```python
if not trade_df.empty:
    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # Cumulative P&L
    ax1 = fig.add_subplot(gs[0, :])
    tr_idx = range(len(trade_df))
    ax1.plot(tr_idx, trade_df['cumulative_pnl_inr'],
             lw=2, color='darkgreen', marker='o', ms=4, zorder=3)
    ax1.axhline(0, color='black', lw=0.8, ls='--')
    ax1.fill_between(tr_idx, trade_df['cumulative_pnl_inr'], 0,
                     where=trade_df['cumulative_pnl_inr'] >= 0,
                     alpha=0.25, color='green')
    ax1.fill_between(tr_idx, trade_df['cumulative_pnl_inr'], 0,
                     where=trade_df['cumulative_pnl_inr'] < 0,
                     alpha=0.25, color='red')
    final = trade_df['cumulative_pnl_inr'].iloc[-1]
    ax1.annotate(f'Final: ₹{final:,.0f}',
                 xy=(len(trade_df)-1, final), xytext=(-40, 12),
                 textcoords='offset points', fontsize=9,
                 color='darkgreen' if final >= 0 else 'red',
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    ax1.set_title('Cumulative P&L (₹ per lot — 1300 shares)', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Trade #')
    ax1.set_ylabel('₹')

    # Per-trade P&L bar
    ax2 = fig.add_subplot(gs[1, 0])
    colors_bar = ['limegreen' if p > 0 else 'tomato' for p in trade_df['pnl_inr']]
    ax2.bar(range(len(trade_df)), trade_df['pnl_inr'], color=colors_bar, alpha=0.82)
    ax2.axhline(0, color='black', lw=0.8)
    ax2.set_title('P&L per Trade', fontsize=10, fontweight='bold')
    ax2.set_xlabel('Trade #')
    ax2.set_ylabel('₹')

    # P&L histogram
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(trade_df['pnl_inr'], bins=max(10, len(trade_df)//3),
             color=COLORS['blue'], alpha=0.75, edgecolor='white')
    ax3.axvline(0, color='black', lw=1.5, ls='--')
    ax3.axvline(trade_df['pnl_inr'].mean(), color='red', lw=1.5, ls='--',
                label=f"mean=₹{trade_df['pnl_inr'].mean():.0f}")
    ax3.set_title('P&L Distribution', fontsize=10, fontweight='bold')
    ax3.set_xlabel('₹')
    ax3.legend(fontsize=8)

    # Duration histogram
    ax4 = fig.add_subplot(gs[1, 2])
    dur_min = trade_df['duration_bars'] * pd.Timedelta(RESAMPLE_FREQ).total_seconds() / 60
    ax4.hist(dur_min, bins=max(8, len(trade_df)//3),
             color=COLORS['purple'], alpha=0.75, edgecolor='white')
    ax4.axvline(dur_min.mean(), color='red', lw=1.5, ls='--',
                label=f'mean={dur_min.mean():.1f} min')
    ax4.set_title('Trade Duration', fontsize=10, fontweight='bold')
    ax4.set_xlabel('Minutes')
    ax4.legend(fontsize=8)

    fig.suptitle('P&L Analysis — PFC Pair Trading', fontsize=13, fontweight='bold')
    plt.savefig(os.path.join(OUT_DIR, 'fig3_pnl_analysis.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 16 — Plot: Trade Diagnostics

```python
if not trade_df.empty and len(trade_df) >= 3:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Trade Diagnostics', fontsize=12, fontweight='bold')

    tdf = trade_df.copy()
    tdf['entry_dev'] = (tdf['entry_spread'] - tdf['theta']).abs()

    # Scatter: entry deviation vs P&L
    sc = axes[0].scatter(tdf['entry_dev'], tdf['pnl_inr'],
                         c=tdf['pnl_inr'], cmap='RdYlGn',
                         alpha=0.85, s=70, edgecolors='white', lw=0.5, zorder=3)
    axes[0].axhline(0, color='black', lw=0.8, ls='--')
    axes[0].set_xlabel('Entry Deviation |spread − θ|', fontsize=9)
    axes[0].set_ylabel('P&L (₹)', fontsize=9)
    axes[0].set_title('Entry Deviation vs P&L', fontsize=10, fontweight='bold')
    plt.colorbar(sc, ax=axes[0], label='P&L ₹')

    # Pie: exit reason
    reason_counts = tdf['exit_reason'].value_counts()
    wc = {'mean': 'limegreen', 'eod': 'steelblue', 'stop': 'tomato'}
    colors_pie = [wc.get(r, 'gray') for r in reason_counts.index]
    axes[1].pie(reason_counts.values, labels=reason_counts.index,
                autopct='%1.0f%%', colors=colors_pie, startangle=140,
                textprops={'fontsize': 9})
    axes[1].set_title('Exit Reason', fontsize=10, fontweight='bold')

    # Win/loss by direction
    for i, (dir_val, grp) in enumerate(tdf.groupby('direction')):
        wins_  = (grp['pnl_inr'] > 0).sum()
        total_ = len(grp)
        axes[2].bar(i - 0.2, wins_,         width=0.35, color='limegreen', alpha=0.8,
                    label='Win' if i == 0 else '')
        axes[2].bar(i + 0.2, total_ - wins_, width=0.35, color='tomato',    alpha=0.8,
                    label='Loss' if i == 0 else '')
        axes[2].text(i - 0.2, wins_ + 0.05,         str(wins_),          ha='center', fontsize=9)
        axes[2].text(i + 0.2, total_ - wins_ + 0.05, str(total_ - wins_), ha='center', fontsize=9)

    dir_labels = list(tdf['direction'].unique())
    axes[2].set_xticks(range(len(dir_labels)))
    axes[2].set_xticklabels(dir_labels)
    axes[2].set_title('Win/Loss by Direction', fontsize=10, fontweight='bold')
    axes[2].set_ylabel('# Trades')
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig4_trade_diagnostics.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 17 — Plot: Cost vs Threshold vs σ_eq

```python
if not ou_df.empty:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Cost vs Threshold vs Equilibrium Std', fontsize=12, fontweight='bold')

    x = np.arange(len(ou_df))
    w = 0.28
    dates_str = [str(d)[:10] for d in ou_df['date']]

    axes[0].bar(x - w, ou_df['sigma_eq'],        width=w, label='σ_eq',
                color=COLORS['green'],  alpha=0.8)
    axes[0].bar(x,     ou_df['a_star'].fillna(0), width=w, label='a* (entry threshold)',
                color=COLORS['red'],    alpha=0.8)
    axes[0].bar(x + w, ou_df['cost_c_log'],       width=w, label='round-trip cost c',
                color=COLORS['purple'], alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(dates_str, rotation=45, ha='right', fontsize=8)
    axes[0].set_title('σ_eq  vs  a*  vs  Cost', fontsize=10, fontweight='bold')
    axes[0].set_ylabel('Log-spread units')
    axes[0].legend(fontsize=8)

    ratio = ou_df['a_star'] / ou_df['sigma_eq']
    bar_colors = ['limegreen' if v < 2.5 else 'steelblue' for v in ratio.fillna(0)]
    axes[1].bar(x, ratio.fillna(0), color=bar_colors, alpha=0.8, edgecolor='white')
    axes[1].axhline(1.0, color='red',    lw=1.5, ls='--', label='a*/σ_eq = 1')
    axes[1].axhline(2.0, color='orange', lw=1.2, ls=':',  label='a*/σ_eq = 2')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(dates_str, rotation=45, ha='right', fontsize=8)
    axes[1].set_title('a* / σ_eq Ratio', fontsize=10, fontweight='bold')
    axes[1].set_ylabel('Ratio')
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig5_cost_threshold.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 18 — Plot: Spread ACF (Mean-Reversion Check)

```python
from statsmodels.graphics.tsaplots import plot_acf

if daily_dfs:
    dates = sorted(daily_dfs.keys())
    n = len(dates)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle('Spread ACF per Day (Mean-Reversion Check)',
                 fontsize=12, fontweight='bold')

    for idx, date in enumerate(dates):
        ax = axes[idx // ncols][idx % ncols]
        sp = daily_dfs[date]['spread'].dropna().values
        if len(sp) > 30:
            plot_acf(sp, ax=ax, lags=min(40, len(sp)//4), alpha=0.05,
                     zero=False, title=str(date))
            ax.set_xlabel('Lag (bars)', fontsize=8)
            ax.set_ylabel('ACF', fontsize=8)
            ax.tick_params(labelsize=7.5)
        else:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                    transform=ax.transAxes)
            ax.set_title(str(date))

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig6_spread_acf.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 19 — Plot: Intraday Bid-Ask Spread Profile

```python
if daily_dfs:
    dates = sorted(daily_dfs.keys())
    n = len(dates)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle('Intraday Bid-Ask Half-Spread Profile (bps)',
                 fontsize=12, fontweight='bold')

    for idx, date in enumerate(dates):
        ax  = axes[idx // ncols][idx % ncols]
        day = daily_dfs[date]
        ax.plot(day.index, day['eq_hs'],  lw=0.8, color='steelblue',  alpha=0.85, label='Equity')
        ax.plot(day.index, day['fut_hs'], lw=0.8, color='darkorange', alpha=0.85, label='Futures')
        ax.set_title(str(date), fontsize=9, fontweight='bold')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.tick_params(axis='x', labelsize=7, rotation=30)
        ax.tick_params(axis='y', labelsize=7)
        ax.set_ylabel('half-spread (bps)', fontsize=8)
        ax.legend(fontsize=7)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig7_bidask_profile.png'), dpi=150, bbox_inches='tight')
    plt.show()

```

## Cell 20 — Inspect Trade Log

```python
if not trade_df.empty:
    display(trade_df[[
        'date', 'entry_time', 'exit_time', 'direction',
        'entry_spread', 'exit_spread', 'theta', 'a_star',
        'gross_log', 'cost_log', 'net_pnl_log',
        'pnl_inr', 'cumulative_pnl_inr',
        'exit_reason', 'duration_bars'
    ]].round(6))
else:
    print("No trades — check OU params and cost levels above.")

```

## Cell 21 — Inspect OU Parameters Table

```python
if not ou_df.empty:
    display(ou_df.round(6))

```

```python

```
