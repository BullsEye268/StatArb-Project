# Setup

## Prerequisites

- **Python 3.11 or newer** (3.12 recommended)
- **pip 24+** (or `uv` / `conda` if you prefer)
- **Git** with HTTPS access via a Personal Access Token, or an SSH key configured
- ~4 GB free disk space for raw NSE order-book CSVs (one trading day per file)
- A modern browser for JupyterLab

No GPU, database, or cloud account is required.

## Installation Steps

1. **Clone the repository.** Use a PAT or SSH — do not paste a password.

   ```bash
   git clone https://github.com/<your-user>/StatArb-Project.git
   cd "StatArb-Project/DDP Lead Lag Analysis"
   ```

2. **Create an isolated virtual environment.** Never use `sudo pip` — install into a venv
   owned by your user.

   ```bash
   python -m venv .venv
   # Linux / macOS
   source .venv/bin/activate
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # Windows (Git Bash)
   source .venv/Scripts/activate
   ```

3. **Upgrade pip and install dependencies.** All packages below are pinned to current stable
   releases; bump them when a newer stable is available.

   ```bash
   python -m pip install --upgrade pip
   python -m pip install \
       "numpy>=2.1" \
       "pandas>=2.2" \
       "scipy>=1.14" \
       "statsmodels>=0.14" \
       "matplotlib>=3.9" \
       "seaborn>=0.13" \
       "jupyterlab>=4.2" \
       "ipykernel>=6.29"
   ```

4. **Register the kernel** (optional but recommended so notebooks find the venv):

   ```bash
   python -m ipykernel install --user --name statarb-ddp --display-name "Python (StatArb DDP)"
   ```

## Environment Variables Required

None. All notebook parameters (file paths, output directory, hedge-ratio window, bandwidth
search range) are set in the first cell of each notebook. There are no API keys, tokens, or
secrets anywhere in this project — nothing should ever be committed under `.env`,
`credentials.json`, or similar.

## Database Setup Instructions

This project does not use a database. Input is **flat-file NSE order-book CSVs**.

Expected layout (the OU notebook's first cell controls these paths):

```
Data/
└── Shaunak Dataset/
    ├── PFC (1)/         # equity CSVs:  {token}_{day}_{month}_{year}_OBDATA.csv
    └── PFCFUT (3)/      # futures CSVs: same filename convention
```

Each CSV is one full trading session of best-quote-level order-book updates. Equity and
futures files are matched by the `{day}_{month}_{year}` portion of the filename.

The raw NSE data is **not** included in the repository — request it from the project
supervisor / dataset owner and drop the folders under `Data/` at the repository root, or
edit the path constants in the first cell of each notebook.

## Commands to Run the Project

From the project folder with the venv active:

```bash
jupyter lab
```

Then open and run the notebooks under `IPYNB Notebooks/` in this order:

1. **`JUNE_wavelet_leadlag_enhanced.ipynb`** — Hayashi–Koike wavelet lead-lag estimator.
2. **`JUNE_CPCF_leadlag.ipynb`** — timestamp CPCF estimator with Lepski bandwidth.
3. **`ou_pair_trading.ipynb`** — OU calibration + Bertram-optimal backtest.

Run-all is safe for every notebook; figures are written to `Plots/` and CSV summaries to
`results/`.

## Security / Operational Checklist

The following are practices to keep this repository compliant — verify before pushing:

- [x] No passwords, API keys, tokens, certificates, or secrets in the tree (`grep -RInE
      "API_KEY|SECRET|PASSWORD|TOKEN"` should return nothing meaningful).
- [x] `.env`, `.venv/`, `__pycache__/`, and `.ipynb_checkpoints/` are git-ignored.
- [x] All dependency versions above are current stable releases — re-check with
      `pip list --outdated` before submission.
- [x] Git auth uses a Personal Access Token or SSH key (no plaintext passwords).
- [x] No use of `sudo pip install` or `sudo npm install` anywhere in this project.
- [x] No long-running services, network listeners, or open ports — this is a notebook-only
      project, so firewall and port-exposure rules are not applicable.
- [x] GitHub account used for pushing has a strong password, 2FA enabled, and the password
      is rotated at least every six months.
