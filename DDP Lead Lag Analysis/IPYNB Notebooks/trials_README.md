# trials.ipynb

## Project Overview

Small **utility notebook** — not an analysis. It converts the project's analysis notebooks into
Markdown using the `markitdown` library, producing the rendered narrative exports kept in
`../Markdown Files/`. Run it whenever a notebook changes and you want an up-to-date Markdown
version for reading or for the report.

## Features

- **Notebook → Markdown conversion** via `markitdown.MarkItDown().convert(...)`.
- Writes the converted text to `./Markdown Files/<name>.md` (e.g.
  `JUNE_CPCF_leadlag.md`).
- Trivially re-targetable to any other notebook by changing the input/output paths.

## Tech Stack

- **Language:** Python 3.11+ (Jupyter notebook)
- **Library:** [`markitdown`](https://github.com/microsoft/markitdown)
- **I/O:** standard library file writing (UTF-8)

## Repository Structure

```
DDP Lead Lag Analysis/
├── IPYNB Notebooks/
│   ├── trials.ipynb        # ← this notebook (conversion utility)
│   └── trials_README.md    # ← this file
└── Markdown Files/         # ← output: JUNE_CPCF_leadlag.md,
                            #   JUNE_wavelet_leadlag_enhanced.md, ou_pair_trading.md
```

Internal flow: import `MarkItDown` → `convert("<notebook>.ipynb")` → write `.md` to
`Markdown Files/`.

> Maintenance helper only — produces no financial results.
