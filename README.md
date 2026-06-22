# knaq-solution

## Setup

### 1. Install `uv`

`uv` is a fast Python package and project manager. Install it with:

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

After installing, restart your terminal so `uv` is on your PATH.

### 2. Install Python

This project requires Python 3.13+. Use `uv` to install it:

```bash
uv python install 3.13
```

### 3. Install dependencies

From the project root, run:

```bash
uv sync
```

This creates a virtual environment and installs all dependencies defined in `pyproject.toml`.

### 4. Add the data

Place all raw `.gz` data files in the `data/` directory before running the notebook:

```
knaq-solution/
└── data/
    ├── iov.log_2025_10_26.gz
    ├── iov.log_2025_10_27.gz
    └── ...
```

The notebook reads from `data/` in Part 1 and writes processed artifacts to `artifacts/`.

### 5. Run the project

Launch Jupyter:

```bash
uv run jupyter notebook
```

Then open `knaq.ipynb` and run all cells from top to bottom.
