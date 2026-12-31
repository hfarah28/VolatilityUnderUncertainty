"""Verify the frozen analysis from the repository root without reading returns."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from .walk import _paired, _benchmarks

FILES = ("docs/HOLDOUT.md", "docs/data-vintage.json", "pyproject.toml") + tuple(
    f"volatility/{name}.py" for name in
    ("__init__", "data", "features", "benchmarks", "har", "regime", "walk",
     "metrics", "inference", "bootstrap", "validation", "vintage", "lock")
)


def verify(root=Path(".")):
    expected = json.loads((root / "docs/analysis-lock.json").read_text())
    if set(expected) != set(FILES):
        raise ValueError("incomplete or unexpected lock entries")
    for name in FILES:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected[name]:
            raise ValueError(f"frozen file changed: {name}")


def _reserved_forecasts(returns):
    """Internal fixed calendar for the vintage-verified evaluation entry point."""
    verify()
    start, end = pd.Timestamp("2016-01-01"), pd.Timestamp("2025-12-31")
    history = returns.loc["1988":"2025"]
    out = _paired(history, start, end, "1990-01-01")
    expected = history.loc[start:end].index[:-5]
    if not out.index.equals(expected) or out.refit.nunique() != 120:
        raise ValueError("incomplete reserved calendar")
    return _benchmarks(out, history, end, "1990-01-01")


if __name__ == "__main__":
    verify()
    print("Frozen analysis files verified. No forecasts computed.")
