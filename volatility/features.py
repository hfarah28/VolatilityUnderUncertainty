"""Features at close t, labels over t+1..t+h, and label-maturity masks."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .data import INDUSTRY_COLUMNS


def build_dataset(returns: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (not isinstance(returns.index, pd.DatetimeIndex) or returns.index.hasnans
            or not returns.index.is_unique or not returns.index.is_monotonic_increasing):
        raise ValueError("expected ordered unique dates")
    selected = returns.loc[:, ["market", *INDUSTRY_COLUMNS]]
    if selected.empty or not np.isfinite(selected.to_numpy(dtype=float)).all():
        raise ValueError("expected finite returns")
    squared = selected.market ** 2
    result = pd.DataFrame(index=returns.index)
    for window in (1, 5, 22):
        result[f"rv{window}"] = squared.rolling(window).mean()
    # Population variance across the ten observed industry returns, not annualized.
    result["dispersion"] = selected[list(INDUSTRY_COLUMNS)].var(axis=1, ddof=0)
    result["dispersion5"] = result.dispersion.rolling(5).mean()
    result["target"] = squared.rolling(horizon).mean().shift(-horizon)
    dates = pd.Series(returns.index, index=returns.index)
    result["target_start"] = dates.shift(-1)
    result["target_end"] = dates.shift(-horizon)
    return result


def matured_rows(dataset: pd.DataFrame, origin: pd.Timestamp,
                 features: list[str]) -> pd.DataFrame:
    """Only fully observed labels at the forecast close; drop warm-up rows."""
    origin = pd.Timestamp(origin)
    if origin not in dataset.index:
        raise ValueError("forecast origin is not a session")
    eligible = (dataset.index <= origin) & (dataset.target_end <= origin)
    return dataset.loc[eligible].dropna(subset=[*features, "target"])


def evaluation_rows(dataset: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Require origin and all target sessions inside one evaluation period."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError("invalid evaluation period")
    return dataset.loc[(dataset.index >= start) & (dataset.index <= end)
                       & (dataset.target_start >= start) & (dataset.target_end <= end)]
