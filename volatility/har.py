"""Direct five-session variance regression on trailing daily proxies."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .benchmarks import FLOOR
from .features import matured_rows

BASE = ("rv1", "rv5", "rv22")
EXTENDED = BASE + ("dispersion", "dispersion5")


@dataclass(frozen=True)
class Har:
    features: tuple[str, ...]
    coefficients: tuple[float, ...]
    fitted_at: pd.Timestamp
    last_label: pd.Timestamp
    observations: int

    def predict(self, row: pd.Series) -> float:
        if pd.Timestamp(row.name) < self.fitted_at:
            raise ValueError("prediction precedes fit")
        x = row.loc[list(self.features)].to_numpy(dtype=float)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("expected finite nonnegative variance features")
        return max(FLOOR, float(np.r_[1., x] @ self.coefficients))


def fit_har(data, origin, extended=False, start="1990-01-01"):
    """OLS in variance levels. Use only labels observed by the refit close."""
    names = EXTENDED if extended else BASE
    origin = pd.Timestamp(origin)
    rows = matured_rows(data, origin, list(names)).loc[pd.Timestamp(start):]
    x = rows[list(names)].to_numpy(dtype=float)
    y = rows.target.to_numpy(dtype=float)
    if len(y) <= len(names) + 1:
        raise ValueError("insufficient mature labels")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (x < 0).any() or (y < 0).any():
        raise ValueError("invalid training variances")
    design = np.column_stack([np.ones(len(y)), x])
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("rank deficient HAR design")
    return Har(names, tuple(coef), origin, rows.target_end.max(), len(y))
