"""Training-only volatility regime extension of the direct HAR regression."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .benchmarks import FLOOR
from .features import matured_rows
from .har import EXTENDED

REGIME_QUANTILE = .75
REGIME_FEATURES = EXTENDED + ("high_regime", "high_x_dispersion",
                             "high_x_dispersion5")


def _design(x: np.ndarray, threshold: float) -> np.ndarray:
    """Intercept, HAR and dispersion terms, regime intercept and interactions."""
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("expected finite nonnegative variance features")
    rv22, dispersion, dispersion5 = (x[:, EXTENDED.index(name)]
                                     for name in ("rv22", "dispersion", "dispersion5"))
    high = (rv22 > threshold).astype(float)
    return np.column_stack([np.ones(len(x)), x, high,
                            high * dispersion, high * dispersion5])


@dataclass(frozen=True)
class RegimeHar:
    threshold: float
    coefficients: tuple[float, ...]
    fitted_at: pd.Timestamp
    last_label: pd.Timestamp
    observations: int
    high_observations: int

    def is_high(self, row: pd.Series) -> bool:
        if pd.Timestamp(row.name) < self.fitted_at:
            raise ValueError("prediction precedes fit")
        rv22 = float(row.rv22)
        if not np.isfinite(rv22) or rv22 < 0:
            raise ValueError("invalid trailing market variance")
        return rv22 > self.threshold

    def predict(self, row: pd.Series) -> float:
        self.is_high(row)
        x = row.loc[list(EXTENDED)].to_numpy(dtype=float)[None, :]
        forecast = float((_design(x, self.threshold) @ self.coefficients)[0])
        if not np.isfinite(forecast):
            raise ValueError("non-finite regime forecast")
        return max(FLOOR, forecast)


def fit_regime_har(data: pd.DataFrame, origin, start="1990-01-01") -> RegimeHar:
    """Fit OLS in variance levels; estimate the cutoff on mature rows only.

    The fixed 75th percentile of training rv22 is recomputed at each refit.
    Scale design columns for numerical conditioning, then return coefficients
    in original units. Rank-deficient or single-regime fits fail explicitly.
    """
    origin = pd.Timestamp(origin)
    rows = matured_rows(data, origin, list(EXTENDED)).loc[pd.Timestamp(start):]
    x = rows[list(EXTENDED)].to_numpy(dtype=float)
    y = rows.target.to_numpy(dtype=float)
    if len(y) <= len(REGIME_FEATURES) + 1:
        raise ValueError("insufficient mature regime labels")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("invalid training target")
    threshold = float(np.quantile(rows.rv22, REGIME_QUANTILE, method="linear"))
    design = _design(x, threshold)
    n_high = int((rows.rv22 > threshold).sum())
    if not 0 < n_high < len(y):
        raise ValueError("both training regimes are required")
    scale = np.max(np.abs(design), axis=0)
    if (scale == 0).any():
        raise ValueError("rank deficient regime design")
    coef, _, rank, _ = np.linalg.lstsq(design / scale, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("rank deficient regime design")
    coef = coef / scale
    if not np.isfinite(coef).all():
        raise ValueError("non-finite regime coefficients")
    return RegimeHar(threshold, tuple(coef), origin, rows.target_end.max(),
                     len(y), n_high)
