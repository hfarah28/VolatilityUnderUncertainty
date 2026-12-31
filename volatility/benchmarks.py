"""Zero-mean daily-return variance forecasts in decimal-return squared units."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

FLOOR = 1e-12


def rolling_variance(returns: pd.Series, window: int = 22) -> pd.Series:
    """At close t, forecast the future daily mean variance by trailing mean r²."""
    if window < 1 or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("invalid window or returns")
    return returns.pow(2).rolling(window).mean().clip(lower=FLOOR)


def ewma_variance(returns: pd.Series, decay: float = .94, warmup: int = 22) -> pd.Series:
    """Initialize with first warmup squares, then update with current return."""
    if not 0 < decay < 1 or warmup < 1:
        raise ValueError("invalid EWMA parameters")
    x = returns.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite returns")
    out = np.full(len(x), np.nan)
    if len(x) >= warmup:
        h = np.mean(x[:warmup] ** 2)
        out[warmup-1] = max(h, FLOOR)
        for t in range(warmup, len(x)):
            h = decay * h + (1-decay) * x[t] ** 2
            out[t] = max(h, FLOOR)
    return pd.Series(out, index=returns.index, name="ewma")


@dataclass(frozen=True)
class Garch:
    """Stationary GARCH(1,1); omega measured in decimal-return variance."""
    omega: float
    alpha: float
    beta: float

    def __post_init__(self):
        if (not np.isfinite([self.omega, self.alpha, self.beta]).all()
                or self.omega <= 0 or self.alpha < 0 or self.beta < 0
                or self.alpha + self.beta >= 1):
            raise ValueError("invalid stationary GARCH parameters")

    @property
    def unconditional(self) -> float:
        return self.omega / (1 - self.alpha - self.beta)

    def next_variance(self, history: np.ndarray) -> float:
        """Filter a history ending at t to get h[t+1]."""
        x = np.asarray(history, dtype=float)
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("expected finite one-dimensional history")
        h = self.unconditional
        for r in x:
            h = self.omega + self.alpha * r*r + self.beta * h
        return h

    def forecast(self, history: np.ndarray, horizon: int = 5) -> float:
        """Mean expected variance over next h sessions (not their sum)."""
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("invalid horizon")
        h = self.next_variance(history)
        rho = self.alpha + self.beta
        values = [h]
        for _ in range(1, horizon):
            h = self.omega + rho * h
            values.append(h)
        return max(float(np.mean(values)), FLOOR)


def fit_garch(returns: np.ndarray) -> Garch:
    """Gaussian quasi-MLE on history only. Fit in percent units for stability.

    Constrain persistence below .999. Reject optimizer failure instead of
    substituting an undocumented forecast.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 100 or not np.isfinite(r).all():
        raise ValueError("GARCH requires at least 100 finite returns")
    x = 100 * r
    var = float(np.mean(x*x))
    if var <= 1e-10:
        raise ValueError("degenerate GARCH training variance")

    def objective(theta):
        omega, a, b = theta
        if omega <= 0 or a < 0 or b < 0 or a+b >= 1:
            return 1e20
        h = _variance_path(x, omega, a, b)
        return .5 * np.mean(np.log(h) + x*x/h)

    candidates = []
    for a, b in ((.05, .90), (.15, .70), (.02, .50)):
        result = minimize(objective, [var*(1-a-b), a, b], method="SLSQP",
                          bounds=[(1e-10, max(var*10, 1e-8)), (0, .998), (0, .998)],
                          constraints=[{"type": "ineq", "fun": lambda t: .999-t[1]-t[2]}],
                          options={"ftol": 1e-10, "maxiter": 300})
        if result.success and np.isfinite(result.fun) and result.x[1]+result.x[2] <= .99900001:
            candidates.append(result)
    if not candidates:
        raise RuntimeError("GARCH optimization failed")
    omega, alpha, beta = min(candidates, key=lambda result: result.fun).x
    return Garch(float(omega / 10000), float(alpha), float(beta))


def _variance_path(x, omega, alpha, beta):
    """Pre-return h[t] for Gaussian QMLE, initialized at long-run variance."""
    initial = omega / (1 - alpha - beta)
    inputs = omega + alpha * x[:-1] ** 2
    filtered, _ = lfilter([1.], [1., -beta], inputs, zi=[beta * initial])
    return np.r_[initial, filtered]
