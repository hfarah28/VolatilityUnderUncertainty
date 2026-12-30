"""One-sided inference on chronological baseline-minus-candidate losses."""
import numpy as np
import pandas as pd
from scipy.stats import norm


def _sample(diff):
    if isinstance(diff, pd.Series):
        idx = diff.index
        if idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing:
            raise ValueError("expected ordered unique origins")
    x = np.asarray(diff, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("expected finite paired differences")
    return x


def hac(diff, lag=10):
    """Bartlett HAC with denominator n and asymptotic one-sided 95% bound."""
    x = _sample(diff)
    n = len(x)
    if type(lag) is not int or not 0 <= lag < n:
        raise ValueError("invalid HAC lag")
    z = x - x.mean()
    variance = z @ z + 2 * sum((1 - k / (lag + 1)) * (z[k:] @ z[:-k])
                               for k in range(1, lag + 1))
    if variance <= 0 or not np.isfinite(variance) or np.ptp(x) == 0:
        raise ValueError("degenerate HAC variance")
    se = np.sqrt(variance) / n
    return dict(mean=x.mean(), se=se, lower95=x.mean() - norm.ppf(.95) * se,
                p_value=norm.sf(x.mean() / se))
