"""Strict paired variance forecast losses; positive differentials favor extension."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

DEFAULT_MODELS = ("baseline", "extended", "regime_extended")


def paired_losses(forecasts: pd.DataFrame,
                  models: Sequence[str] = DEFAULT_MODELS) -> pd.DataFrame:
    """Compute per-origin QLIKE and squared error on a common complete sample.

    QLIKE uses y/f + log(f), defined even at y=0. Never align by position
    across separate datasets, silently drop rows, or accept nonpositive f.
    """
    models = tuple(models)
    if (not models or len(set(models)) != len(models) or "target" in models
            or not forecasts.columns.is_unique):
        raise ValueError("expected distinct forecast columns and a target")
    index = forecasts.index
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing
            or forecasts.empty):
        raise ValueError("expected nonempty unique ordered forecast origins")
    y = forecasts["target"].to_numpy(dtype=float)
    f = forecasts[list(models)].to_numpy(dtype=float)
    if (not np.isfinite(y).all() or (y < 0).any()
            or not np.isfinite(f).all() or (f <= 0).any()):
        raise ValueError("expected finite nonnegative targets and positive forecasts")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        qlike = y[:, None] / f + np.log(f)
        squared_error = (y[:, None] - f) ** 2
    if not np.isfinite(qlike).all() or not np.isfinite(squared_error).all():
        raise ValueError("non-finite forecast loss")
    return pd.concat({
        "qlike": pd.DataFrame(qlike, index=index, columns=models),
        "mse": pd.DataFrame(squared_error, index=index, columns=models),
    }, axis=1)


def loss_differential(losses: pd.DataFrame, baseline: str, candidate: str,
                      metric: str = "qlike") -> pd.Series:
    """Paired baseline minus candidate loss, preserving chronological origins."""
    if baseline == candidate or metric not in ("qlike", "mse"):
        raise ValueError("expected distinct models and a supported metric")
    result = losses[(metric, baseline)] - losses[(metric, candidate)]
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("non-finite paired difference")
    return result.rename(f"{metric}:{baseline}-{candidate}")


def summarize(forecasts: pd.DataFrame,
              models: Sequence[str] = DEFAULT_MODELS) -> pd.DataFrame:
    """Mean losses and calibration ratio mean(target)/mean(forecast).

    All models use the same origins. For regime summaries, pass a subset
    selected using the causal high_regime indicator, not the future target.
    """
    models = tuple(models)
    losses = paired_losses(forecasts, models)
    y = forecasts["target"].to_numpy(dtype=float)
    f = forecasts[list(models)].to_numpy(dtype=float)
    return pd.DataFrame({
        "n": len(forecasts),
        "qlike": losses["qlike"].mean(),
        "mse": losses["mse"].mean(),
        "calibration": y.mean() / f.mean(axis=0),
    }, index=pd.Index(models, name="model"))

ALL_MODELS = DEFAULT_MODELS + ("rolling", "ewma", "garch")
