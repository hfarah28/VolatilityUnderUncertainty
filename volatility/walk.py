"""Expanding, paired forecasts on development and validation sessions."""
import pandas as pd

from .features import build_dataset, evaluation_rows
from .har import fit_har
from .regime import fit_regime_har


def walk_forward(returns, start, end, training_start="1990-01-01"):
    """Start the evaluation at a month boundary with earlier history supplied."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.day != 1 or end >= pd.Timestamp("2016-01-01"):
        raise ValueError("use a calendar month start and a pre-holdout end")
    return _paired(returns, start, end, training_start)


def _paired(returns, start, end, training_start):
    data = build_dataset(returns.loc[:end])
    evaluation = evaluation_rows(data, start, end)
    if evaluation.empty:
        raise ValueError("no complete forecast horizons")
    records = []
    month = None
    for t, row in evaluation.iterrows():
        if t.to_period("M") != month:
            month = t.to_period("M")
            base, extended = (fit_har(data, t, flag, training_start)
                              for flag in (False, True))
            regime = fit_regime_har(data, t, training_start)
            if not (base.observations == extended.observations == regime.observations
                    and base.last_label == extended.last_label == regime.last_label):
                raise ValueError("models must use a common training sample")
        records.append(dict(origin=t, refit=base.fitted_at, last_label=base.last_label,
                            n_train=base.observations, baseline=base.predict(row),
                            extended=extended.predict(row),
                            regime_extended=regime.predict(row),
                            high_regime=regime.is_high(row),
                            regime_threshold=regime.threshold,
                            n_high_train=regime.high_observations,
                            target=row.target,
                            target_end=row.target_end))
    return pd.DataFrame(records).set_index("origin")


def walk_all(returns, start, end, training_start="1990-01-01"):
    """Match all six models on the guarded HAR evaluation calendar.

    Rolling and EWMA use supplied warm-up. GARCH fits from training_start
    through each refit close and updates its conditional variance daily.
    """
    out = walk_forward(returns, start, end, training_start)
    return _benchmarks(out, returns, end, training_start)


def _benchmarks(out, returns, end, training_start):
    from .benchmarks import ewma_variance, fit_garch, rolling_variance

    market = returns.loc[:pd.Timestamp(end), "market"]
    out["rolling"] = rolling_variance(market).loc[out.index]
    out["ewma"] = ewma_variance(market).loc[out.index]
    history = market.loc[pd.Timestamp(training_start):]
    forecasts = []
    for t, refit in out.refit.items():
        observed = history.loc[:t].to_numpy(dtype=float)
        if t == refit:
            model = fit_garch(observed)
        forecasts.append(model.forecast(observed, horizon=5))
    out["garch"] = forecasts
    return out
