# Volatility Under Uncertainty

**Research question:** Does cross-sectional industry dispersion improve market variance forecasting across changing volatility regimes, relative to standard time-series models?

The study will compare rolling variance, EWMA, GARCH, HAR-style and regime-aware forecasting models using causal historical evaluation and a reserved period. See [research roadmap](ROADMAP.md) for the initial design and reproducibility standards.

**Current status:** Causal ingestion, rolling/EWMA/GARCH benchmarks, HAR-style regressions, a training-only regime extension and paired loss metrics implemented. Both official input archives have been retrieved and validated against the recorded October 2026 vintage. The 2005–2015 validation is complete. The frozen 2016–2025 evaluation is complete. Independent research; not a trading system or investment recommendation.

## Getting started

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

The test suite uses generated data and local ZIP fixtures; no network or data subscriptions are required. See the [source notes](docs/DATA.md) for the real-data inputs. Core modules: `volatility.data` (archive parsing and alignment), `volatility.features` (causal features and forward labels), `volatility.benchmarks` (rolling, EWMA and GARCH), `volatility.har` and `volatility.regime` (direct variance regressions), `volatility.walk` (monthly expanding refits), and `volatility.metrics` (paired QLIKE, MSE and calibration).

## Reserved results, 2016–2025

Across 2,509 paired forecast dates and 120 monthly refits, industry dispersion
reduced average QLIKE by 0.004500 versus HAR. The one-sided 95% HAC lower
bound was −0.004855 (p = 0.214), below the [prespecified](docs/HOLDOUT.md)
threshold of zero. The bootstrap lower bound was −0.005090. The evidence
is inconclusive. MSE increased slightly. The exploratory regime model had
the lowest observed QLIKE, but its HAC lower bound also crossed below zero.

[Full aggregate results](docs/holdout.json) include calibration and both
regime groups. The retrospective data vintage may incorporate revisions.
Run `python -m unittest discover -s tests` to audit the summaries offline.
The original evaluation used `OPENBLAS_NUM_THREADS=1 python -m volatility.holdout`
at commit 72c540e with the pinned archives. The runner refuses to overwrite
the published result. Use that earlier checkout separately for replication.

## Validation results

Across 2,764 matched forecasts and 132 monthly refits, adding dispersion
to HAR increased average QLIKE by 0.000881. The one-sided HAC test for
improvement gave p = 0.699. The regime extension also had higher loss.
GARCH had the lowest observed mean QLIKE of the six models. These validation
comparisons do not establish that any model is superior on reserved data.

Follow [the archive instructions](docs/DATA.md), then run
`python -m volatility.validation` from the repository root. Compare the
output with [the aggregate results](docs/validation.json). Numerical optimizer
results may vary slightly across platforms. The subgroup keys True and False
identify high and ordinary volatility at the forecast close.
