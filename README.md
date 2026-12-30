# Volatility Under Uncertainty

**Research question:** Does cross-sectional industry dispersion improve market variance forecasting across changing volatility regimes, relative to standard time-series models?

The study will compare rolling variance, EWMA, GARCH, HAR-style and regime-aware forecasting models using causal historical evaluation and a reserved period. See [research roadmap](ROADMAP.md) for the initial design and reproducibility standards.

**Current status:** Causal ingestion, rolling/EWMA/GARCH benchmarks, HAR-style regressions, a training-only regime extension and paired loss metrics implemented. Both official input archives have been retrieved and validated against the recorded October 2026 vintage. Model tests use synthetic data; empirical results pending. Independent research; not a trading system or investment recommendation.

## Getting started

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
````

The test suite uses generated data and local ZIP fixtures; no network or data subscriptions are required. See the [source notes](docs/DATA.md) for the real-data inputs. Core modules: `volatility.data` (archive parsing and alignment), `volatility.features` (causal features and forward labels), `volatility.benchmarks` (rolling, EWMA and GARCH), `volatility.har` and `volatility.regime` (direct variance regressions), `volatility.walk` (monthly expanding refits), and `volatility.metrics` (paired QLIKE, MSE and calibration). A development smoke test has run. Full validation and holdout evaluation remain pending.
