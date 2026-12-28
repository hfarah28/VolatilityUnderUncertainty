# Volatility Under Uncertainty

**Research question:** Does cross-sectional industry dispersion improve market variance forecasting across changing volatility regimes, relative to standard time-series models?

The study will compare rolling variance, EWMA, GARCH, HAR-style and regime-aware forecasting models using causal historical evaluation and a reserved period. See [research roadmap](ROADMAP.md) for the initial design and reproducibility standards.

**Current status:** initial data pipeline and three benchmarks implemented; verified on synthetic data only. Real data ingestion and empirical results pending. Independent research; not a trading system or investment recommendation.

## Getting started

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
````

The test suite uses generated data and local ZIP fixtures; no network or data subscriptions are required. See the [source notes](docs/DATA.md) for the real-data inputs. Core modules: `volatility.data` (archive parsing and alignment), `volatility.features` (causal features and forward labels), `volatility.benchmarks` (rolling, EWMA and GARCH). The empirical evaluation has not started.
