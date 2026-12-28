# Research roadmap and execution protocol

Status: **not started — protocol phase**. This is an AI-assisted independent portfolio research project, not a live trading system, investment recommendation, or peer-reviewed publication.

## Research question
Does cross-sectional industry-return dispersion add predictive information to a volatility model, particularly during high-volatility market regimes, after controlling for lagged market volatility? The primary outcome is out-of-sample forecast loss, not an equity curve or trading returns.

## Prespecification before analysis
- Use the Kenneth French Data Library daily US market factor and risk-free return (market total return = Mkt-RF + RF in consistent units), plus 10 daily value-weighted industry total returns. Verify original source links, definitions, units, date alignment, missing sentinels and data vintage. Save checksums and retrieval dates; do not commit raw licensed data. Include reproducible download instructions and synthetic test fixtures.
- Target: next-five-trading-session mean squared daily market total return, a noisy daily-return-based proxy for variance, not intraday realized volatility. Forecast at the close of day t; only information through t is available, and training labels must be fully observed by forecast origin. Use strictly positive forecast variances with a documented numerical floor.
- Warm-up before 1990; development 1990–2004; expanding chronological validation 2005–2015; reserve 2016–2025 until model choices, code and analysis plan are frozen. Existing historical familiarity and data revisions mean this is not a genuinely prospective holdout.
- Compare historical variance (rolling 22 days), EWMA (lambda .94), Gaussian GARCH(1,1) with multi-step expected variance, and a HAR-style model using daily, 5-day and 22-day squared-return averages. Explicitly distinguish HAR-style daily variance proxies from intraday realized-variance HAR.
- Candidate extension: add past industry return cross-sectional dispersion (daily and averaged), and a causal high-volatility regime indicator defined using trailing market variance and a threshold estimated only on training data. Primary contrast: extended model vs otherwise identical HAR-style baseline. Freeze estimation, feature windows, threshold and variance floors before inspecting reserved outcomes.
- Forecast-positive model specification and calibration, e.g. log-link quasi-likelihood or transparent positive forecast transformation, to be fixed in the protocol. No ex-post selection of regimes, crisis windows, targets, horizons or metrics to obtain favorable results.
- Primary loss QLIKE = y/f + log(f), equivalent for pairwise comparisons to the normalized QLIKE when y>0; also MSE, calibration ratio, and regime breakdown. Because five-session targets overlap, use HAC-aware inference on paired loss differentials and a block-bootstrap sensitivity. State model refit cadence, seeds and uncertainty method in the committed protocol before validation. Treat additional comparisons as exploratory or correct for multiplicity.
- Primary success criterion: mean out-of-sample QLIKE improvement versus prespecified HAR baseline with a positive one-sided 95% lower confidence bound for baseline loss minus extension loss in the reserved years. Report negative findings without retuning. Benchmark regime robustness and computational efficiency; do not claim investment performance.

## Milestones (complete in order)
- [ ] 1. Verify primary literature and dataset access. Commit detailed frozen analytical protocol and source/licensing/vintage documentation before inspecting outcomes.
- [ ] 2. Build date-aligned ingestion and strictly causal target/feature generation. Unit tests cover missing values, unit conversion, warm-up, look-ahead, future perturbation, and label maturity.
- [ ] 3. Implement rolling variance, EWMA and GARCH numerical benchmarks, with analytic/reference checks, constrained estimation and failure handling. Add tests.
- [ ] 4. Implement HAR-style variance baseline and dispersion feature extension, with causal fit and predictive positivity. Test coefficients, forecasting and scaling.
- [ ] 5. Implement training-only regime rule and extended model, then chronological expanding validation and refit cadence. Check no future fitting and matching forecast dates. Compare on development/validation only.
- [ ] 6. Implement QLIKE, MSE, HAC inference and paired block bootstrap. Run discovery/validation, archive aggregate metrics and freeze chosen primary specification in commit before reserved evaluation.
- [ ] 7. Evaluate frozen models once on 2016–2025; report all primary and sensitivity results, uncertainty, regime/crisis diagnostics, negative findings and limitations.
- [ ] 8. Complete reproducible research report with equations, primary citations, sample sizes, tables and figures, test suite, provenance, exact reproduction commands. Mark project complete after verified outputs and successful tests.

