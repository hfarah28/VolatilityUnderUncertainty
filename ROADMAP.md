# Research roadmap and execution protocol

Status: **models implemented and source archives validated; empirical evaluation pending**. This is an AI-assisted independent portfolio research project, not a live trading system, investment recommendation, or peer-reviewed publication.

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
- [ ] 2. Build date-aligned ingestion and strictly causal target/feature generation. Unit tests cover missing values, unit conversion, warm-up, look-ahead, future perturbation, and label maturity. Synthetic implementation and tests pass; both source archives and aligned input span validated.
- [ ] 3. Implement rolling variance, EWMA and GARCH numerical benchmarks, with analytic/reference checks, constrained estimation and failure handling. Add tests. Initial benchmark implementations and synthetic tests pass; empirical integration pending.
- [ ] 4. Implement HAR-style variance baseline and dispersion feature extension, with causal fit and predictive positivity. Test coefficients, forecasting and scaling.
- [ ] 5. Implement training-only regime rule and extended model, then chronological expanding validation and refit cadence. Check no future fitting and matching forecast dates. Compare on development/validation only.
- [ ] 6. Implement QLIKE, MSE, HAC inference and paired block bootstrap. Run discovery/validation, archive aggregate metrics and freeze chosen primary specification in commit before reserved evaluation.
- [ ] 7. Evaluate frozen models once on 2016–2025; report all primary and sensitivity results, uncertainty, regime/crisis diagnostics, negative findings and limitations.
- [ ] 8. Complete reproducible research report with equations, primary citations, sample sizes, tables and figures, test suite, provenance, exact reproduction commands. Mark project complete after verified outputs and successful tests.


## Two-week sprint (December 28–January 10)
Runs 1–3: protocol, ingestion and benchmarks; 4–6: dispersion and regimes; 7–9: chronological validation and frozen holdout; 10–12: inference, figures and report; 13–14: verification only. Trim optional extensions before validity checks. No reserved outcomes inspected.

## Prespecified technical conventions (December 28)
- Require identical ordered dates after selecting the intended input period; reject missing sentinels before conversion. Preserve archive hashes and header vintages locally. The data library may revise historical returns. Official archives are identified in the ingestion module; actual download and format verification remain pending.
- Forecast at close t; target sessions t+1 through t+5. Training origin s is eligible only if s+5 <= t. Evaluation origins and all target sessions must lie within the evaluation period; use 1988–1989 as warm-up only.
- Dispersion is the population cross-sectional variance of the ten decimal industry returns; use daily and five-session rolling dispersion. Forecast variance floor 1e-12. Rolling and EWMA forecast a constant expected daily variance over the horizon; GARCH averages five conditional expected variances. Zero mean, stationary GARCH, persistence <= .999, percent-unit quasi-MLE with conversion back to decimal variance.
- Primary inference: paired loss difference baseline minus extension; Bartlett HAC lag 10 and centered circular block bootstrap of length 20, 9,999 draws, seed 20261228; one-sided basic 95% lower bound. Refit at first trading close of each calendar month using only matured labels for supervised models. Parameters fixed between refits. These choices precede outcome inspection.
- Corsi (2009), [A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001), motivates daily/weekly/monthly features; our daily squared-return proxy is not intraday realized variance.

## Run 1 recovery (December 28)
Python package, archive parser/provenance, causal features and rolling/EWMA/GARCH benchmarks implemented. 17 synthetic unit tests passed locally with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. External archive access still pending; no empirical forecast or holdout results. Next: download and record actual archive vintage; implement HAR-style and dispersion models and walk-forward refit orchestration. If data is blocked, continue independent synthetic implementation and tests, then return to the empirical milestone.

## December 29 implementation decisions

Fit the HAR-style baseline by ordinary least squares in variance levels with an
intercept and 1/5/22-session trailing mean squared returns. Add daily and
five-session mean industry dispersion for the paired extension. Floor both
predictions at 1e-12. Reject rank-deficient fits. This isolates the contribution
of dispersion. The regime interaction specification remains open.

The development runner takes a calendar month start, refits at each first
available session close and records the latest mature label. Supply complete
ordered history including warm-up. The runner rejects evaluation after 2015.
Synthetic tests cover coefficient recovery, scaling, monthly refits and future
shocks. Archive verification, regime modelling and empirical comparisons remain
pending. No reserved results have been inspected.

## December 30 implementation: regimes and paired losses

Add a third model to the existing paired HAR and dispersion runner. At each
monthly refit, estimate the 75th percentile (linear quantile) of trailing
22-session mean squared market returns over the same mature training sample.
Classify a forecast close as high-volatility when its rv22 strictly exceeds
that fitted cutoff. The cutoff stays fixed between refits. Add a high-regime
intercept and interactions with daily and five-session dispersion to the
extended HAR design. OLS remains in variance levels (column-scaled for
numerical conditioning); predictions are floored at 1e-12. Reject insufficient,
single-regime or rank-deficient training designs. No outcome-based tuning of
the threshold or interactions has been conducted.

The runner records the cutoff, causal regime and high-regime training count
with common forecast origins and targets. QLIKE (y/f + log(f)), MSE, and
calibration (mean target / mean forecast) now use strict complete paired
samples; baseline-minus-candidate losses are retained by origin for future HAC
and bootstrap inference. Regime subgroup summaries are descriptive only.
The 2016–2025 evaluation guard is unchanged. 33 unit tests pass, including
exact synthetic coefficient recovery, mature-cutoff/future-perturbation checks,
monthly refits, analytical losses, scale behavior and end-to-end pairing.
The primary contrast and inference must still be locked before holdout release.

## December 30 source retrieval and validation

Both official CSV ZIP downloads succeeded in the recovery execution environment.
Headers identify 202610 CRSP. The two archives have 26,360 ordered observations
each; exact alignment over 1988–2025 gives 9,572 sessions. Validated schema,
units, missing sentinel rejection, ordered unique dates, value-weighted table
and source hashes. See [data documentation](docs/DATA.md) and
[recorded provenance](docs/data-vintage.json). The executable validator
(`python -m volatility.vintage`) rejects a different archive vintage. Raw
archives stay in ignored local storage; future runs must obtain or preserve
the exact vintage, or document a new one before evaluation. 35 synthetic
unit tests pass and the live-archive vintage validation succeeds.
No model outcomes, including reserved outcomes, have been evaluated.
Next: implement paired HAC and block-bootstrap inference, integrate the
remaining benchmark forecasts into a common expanding validation runner,
then run the prespecified pre-2016 analysis.

## December 30 integration check

After verifying the recorded vintage, run this development check from the
repository root. The six models shared 34 forecast origins and two monthly
refits. This short interval tests execution only. It cannot establish
predictive improvement, especially with 20-session bootstrap blocks.

```python
from volatility.data import read_daily_archive, align_returns
from volatility.walk import walk_all
from volatility.metrics import ALL_MODELS, summarize, paired_losses, loss_differential
from volatility.inference import hac
from volatility.bootstrap import bootstrap

f, i = [read_daily_archive("data/"+k+".zip", k)[0].loc["1988":"2004"]
        for k in ("factors", "industries")]
out = walk_all(align_returns(f, i), "2004-01-01", "2004-02-29")
print(summarize(out, ALL_MODELS))
d = loss_differential(paired_losses(out, ALL_MODELS), "baseline", "extended")
print(hac(d), bootstrap(d))
```

Rolling and EWMA include warm-up. GARCH estimates parameters from 1990
through each monthly refit close and filters through each forecast close.
HAC uses the normal one-sided bound with lag 10. The bootstrap uses the
95th percentile of centered resampled means for its basic lower bound.
Use complete chronological differences. Full 2005–2015 validation, the
specification lock and reserved evaluation remain pending.

## December 31 validation

The vintage-checked runner evaluated all six models from January 2005 through
December 2015. It checks every eligible forecast date and excludes the last
five origins so all outcomes mature by year end. The GARCH likelihood now
uses a linear filter with the original unconditional initialization. Tests
compare each conditional variance to the scalar recursion.

[Aggregate validation results](docs/validation.json) include paired QLIKE
inference and descriptive regime summaries. Baseline minus dispersion was
−0.000881, with one-sided 95% lower bounds of −0.003662 (HAC) and −0.003672
(bootstrap). Neither extension improved average validation QLIKE. No models
were retuned. Next, review and commit the specification lock before any
2016–2025 evaluation.

## December 31 specification lock

[Reserved analysis plan](docs/HOLDOUT.md) fixes the dispersion-only extension
as primary, with HAC as the decision rule and bootstrap as sensitivity.
Run `python -m volatility.lock` before evaluation. The public validation
functions still reject reserved dates. Next, verify the archive vintage and
run the frozen evaluation once, preserving all results regardless of sign.

## January 1 — reserved results archived

The frozen evaluation ran once at 72c540e with the original pinned inputs.
The primary improvement criterion was unmet. See [results](docs/holdout.json).
No model settings changed. Use these aggregates for figures, robustness
discussion and the final paper. Keep exploratory results distinct and
disclose AI assistance. The offline audit reconciles group losses and checks
the HAC decision without recomputing forecasts.
