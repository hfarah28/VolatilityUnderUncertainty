# Reserved evaluation specification

Locked after inspecting 2005–2015 validation, before evaluating 2016–2025.
This retrospective test uses the recorded October 2026 vintage. Revisions
and release delays limit claims about real-time implementability.

The single primary comparison is HAR versus HAR plus daily and five-session
industry dispersion. This isolates the extra features while retaining the
same intercept, 1/5/22-session market variance proxies, OLS fit and 1e-12
floor. The high-regime interaction model is exploratory, as are rolling
22-session variance, EWMA (.94), GARCH and subgroup comparisons.

Use 1988–1989 warm-up and expanding training from 1990. Refit at the first
session close each month using all then-mature labels, including earlier
reserved labels as they mature. Each forecast targets the next five sessions'
mean squared market total return. Require all six forecasts at each eligible
close, ending five sessions before the final 2025 close. Abort on missing
forecasts, data drift or failed fits. Never tune on reserved outcomes.

Use mean baseline minus extension QLIKE (y/f + log f). Declare improvement
only if the one-sided 95% Bartlett HAC lower bound at lag 10 exceeds zero.
Report the centered circular bootstrap basic lower bound separately as a
sensitivity check (20 sessions, 9,999 draws, seed 20261228). Report MSE,
calibration and descriptive breakdowns using the monthly mature-training
75th percentile of rv22, with strict exceedance defining high volatility.

Run python -m volatility.lock from the repository root to check frozen files
without computing forecasts. The future evaluation entry point must verify
this manifest and the local archive vintage before calling the fixed runner.
Preserve the original lock commit as the reference for any disclosed fixes.
