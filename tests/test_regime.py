import unittest

import numpy as np
import pandas as pd

from test_har import sample
from volatility.features import build_dataset, matured_rows
from volatility.har import EXTENDED
from volatility.regime import REGIME_FEATURES, fit_regime_har
from volatility.walk import walk_forward


class RegimeTests(unittest.TestCase):
    def test_known_coefficients_and_threshold(self):
        data = build_dataset(sample())
        t = data.index[190]
        train = matured_rows(data, t, list(EXTENDED))
        cutoff = train.rv22.quantile(.75)
        high = (data.rv22 > cutoff).astype(float)
        weights = np.arange(1, len(REGIME_FEATURES)+1) / 20
        weights[5] = .00002
        data["target"] = (.00001 + data[list(EXTENDED)] @ weights[:5]
                          + high * weights[5]
                          + high * data.dispersion * weights[6]
                          + high * data.dispersion5 * weights[7])
        fit = fit_regime_har(data, t)
        self.assertEqual(fit.threshold, cutoff)
        self.assertEqual(fit.high_observations, int((train.rv22 > cutoff).sum()))
        self.assertEqual(fit.observations, len(train))
        self.assertEqual(fit.last_label, t)
        np.testing.assert_allclose(fit.coefficients, np.r_[.00001, weights], atol=1e-10)
        for _, row in data.loc[t:].iterrows():
            self.assertAlmostEqual(fit.predict(row), row.target, places=12)
        boundary = data.loc[t].copy()
        boundary["rv22"] = cutoff
        self.assertFalse(fit.is_high(boundary))
        with self.assertRaises(ValueError):
            fit.predict(data.iloc[189])

    def test_mature_cutoff_and_future_invariance(self):
        raw = sample()
        t = raw.index[150]
        data = build_dataset(raw)
        fit = fit_regime_har(data, t)
        eligible = matured_rows(data, t, list(EXTENDED))
        self.assertEqual(fit.threshold, eligible.rv22.quantile(.75))
        # Corrupt immature rows, including ones whose features are already known.
        data.loc[raw.index[146]:, list(EXTENDED)] *= 200
        data.loc[raw.index[146]:, "target"] *= 100
        self.assertEqual(fit, fit_regime_har(data, t))
        raw.iloc[151:] *= 100
        self.assertEqual(fit, fit_regime_har(build_dataset(raw), t))

    def test_scaling_and_degenerate_regime(self):
        raw = sample()
        d = build_dataset(raw)
        t = d.index[150]
        base = fit_regime_har(d, t)
        scaled = build_dataset(3 * raw)
        fit = fit_regime_har(scaled, t)
        self.assertAlmostEqual(fit.threshold, 9 * base.threshold, places=12)
        self.assertEqual(fit.high_observations, base.high_observations)
        self.assertAlmostEqual(fit.predict(scaled.loc[t]), 9 * base.predict(d.loc[t]), places=12)
        d["rv22"] = 1.
        with self.assertRaises(ValueError):
            fit_regime_har(d, t)

    def test_walk_threshold_frozen_monthly_and_future_shocks(self):
        raw = sample()
        before = walk_forward(raw, "2001-06-01", "2001-09-30")
        self.assertTrue((before.regime_extended > 0).all())
        for _, group in before.groupby(before.index.to_period("M")):
            self.assertEqual(group.regime_threshold.nunique(), 1)
            self.assertEqual(group.n_high_train.nunique(), 1)
        raw.loc["2001-08-01":] *= 20
        after = walk_forward(raw, "2001-06-01", "2001-09-30")
        cols = ["regime_extended", "high_regime", "regime_threshold", "n_high_train"]
        pd.testing.assert_frame_equal(before.loc[:"2001-07-31", cols],
                                      after.loc[:"2001-07-31", cols])
