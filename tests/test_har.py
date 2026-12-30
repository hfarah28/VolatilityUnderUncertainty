import unittest

import numpy as np
import pandas as pd

from volatility.data import INDUSTRY_COLUMNS
from volatility.features import build_dataset
from volatility.har import BASE, EXTENDED, Har, fit_har
from volatility.benchmarks import FLOOR


def sample():
    return pd.DataFrame(np.random.default_rng(123).normal(0, .01, (250, 11)),
                        columns=["market", *INDUSTRY_COLUMNS],
                        index=pd.bdate_range("2001-01-01", periods=250))


class HarTests(unittest.TestCase):
    def test_known_coefficients(self):
        data = build_dataset(sample())
        for names in (BASE, EXTENDED):
            weights = np.arange(1, len(names)+1) / 20
            data["target"] = .00001 + data[list(names)] @ weights
            model = fit_har(data, data.index[150], names == EXTENDED)
            np.testing.assert_allclose(model.coefficients, np.r_[.00001, weights], atol=1e-11)
            self.assertAlmostEqual(model.predict(data.iloc[151]), data.target.iloc[151])

    def test_maturity_and_future_invariance(self):
        raw = sample()
        origin = raw.index[150]
        model = fit_har(build_dataset(raw), origin, True)
        raw.iloc[151:] *= 50
        self.assertEqual(model, fit_har(build_dataset(raw), origin, True))
        self.assertEqual(model.last_label, origin)
        self.assertEqual(model.observations, 150-5-21+1)

    def test_scale(self):
        raw = sample()
        def forecast(r):
            d = build_dataset(r)
            return fit_har(d, d.index[150], True).predict(d.iloc[151])
        self.assertAlmostEqual(forecast(raw*3), 9*forecast(raw), places=12)

    def test_floor_and_backward_prediction(self):
        d = build_dataset(sample())
        t = d.index[100]
        model = Har(BASE, (-1., 0., 0., 0.), t, t, 75)
        self.assertEqual(model.predict(d.iloc[100]), FLOOR)
        with self.assertRaises(ValueError):
            model.predict(d.iloc[99])

    def test_degenerate_design(self):
        d = build_dataset(sample())
        d["rv5"] = d.rv1
        with self.assertRaises(ValueError):
            fit_har(d, d.index[150])
