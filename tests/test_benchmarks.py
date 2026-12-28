import unittest
import numpy as np
import pandas as pd
from volatility.benchmarks import rolling_variance, ewma_variance, Garch, fit_garch, FLOOR


class BenchmarkTests(unittest.TestCase):
    def test_rolling_uses_current_close(self):
        r = pd.Series([.01, .02, .03, .04])
        f = rolling_variance(r, window=2)
        self.assertTrue(np.isnan(f.iloc[0]))
        self.assertAlmostEqual(f.iloc[2], (.02**2+.03**2)/2)

    def test_ewma_recursion(self):
        r = pd.Series([.01, .02, .03, .04])
        f = ewma_variance(r, decay=.9, warmup=2)
        initial = (.01**2+.02**2)/2
        self.assertAlmostEqual(f.iloc[1], initial)
        self.assertAlmostEqual(f.iloc[2], .9*initial+.1*.03**2)
        self.assertTrue(np.isnan(f.iloc[0]))

    def test_causal_prefix_and_floor(self):
        r = pd.Series(np.linspace(-.02, .02, 40))
        other = r.copy()
        other.iloc[30:] *= 100
        for model in (rolling_variance, ewma_variance):
            pd.testing.assert_series_equal(model(r).iloc[:30], model(other).iloc[:30])
            self.assertEqual(model(pd.Series(np.zeros(30))).iloc[-1], FLOOR)

    def test_garch_filter_and_horizon(self):
        model = Garch(.00001, .1, .8)
        expected = .00001+.1*.02**2+.8*model.unconditional
        self.assertAlmostEqual(model.next_variance(np.array([.02])), expected)
        expected_second = model.omega + .9*expected
        self.assertAlmostEqual(model.forecast(np.array([.02]), 2),
                               (expected+expected_second)/2)
        self.assertAlmostEqual(model.forecast(np.array([.02]), 1), expected)

    def test_constant_variance_garch(self):
        model = Garch(.0001, 0, 0)
        self.assertAlmostEqual(model.forecast(np.array([.01, .5]), 5), .0001)

    def test_fit_synthetic_stationary_process(self):
        rng = np.random.default_rng(12)
        h = .0001
        series = []
        for _ in range(600):
            r = np.sqrt(h)*rng.normal()
            series.append(r)
            h = .000005+.12*r*r+.83*h
        series = np.array(series)
        model = fit_garch(series[:500])
        self.assertGreater(model.omega, 0)
        self.assertLess(model.alpha+model.beta, 1)
        self.assertTrue(np.isfinite(model.forecast(series[:510])))
        self.assertGreater(model.forecast(series[:510]), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Garch(.1, .5, .5)
        with self.assertRaises(ValueError):
            fit_garch(np.zeros(100))
        with self.assertRaises(ValueError):
            fit_garch(np.ones(99))
        with self.assertRaises(ValueError):
            ewma_variance(pd.Series([.1]), decay=1)
        with self.assertRaises(ValueError):
            rolling_variance(pd.Series([np.nan]))


if __name__ == "__main__":
    unittest.main()
