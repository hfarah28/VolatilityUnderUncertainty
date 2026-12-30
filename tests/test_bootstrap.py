import unittest

import numpy as np

from volatility.bootstrap import bootstrap


class BootstrapTests(unittest.TestCase):
    def test_explicit_resampling_across_batches(self):
        x = np.arange(11.) - 4.75
        starts = np.random.default_rng(42).integers(11, size=(301, 3))
        ndx = (starts[:, :, None] + np.arange(4)) % 11
        null = x[ndx.reshape(301, -1)[:, :11]].mean(axis=1) - x.mean()
        result = bootstrap(x, 4, 301, 42)
        self.assertAlmostEqual(result["lower95"], x.mean() - np.quantile(null, .95))
        self.assertEqual(result["p_value"], (1 + sum(null >= x.mean())) / 302)

    def test_defaults_and_guards(self):
        x = np.arange(53.)
        self.assertEqual(bootstrap(x), bootstrap(x))
        for block in (0, 53, 1.5):
            with self.assertRaises(ValueError):
                bootstrap(x, block)
        with self.assertRaises(ValueError):
            bootstrap(np.ones(53))
