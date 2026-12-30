import unittest

import numpy as np
import pandas as pd

from volatility.inference import hac


class HacTests(unittest.TestCase):
    def test_bartlett_matrix(self):
        x = np.arange(18.) ** 2
        weights = np.maximum(0, 1 - np.abs(np.subtract.outer(np.arange(18), np.arange(18))) / 11)
        z = x - x.mean()
        se = np.sqrt(z @ weights @ z) / len(x)
        self.assertAlmostEqual(hac(x)["se"], se)
        self.assertAlmostEqual(hac(x)["lower95"], x.mean() - 1.644853627 * se)
        self.assertLess(hac(x)["p_value"], hac(-x)["p_value"])

    def test_zero_lag_and_invalid_samples(self):
        self.assertAlmostEqual(hac([1, 3], 0)["se"], 1 / np.sqrt(2))
        for x in ([1, np.nan], [1, 1], [[1, 2]], pd.Series([1, 2], index=[2, 1])):
            with self.assertRaises(ValueError):
                hac(x, 0)
        with self.assertRaises(ValueError):
            hac([1, 2], 2)
