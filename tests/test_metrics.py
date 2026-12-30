import unittest

import numpy as np
import pandas as pd

from test_har import sample
from volatility.metrics import paired_losses, loss_differential, summarize
from volatility.walk import walk_forward


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"target": [0., 2.], "baseline": [1., 1.],
                                   "extended": [1., 2.]},
                                  index=pd.bdate_range("2001-01-01", periods=2))

    def test_exact_losses_and_direction(self):
        losses = paired_losses(self.frame, ("baseline", "extended"))
        np.testing.assert_allclose(losses["qlike"]["baseline"], [0., 2.])
        np.testing.assert_allclose(losses["qlike"]["extended"], [0., 1.+np.log(2.)])
        np.testing.assert_allclose(losses["mse"]["baseline"], [1., 1.])
        np.testing.assert_allclose(losses["mse"]["extended"], [1., 0.])
        diff = loss_differential(losses, "baseline", "extended")
        np.testing.assert_allclose(diff, [0., 1.-np.log(2.)])
        self.assertTrue(diff.index.equals(self.frame.index))
        summary = summarize(self.frame, ("baseline", "extended"))
        self.assertEqual(summary.at["baseline", "calibration"], 1.)
        self.assertAlmostEqual(summary.at["extended", "calibration"], 2/3)
        self.assertEqual(summary.at["extended", "n"], 2)
        self.assertEqual(summary.at["extended", "mse"], .5)

    def test_invalid_values_and_indices_fail_instead_of_dropping(self):
        for col, value in (("baseline", 0.), ("extended", -1.),
                           ("target", -1.), ("target", np.nan), ("extended", np.inf)):
            frame = self.frame.copy()
            frame.iloc[0, frame.columns.get_loc(col)] = value
            with self.assertRaises(ValueError):
                paired_losses(frame, ("baseline", "extended"))
        for frame in (self.frame.iloc[::-1], pd.concat([self.frame, self.frame]),
                      self.frame.iloc[:0]):
            with self.assertRaises(ValueError):
                paired_losses(frame, ("baseline", "extended"))

    def test_qlike_difference_scale_invariant(self):
        a = paired_losses(self.frame, ("baseline", "extended"))
        b = paired_losses(self.frame * 9, ("baseline", "extended"))
        np.testing.assert_allclose(loss_differential(a, "baseline", "extended"),
                                   loss_differential(b, "baseline", "extended"), atol=1e-12)

    def test_end_to_end_common_sample(self):
        out = walk_forward(sample(), "2001-06-01", "2001-09-30")
        metrics = summarize(out)
        self.assertTrue((metrics.n == len(out)).all())
        self.assertTrue(np.isfinite(metrics.to_numpy()).all())
        groups = out.groupby("high_regime")
        self.assertEqual(sum(len(group) for _, group in groups), len(out))
        for _, group in groups:
            self.assertTrue((summarize(group).n == len(group)).all())
