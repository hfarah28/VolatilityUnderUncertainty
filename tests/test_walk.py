import unittest
import pandas as pd
from test_har import sample
from volatility.walk import walk_forward


class WalkTests(unittest.TestCase):
    def test_refits_and_bounds(self):
        out = walk_forward(sample(), "2001-06-01", "2001-09-30")
        self.assertEqual(out.refit.nunique(), 4)
        self.assertTrue((out.last_label <= out.refit).all())
        self.assertTrue((out.refit <= out.index).all())
        self.assertTrue((out.target_end <= pd.Timestamp("2001-09-30")).all())
        self.assertTrue((out[["baseline", "extended"]] > 0).all().all())
        for _, group in out.groupby(out.index.to_period("M")):
            self.assertTrue((group.refit == group.index[0]).all())

    def test_future_shock(self):
        raw = sample()
        before = walk_forward(raw, "2001-06-01", "2001-09-30")
        raw.loc["2001-08-01":] *= 7
        after = walk_forward(raw, "2001-06-01", "2001-09-30")
        cols = ["baseline", "extended"]
        pd.testing.assert_frame_equal(before.loc[:"2001-07-31", cols],
                                      after.loc[:"2001-07-31", cols])

    def test_holdout_guard(self):
        with self.assertRaises(ValueError):
            walk_forward(sample(), "2001-06-01", "2016-01-01")
