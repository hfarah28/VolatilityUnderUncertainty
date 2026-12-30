import unittest
from unittest.mock import patch

import pandas as pd

from test_har import sample
from volatility.benchmarks import Garch, ewma_variance
from volatility.metrics import ALL_MODELS, summarize
from volatility.walk import walk_all


class IntegratedTests(unittest.TestCase):
    def test_refit_history_and_future_invariance(self):
        raw = sample()
        model = Garch(.00001, .1, .8)
        with patch("volatility.benchmarks.fit_garch", return_value=model) as fit:
            out = walk_all(raw, "2001-07-01", "2001-09-30", "2001-02-01")
            self.assertEqual(fit.call_count, 3)
            for call, t in zip(fit.call_args_list, out.refit.unique()):
                self.assertEqual(call.args[0].tolist(), raw.market.loc["2001-02-01":t].tolist())
            t = out.index[7]
            self.assertAlmostEqual(out.garch.loc[t], model.forecast(raw.market.loc["2001-02-01":t]))
            self.assertAlmostEqual(out["rolling"].loc[t], raw.market.loc[:t].tail(22).pow(2).mean())
            self.assertAlmostEqual(out.ewma.loc[t], ewma_variance(raw.market.loc[:t]).iloc[-1])
            raw.loc["2001-08-01":] *= 20
            changed = walk_all(raw, "2001-07-01", "2001-09-30", "2001-02-01")
            pd.testing.assert_frame_equal(out.loc[:"2001-07-31", list(ALL_MODELS)],
                                          changed.loc[:"2001-07-31", list(ALL_MODELS)])

    def test_real_optimizer_and_guard(self):
        out = walk_all(sample(), "2001-07-01", "2001-07-31")
        scores = summarize(out, ALL_MODELS)
        self.assertEqual(len(scores), 6)
        self.assertTrue((scores.n == len(out)).all())
        with self.assertRaises(ValueError):
            walk_all(sample(), "2001-07-01", "2016-01-01")
