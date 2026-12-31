import json
import unittest

import numpy as np

from test_har import sample
from volatility.benchmarks import _variance_path
from volatility.metrics import ALL_MODELS
from volatility.validation import report
from volatility.walk import walk_all


class ValidationTests(unittest.TestCase):
    def test_filter_matches_scalar_likelihood_timing(self):
        x = np.random.default_rng(1).normal(size=500)
        for a, b in ((.05, .9), (.01, .989), (.4, 0)):
            h = .04 / (1 - a - b)
            expected = []
            for r in x:
                expected.append(h)
                h = .04 + a*r*r + b*h
            np.testing.assert_allclose(_variance_path(x, .04, a, b), expected,
                                       rtol=1e-13)

    def test_common_calendar_and_chronology(self):
        out = walk_all(sample(), "2001-06-01", "2001-09-30")
        result = json.loads(json.dumps(report(out), allow_nan=False))
        self.assertEqual(result["refits"], 4)
        for model in ALL_MODELS:
            self.assertEqual(result["scores"][model]["n"], len(out))
            self.assertEqual(sum(g[model]["n"] for g in result["by_regime"].values()),
                             len(out))
        expected = (out.target / out.baseline - out.target / out.extended
                    + np.log(out.baseline / out.extended)).mean()
        comparison = result["baseline_minus_candidate_qlike"]["extended"]
        for method in ("hac", "bootstrap"):
            self.assertAlmostEqual(comparison[method]["mean"], expected)
        out.loc[out.index[0], "last_label"] = out.index[-1]
        with self.assertRaises(ValueError):
            report(out)
