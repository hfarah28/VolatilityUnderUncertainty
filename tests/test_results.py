"""Audit published aggregates offline without reopening the holdout."""
import json
from math import isclose
from pathlib import Path
from statistics import NormalDist
import unittest


class PublishedResults(unittest.TestCase):
    def test_regime_partition_and_inference(self):
        for period in ("validation", "holdout"):
            result = json.loads(Path(f"docs/{period}.json").read_text())
            scores = result["scores"]
            self.assertEqual(len(scores), 6)
            n = scores["baseline"]["n"]
            for model, score in scores.items():
                self.assertEqual(score["n"], n)
                groups = [g[model] for g in result["by_regime"].values()]
                self.assertEqual(sum(g["n"] for g in groups), n)
                for key in ("qlike", "mse"):
                    weighted = sum(g["n"] * g[key] for g in groups) / n
                    self.assertTrue(isclose(weighted, score[key], rel_tol=1e-10))
            for model, stats in result["baseline_minus_candidate_qlike"].items():
                delta = scores["baseline"]["qlike"] - scores[model]["qlike"]
                for method in ("hac", "bootstrap"):
                    self.assertAlmostEqual(stats[method]["mean"], delta, places=11)
                hac = stats["hac"]
                bound = delta - NormalDist().inv_cdf(.95) * hac["se"]
                self.assertAlmostEqual(hac["lower95"], bound, places=11)
                if period == "holdout" and model == "extended":
                    self.assertEqual(result["primary_improvement"], bound > 0)
