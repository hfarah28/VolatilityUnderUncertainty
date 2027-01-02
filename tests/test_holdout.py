import unittest
from unittest.mock import patch

from test_har import sample
from volatility.holdout import evaluate, main
from volatility.walk import walk_all


class HoldoutTests(unittest.TestCase):
    @patch("volatility.holdout._reserved_forecasts")
    @patch("volatility.holdout.read_daily_archive", side_effect=ValueError("invalid ZIP"))
    def test_invalid_archive_aborts_before_forecasting(self, reader, forecast):
        with self.assertRaisesRegex(ValueError, "invalid ZIP"):
            evaluate()
        forecast.assert_not_called()

    @patch("volatility.holdout.evaluate")
    @patch("volatility.holdout.Path.exists", return_value=True)
    def test_no_overwrite(self, exists, run):
        with self.assertRaises(FileExistsError):
            main()
        run.assert_not_called()

    @patch("volatility.holdout.inputs", return_value=None)
    @patch("volatility.holdout._reserved_forecasts")
    def test_primary_rule_on_synthetic_sample(self, forecast, inputs):
        out = walk_all(sample(), "2001-06-01", "2001-09-30")
        forecast.return_value = out
        for factor in (1, 10):
            out["baseline"] = out.target * factor
            out["extended"] = out.target * (1.5 + out.target)
            result = evaluate()
            self.assertEqual(result["primary_improvement"], factor == 10)
