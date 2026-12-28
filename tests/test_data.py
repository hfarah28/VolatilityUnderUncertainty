import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from volatility.data import (read_daily_archive, align_returns, FACTOR_COLUMNS,
                             INDUSTRY_COLUMNS)
from volatility.features import build_dataset, matured_rows, evaluation_rows


def archive(path, columns, rows, preamble="Daily Value Weighted Returns"):
    with ZipFile(path, "w") as z:
        z.writestr("daily.csv", preamble + "\n," + ",".join(columns) + "\n"
                   + "\n".join(rows) + "\n\nEqual Weighted Returns\n,ignored\n")


class DataTests(unittest.TestCase):
    def test_factor_units_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.zip"
            archive(path, FACTOR_COLUMNS, ["20000103,1,2,3,0.1"])
            data, meta = read_daily_archive(path, "factors")
            self.assertAlmostEqual(data.iloc[0]["Mkt-RF"], .01)
            self.assertEqual(len(meta["sha256"]), 64)
            self.assertEqual(meta["rows"], 1)

    def test_industry_value_weighted_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "i.zip"
            archive(path, INDUSTRY_COLUMNS, ["20000103," + ",".join(["1"] * 10)])
            data, _ = read_daily_archive(path, "industries")
            self.assertEqual(data.shape, (1, 10))
            np.testing.assert_allclose(data, .01)

    def test_reject_sentinels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.zip"
            for bad in ("-99.99", "-999", "nan"):
                archive(path, FACTOR_COLUMNS, [f"20000103,{bad},2,3,0.1"])
                with self.assertRaises(ValueError):
                    read_daily_archive(path, "factors")

    def test_reject_duplicate_and_nonmonotonic_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.zip"
            for day in ("20000103", "20000102"):
                archive(path, FACTOR_COLUMNS, ["20000103,1,2,3,4", f"{day},1,2,3,4"])
                with self.assertRaises(ValueError):
                    read_daily_archive(path, "factors")

    def test_reject_equal_weighted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "i.zip"
            archive(path, INDUSTRY_COLUMNS, ["20000103," + ",".join(["1"] * 10)],
                    "Daily Equal Weighted Returns")
            with self.assertRaises(ValueError):
                read_daily_archive(path, "industries")

    def test_align_market_and_reject_different_dates(self):
        dates = pd.bdate_range("2000-01-03", periods=3)
        factors = pd.DataFrame([[.01, .02, .03, .001]] * 3, index=dates,
                               columns=FACTOR_COLUMNS)
        industries = pd.DataFrame(.01, index=dates, columns=INDUSTRY_COLUMNS)
        np.testing.assert_allclose(align_returns(factors, industries).market, .011)
        with self.assertRaises(ValueError):
            align_returns(factors, industries.iloc[1:])


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2000-01-03", periods=40)
        rng = np.random.default_rng(42)
        self.returns = pd.DataFrame(rng.normal(0, .01, (40, 11)), index=self.dates,
                                    columns=["market", *INDUSTRY_COLUMNS])
        self.data = build_dataset(self.returns)

    def test_target_and_maturity(self):
        t = 25
        self.assertAlmostEqual(self.data.target.iloc[t],
                               (self.returns.market.iloc[t+1:t+6] ** 2).mean())
        self.assertEqual(self.data.target_end.iloc[t], self.dates[t+5])
        self.assertTrue(self.data.target.iloc[-5:].isna().all())
        rows = matured_rows(self.data, self.dates[t], ["rv5"])
        self.assertEqual(rows.index[-1], self.dates[t-5])

    def test_warmup_and_dispersion(self):
        self.assertTrue(self.data.rv22.iloc[:21].isna().all())
        self.assertAlmostEqual(self.data.rv22.iloc[21],
                               (self.returns.market.iloc[:22] ** 2).mean())
        self.assertAlmostEqual(self.data.dispersion.iloc[0],
                               np.var(self.returns.iloc[0, 1:]))

    def test_future_perturbation(self):
        altered = self.returns.copy()
        altered.iloc[26:] *= 100
        changed = build_dataset(altered)
        cols = ["rv1", "rv5", "rv22", "dispersion", "dispersion5"]
        pd.testing.assert_frame_equal(self.data[cols].iloc[:26], changed[cols].iloc[:26])
        pd.testing.assert_series_equal(self.data.target.iloc[:21], changed.target.iloc[:21])
        self.assertNotEqual(self.data.target.iloc[25], changed.target.iloc[25])

    def test_period_boundaries(self):
        eligible = evaluation_rows(self.data, str(self.dates[5].date()), str(self.dates[30].date()))
        self.assertEqual(eligible.index[0], self.dates[5])
        self.assertEqual(eligible.index[-1], self.dates[25])


if __name__ == "__main__":
    unittest.main()
