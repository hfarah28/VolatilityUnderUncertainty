import copy
import tempfile
import unittest
from pathlib import Path

from test_data import archive
from volatility.data import FACTOR_COLUMNS, INDUSTRY_COLUMNS
from volatility.vintage import validate_archives, verify_vintage


class VintageTests(unittest.TestCase):
    def test_validation_and_checksum_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            archive(d / "factors.zip", FACTOR_COLUMNS,
                    ["19880104,1,2,3,0.1", "20251231,1,2,3,0.1"])
            archive(d / "industries.zip", INDUSTRY_COLUMNS,
                    [x + "," + ",".join(["1"] * 10)
                     for x in ("19880104", "20251231")])
            observed = validate_archives(d)
            self.assertEqual(observed["aligned_period"],
                             {"start": "1988-01-04", "end": "2025-12-31",
                              "rows": 2, "requested_years": [1988, 2025]})
            self.assertEqual(len(observed["archives"]["factors"]["sha256"]), 64)
            verify_vintage(observed, observed)
            expected = copy.deepcopy(observed)
            expected["archives"]["factors"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_vintage(observed, expected)
            expected = copy.deepcopy(observed)
            expected["aligned_period"]["rows"] += 1
            with self.assertRaisesRegex(ValueError, "aligned period"):
                verify_vintage(observed, expected)

    def test_reject_misaligned_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            archive(d / "factors.zip", FACTOR_COLUMNS, ["19880104,1,2,3,0.1"])
            archive(d / "industries.zip", INDUSTRY_COLUMNS,
                    ["19880105," + ",".join(["1"] * 10)])
            with self.assertRaisesRegex(ValueError, "dates"):
                validate_archives(d)
