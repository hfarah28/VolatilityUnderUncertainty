import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from volatility.lock import verify


class LockTests(unittest.TestCase):
    def test_committed_files(self):
        verify()

    def test_changed_file_and_missing_entry(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "docs").mkdir()
            manifest = root / "docs/analysis-lock.json"
            hashes = json.loads(Path("docs/analysis-lock.json").read_text())
            manifest.write_text(json.dumps(hashes))
            (root / "docs/HOLDOUT.md").write_text("different decision rule")
            with self.assertRaisesRegex(ValueError, "frozen file changed"):
                verify(root)
            del hashes["volatility/metrics.py"]
            manifest.write_text(json.dumps(hashes))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify(root)

    def test_fixed_calendar_with_synthetic_dates(self):
        from unittest.mock import patch
        import pandas as pd
        from volatility.lock import _reserved_forecasts

        dates = pd.bdate_range("2016-01-01", "2025-12-31")
        history = pd.DataFrame(index=dates)
        out = pd.DataFrame(index=dates[:-5])
        out["refit"] = out.index.to_period("M").to_timestamp()
        with patch("volatility.lock._paired", return_value=out) as paired, \
                patch("volatility.lock._benchmarks", return_value=out):
            self.assertIs(_reserved_forecasts(history), out)
            paired.return_value = out.iloc[1:]
            with self.assertRaisesRegex(ValueError, "incomplete reserved"):
                _reserved_forecasts(history)
