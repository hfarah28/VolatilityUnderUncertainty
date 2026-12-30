"""Validate local French archives against a recorded research vintage.

No actual return values or model outcomes are written to the manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import align_returns, read_daily_archive


def validate_archives(directory: str | Path) -> dict:
    """Parse both archives and check exact daily alignment over 1988–2025."""
    directory = Path(directory)
    f, fm = read_daily_archive(directory / "factors.zip", "factors")
    i, im = read_daily_archive(directory / "industries.zip", "industries")
    data = align_returns(f.loc["1988":"2025"], i.loc["1988":"2025"])
    return {
        "archives": {"factors": fm, "industries": im},
        "aligned_period": {
            "start": str(data.index[0].date()),
            "end": str(data.index[-1].date()),
            "rows": len(data),
            "requested_years": [1988, 2025],
        },
    }


def verify_vintage(observed: dict, expected: dict) -> None:
    """Require the recorded archives, metadata and aligned span, not a newer vintage."""
    for kind in ("factors", "industries"):
        a = observed["archives"][kind]
        b = expected["archives"][kind]
        if a["sha256"] != b["sha256"]:
            raise ValueError(f"{kind} archive SHA-256 differs from recorded vintage")
        if a != b:
            raise ValueError(f"{kind} archive metadata differs from recorded vintage")
    if observed["aligned_period"] != expected["aligned_period"]:
        raise ValueError("aligned period differs from recorded vintage")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--expected", type=Path, default=Path("docs/data-vintage.json"))
    args = parser.parse_args()
    manifest = validate_archives(args.directory)
    verify_vintage(manifest, json.loads(args.expected.read_text()))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
