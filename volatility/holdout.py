"""Run the locked retrospective evaluation from the repository root."""
import hashlib
import json
from pathlib import Path

from .data import align_returns, read_daily_archive
from .lock import verify, _reserved_forecasts
from .validation import report
from .vintage import verify_vintage

LOCK = "0ad6573da01ae5daf696f6a46663ccb2279cae6f"
PINS = {
    "docs/analysis-lock.json": "4d1a118b064c1082901940c5d0a498bf5a61f8582fe658c69ee3e1e4872aa727",
    "docs/data-vintage.json": "8c25f12477f6db388c1046659ce525b8103c8ca395f2a9175c3d1ecd772052c4",
}


def inputs():
    for name, digest in PINS.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"manifest differs from {LOCK}: {name}")
    verify()
    expected = json.loads(Path("docs/data-vintage.json").read_text())
    frames, metadata = [], {}
    for kind in ("factors", "industries"):
        frame, metadata[kind] = read_daily_archive(f"data/{kind}.zip", kind)
        frames.append(frame.loc["1988":"2025"])
    data = align_returns(*frames)
    period = dict(start=str(data.index[0].date()), end=str(data.index[-1].date()),
                  rows=len(data), requested_years=[1988, 2025])
    verify_vintage(dict(archives=metadata, aligned_period=period), expected)
    return data


def evaluate():
    out = _reserved_forecasts(inputs())
    if out.target_end.max().year > 2025:
        raise ValueError("target outside reserved window")
    results = report(out)
    primary = results["baseline_minus_candidate_qlike"]["extended"]["hac"]
    results.update(lock_commit=LOCK, primary_improvement=bool(primary["lower95"] > 0))
    return results


def main():
    destination = Path("docs/holdout.json")
    if destination.exists():
        raise FileExistsError("Reserved results already exist. Read docs/holdout.json.")
    payload = json.dumps(evaluate(), indent=2, allow_nan=False)
    with destination.open("x") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    main()
