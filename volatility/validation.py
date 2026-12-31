"""Reproduce aggregate validation results without forecasting reserved years."""
import json
from pathlib import Path

from .bootstrap import bootstrap
from .data import align_returns, read_daily_archive
from .inference import hac
from .metrics import ALL_MODELS, loss_differential, paired_losses, summarize
from .vintage import validate_archives, verify_vintage
from .walk import walk_all


def report(out):
    """Compute paired inference on the full ordered calendar only."""
    if not ((out.last_label <= out.refit) & (out.refit <= out.index)
            & (out.index < out.target_end)).all():
        raise ValueError("invalid forecast chronology")
    losses = paired_losses(out, ALL_MODELS)
    comparisons = {}
    for model in ("extended", "regime_extended"):
        diff = loss_differential(losses, "baseline", model)
        comparisons[model] = dict(hac=hac(diff), bootstrap=bootstrap(diff))
    return dict(first=str(out.index.min().date()), last=str(out.index.max().date()),
                refits=out.refit.nunique(), scores=summarize(out, ALL_MODELS).to_dict("index"),
                by_regime={str(high): summarize(group, ALL_MODELS).to_dict("index")
                           for high, group in out.groupby("high_regime")},
                baseline_minus_candidate_qlike=comparisons)


def main():
    expected = json.loads(Path("docs/data-vintage.json").read_text())
    verify_vintage(validate_archives("data"), expected)
    f, i = [read_daily_archive(f"data/{k}.zip", k)[0].loc["1988":"2015"]
            for k in ("factors", "industries")]
    data = align_returns(f, i)
    out = walk_all(data, "2005-01-01", "2015-12-31")
    if not out.index.equals(data.loc["2005":"2015"].index[:-5]) or out.refit.nunique() != 132:
        raise ValueError("incomplete validation calendar")
    print(json.dumps(report(out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
