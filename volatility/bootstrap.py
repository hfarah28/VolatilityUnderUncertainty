"""Circular block sensitivity for overlapping paired forecast losses."""
import numpy as np

from .inference import _sample


def bootstrap(diff, block=20, draws=9999, seed=20261228):
    """Centered null resampling, basic lower bound and upper-tail Monte Carlo p."""
    x = _sample(diff)
    n = len(x)
    if type(block) is not int or not 1 <= block < n or type(draws) is not int or draws < 2:
        raise ValueError("invalid block length or draw count")
    if np.ptp(x) == 0:
        raise ValueError("constant differences")
    rng = np.random.default_rng(seed)
    z = x - x.mean()
    # Prefix sums allow a block to cross the end of the series.
    prefix = np.r_[0., np.cumsum(np.r_[z, z[:block]])]
    lengths = np.minimum(block, n - np.arange(0, n, block))
    null = np.empty(draws)
    for i in range(0, draws, 256):
        batch = null[i:i+256]
        starts = rng.integers(n, size=(len(batch), len(lengths)))
        batch[:] = (prefix[starts + lengths] - prefix[starts]).sum(axis=1) / n
    return dict(mean=x.mean(), lower95=x.mean() - np.quantile(null, .95),
                p_value=(1 + np.count_nonzero(null >= x.mean())) / (draws + 1))
