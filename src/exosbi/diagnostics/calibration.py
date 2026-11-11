"""Is a posterior honest? Coverage, SBC ranks, TARP, accuracy and sharpness.

Shapes: truth (n, d), samples (n, s, d). Everything is per-observation first and
averaged last, so results can be split by signal-to-noise and bootstrapped by star.
"""

import numpy as np


def ranks(truth, samples, seed: int = 0):
    """Randomised SBC rank of the truth among the samples, in [0, 1]. Shape (n, d).

    A raw rank takes s + 1 integer values, which do not divide evenly into histogram
    bins: an exact posterior then fails the test. Adding a uniform fixes this.
    """
    count = (samples < truth[:, None, :]).sum(1)
    u = np.random.default_rng(seed).random(count.shape)
    return (count + u) / (samples.shape[1] + 1)


def central_coverage(truth, samples, levels):
    """Is the truth inside the central interval? Boolean array (n, levels, d)."""
    r = ranks(truth, samples)[:, None, :]
    half = np.asarray(levels)[None, :, None] / 2
    return np.abs(r - 0.5) <= half


def coverage_curve(truth, samples, levels):
    return central_coverage(truth, samples, levels).mean(0)


def sbc_chi2(r, n_bins: int = 20):
    """Chi-square statistic of rank uniformity per parameter (expected value n_bins - 1)."""
    out = []
    for j in range(r.shape[1]):
        c, _ = np.histogram(r[:, j], bins=n_bins, range=(0, 1))
        e = len(r) / n_bins
        out.append(((c - e) ** 2 / e).sum())
    return np.array(out)


def tarp(truth, samples, references):
    """TARP credibility of the truth (Lemos et al. 2023), one value in [0, 1] per observation.

    For each observation, the fraction of posterior samples closer to the reference point
    than the truth is. Uniform if and only if the posterior is right, provided references
    are allowed to depend on the data.
    """
    d_true = np.linalg.norm(truth - references, axis=-1)
    d_samp = np.linalg.norm(samples - references[:, None, :], axis=-1)
    count = (d_samp < d_true[:, None]).sum(1)
    u = np.random.default_rng(0).random(count.shape)
    return (count + u) / (samples.shape[1] + 1)


def tarp_references(summary, d, rng):
    """Data-dependent reference points in [0, 1]^d.

    Random directions alone would be blind to a network that returns the prior. Mixing
    in a data summary (here: ranks of a few scalar summaries) removes that blind spot.
    """
    n = len(summary)
    u = rng.random((n, d))
    for j in range(min(d, summary.shape[1])):
        order = summary[:, j].argsort().argsort() / max(n - 1, 1)
        u[:, j] = 0.5 * u[:, j] + 0.5 * order
    return u


def ks_uniform(x):
    """Kolmogorov-Smirnov distance from uniform on [0, 1]."""
    x = np.sort(np.asarray(x))
    n = len(x)
    return max((np.arange(1, n + 1) / n - x).max(), (x - np.arange(n) / n).max())


def summarise(truth, samples, level: float = 0.95):
    """Per-parameter accuracy, sharpness and failure rate."""
    mean, sd = samples.mean(1), samples.std(1)
    err = mean - truth
    miss = ~central_coverage(truth, samples, [level])[:, 0, :]
    return {
        "bias": err.mean(0),
        "rmse": np.sqrt((err**2).mean(0)),
        "width": sd.mean(0),
        "zrms": np.sqrt(((err / np.maximum(sd, 1e-12)) ** 2).mean(0)),
        "failure": miss.mean(0),
    }


def bootstrap_mean(x, groups, n_boot: int = 500, seed: int = 0, q=(0.025, 0.975)):
    """Interval for a mean when rows from the same star are not independent.

    Resamples stars, not rows. With real noise the same light curve is used many times,
    so a row-level bootstrap would give intervals that are far too tight.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    uniq, inv = np.unique(groups, return_inverse=True)
    tot = np.zeros((len(uniq), *x.shape[1:]))
    np.add.at(tot, inv, x)
    cnt = np.bincount(inv).astype(float)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(len(uniq), size=len(uniq))
        reps.append(tot[pick].sum(0) / cnt[pick].sum())
    return np.quantile(np.stack(reps), q, axis=0)
