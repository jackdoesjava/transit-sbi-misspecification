"""The diagnostics must pass an exact posterior and fail broken ones.

Toy problem with a known answer: theta ~ N(0, 1), x = theta + N(0, 0.5^2).
"""

import numpy as np
import pytest

from exosbi.diagnostics import calibration as C

S2 = 0.25
PV = 1 / (1 + 1 / S2)  # posterior variance
LEVELS = np.array([0.5, 0.8, 0.95])


def toy(n=4000, s=200, d=2, seed=0, widen=1.0, shift=0.0, ignore_data=False):
    rng = np.random.default_rng(seed)
    th = rng.normal(size=(n, d))
    x = th + np.sqrt(S2) * rng.normal(size=(n, d))
    mean, sd = PV * x / S2, np.sqrt(PV)
    if ignore_data:
        mean, sd = np.zeros_like(mean), 1.0
    samp = mean[:, None] + shift * sd + widen * sd * rng.normal(size=(n, s, d))
    return th, samp, x, rng


def test_exact_posterior_passes_everything():
    th, samp, x, rng = toy()
    cov = C.coverage_curve(th, samp, LEVELS)
    assert np.abs(cov - LEVELS[:, None]).max() < 0.025
    assert C.sbc_chi2(C.ranks(th, samp)).max() < 45  # 19 degrees of freedom
    assert C.ks_uniform(C.tarp(th, samp, x + rng.normal(size=x.shape))) < 0.03


@pytest.mark.parametrize("widen,sign", [(0.6, -1), (1.6, 1)])
def test_wrong_width_is_caught(widen, sign):
    th, samp, _, _ = toy(widen=widen)
    cov = C.coverage_curve(th, samp, LEVELS)
    assert (sign * (cov - LEVELS[:, None]) > 0.02).all()
    assert C.sbc_chi2(C.ranks(th, samp)).min() > 100


def test_bias_is_caught():
    th, samp, _, _ = toy(shift=0.7)
    assert C.sbc_chi2(C.ranks(th, samp)).min() > 100
    assert C.summarise(th, samp)["bias"].min() > 0.2


def test_prior_as_posterior_fools_sbc_but_not_tarp():
    """The classic blind spot: ignoring the data is perfectly calibrated."""
    th, samp, x, rng = toy(ignore_data=True)
    assert C.sbc_chi2(C.ranks(th, samp)).max() < 45
    assert np.abs(C.coverage_curve(th, samp, LEVELS) - LEVELS[:, None]).max() < 0.025
    blind = C.ks_uniform(C.tarp(th, samp, rng.normal(size=x.shape)))
    sees = C.ks_uniform(C.tarp(th, samp, x + 0.3 * rng.normal(size=x.shape)))
    assert blind < 0.03 and sees > 0.15


def test_sharpness_separates_honest_from_useful():
    good, useless = toy(), toy(ignore_data=True)
    assert C.summarise(*useless[:2])["width"].min() > 2 * C.summarise(*good[:2])["width"].max()


def test_star_bootstrap_is_wider_than_row_bootstrap():
    rng = np.random.default_rng(0)
    star = np.repeat(np.arange(40), 50)
    x = rng.normal(size=40)[star] + 0.1 * rng.normal(size=2000)
    lo, hi = C.bootstrap_mean(x, star)
    lo2, hi2 = C.bootstrap_mean(x, np.arange(2000))
    assert hi - lo > 3 * (hi2 - lo2)
