import numpy as np

from exosbi.robust import tempered as T
from exosbi.simulators.fold import N_NULL


def test_beta_shrinkage_beats_the_raw_estimate():
    """Raw null-fold scatter from 8 values is noisy; the population model should help."""
    rng = np.random.default_rng(0)
    beta = np.sqrt(1 / rng.gamma(3.0, 1 / 3.0, size=4000))  # inverse gamma, a = b = 3
    d = beta[:, None] * rng.normal(size=(4000, N_NULL))
    rms = np.sqrt((d**2).mean(1))
    prior = T.fit_beta_prior(rms)
    assert 2.3 < prior.a < 4.0 and 2.3 < prior.b < 4.0
    raw = np.mean((np.log(rms) - np.log(beta)) ** 2)
    shrunk = np.mean((np.log(prior.estimate(rms)) - np.log(beta)) ** 2)
    assert shrunk < 0.9 * raw


def test_log_jacobian_matches_differences():
    z = np.random.default_rng(1).normal(size=(5, 6))

    def u(z):
        return 1 / (1 + np.exp(-z * T.Z_SCALE))

    num = np.log((u(z + 1e-6) - u(z - 1e-6)) / 2e-6).sum(1)
    np.testing.assert_allclose(T.log_jacobian(z), num, rtol=1e-6)
