import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from exosbi.data.lightcurves import CADENCE_DAYS, N_CAD
from exosbi.inference import likelihood as L
from exosbi.simulators import fold as F
from exosbi.simulators import simulate as S
from exosbi.simulators import transit

PERIOD, T0, T_REF = 3.7, 1.1, 0.13
MASK = jr.bernoulli(jr.key(9), 0.9, (N_CAD,)).at[5000:6300].set(False)


def test_white_covariance_matches_monte_carlo():
    @jax.jit
    @jax.vmap
    def one(key):
        x = jr.normal(key, (N_CAD,))
        c_n, c_f = F.prefix_sums(x, MASK)
        # undo the (1 + base) division so the operation is exactly linear for unit noise
        return F.fold_sums(c_n, c_f * 1e-6, CADENCE_DAYS, PERIOD, T0, T_REF)[0] * 1e6

    x = np.concatenate([np.asarray(one(k)) for k in jr.split(jr.key(0), (8, 500))])
    emp = np.cov(x.T)
    cov, _ = L.white_covariance(MASK, CADENCE_DAYS, PERIOD, T0, T_REF)
    cov = np.asarray(cov)
    sd = np.sqrt(np.diag(cov))
    # correlation errors are about 1 / sqrt(4000) = 0.016
    assert np.abs((emp - cov) / np.outer(sd, sd)).max() < 0.08
    assert np.abs(np.diag(emp) / np.diag(cov) - 1).mean() < 0.03


def test_model_curve_matches_the_noiseless_pipeline():
    for u in ([0.9, 0.3, 0.5, 0.3, 0.4, 0.5], [0.5, 0.75, 0.6, 0.7, 0.2, 0.8]):
        u = jnp.array(u)
        p = S.to_physical(u)
        t_ref = float(transit.duration(p["k"], p["b"], p["rho"], PERIOD)) * 1.05
        flux = S.inject(jnp.zeros(N_CAD), u, PERIOD, t_ref, T0)
        fd = F.fold(flux, jnp.ones(N_CAD, bool), CADENCE_DAYS, PERIOD, T0, t_ref)
        m = np.asarray(L.model_curve(u, PERIOD, t_ref))
        depth = -m.min()
        # a bin holds a handful of cadences, so ingress bins differ by sampling alone
        assert np.sqrt(np.mean((np.asarray(fd.flux) - m) ** 2)) < 0.03 * depth


def test_likelihood_prefers_the_truth():
    u = jnp.array([0.9, 0.3, 0.5, 0.3, 0.4, 0.5])
    p = S.to_physical(u)
    t_ref = float(transit.duration(p["k"], p["b"], p["rho"], PERIOD))
    sigma = 1e-3
    noise = sigma * jr.normal(jr.key(1), (N_CAD,))
    fd = F.fold(S.inject(noise, u, PERIOD, t_ref, T0), MASK, CADENCE_DAYS, PERIOD, T0, t_ref)
    obs = L.make_obs(fd.flux, fd.sigma, MASK, PERIOD, t_ref, T0)
    best = float(L.log_like(u, obs))
    # chi-square of the truth is about the number of bins
    assert 50 < -2 * best < 150
    for j, step in ((0, 0.05), (1, 0.3), (5, 0.2)):
        assert float(L.log_like(u.at[j].add(step), obs)) < best - 10
    # beta scales the log likelihood by 1 / beta^2: a generalised Bayes learning rate
    assert np.isclose(float(L.log_like(u, obs, 2.0)), best / 4)
