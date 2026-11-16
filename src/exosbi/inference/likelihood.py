"""Explicit likelihood for the folded curve: the slow, principled reference.

Under white noise the whole pipeline is linear in the data, so the folded curve is
Gaussian with a covariance known in closed form. Each transit contributes the binned
noise minus a straight line fitted to its own out-of-transit bins.

With white noise as the truth this is the exact likelihood (up to 1 + flux ~ 1), which
makes it the gold standard for the well-specified cell of the grid. Multiplying the
covariance by beta^2 gives the astronomers' red-noise correction, which is the same
thing as a generalised Bayes posterior with learning rate 1 / beta^2.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from exosbi.data.lightcurves import CADENCE_DAYS, N_CAD
from exosbi.simulators import simulate as S
from exosbi.simulators import transit
from exosbi.simulators.fold import (
    N_BINS,
    WINDOW,
    _oot,
    _x,
    bin_indices,
    line_fit_terms,
    prefix_sums,
)


class Obs(NamedTuple):
    flux: jax.Array  # folded curve
    chol: jax.Array  # Cholesky factor of its white-noise covariance, unit sigma
    sigma: jax.Array
    n_good: jax.Array
    period: jax.Array
    t_ref: jax.Array


def white_covariance(mask, dt, period, t0, t_ref):
    """Covariance of the folded curve for unit white noise, and the bin counts."""
    c_n, _ = prefix_sums(jnp.zeros(N_CAD), mask)
    idx = bin_indices(dt, period, t0, t_ref)
    n = jnp.diff(c_n[idx], axis=1)
    sw, sx, sxx, det, ok = line_fit_terms(n, dt, t_ref)
    n = n * ok[:, None]
    # q[g, h]: covariance of the fitted line between bins g and h
    cross = -(_x[:, None] + _x[None, :])
    xx = _x[:, None] * _x[None, :]
    q = sxx[:, None, None] + cross * sx[:, None, None] + xx * sw[:, None, None]
    q = q / det[:, None, None]
    o = _oot.astype(float)
    sign = o[:, None] + o[None, :] - 1.0
    cov = jnp.diag(n.sum(0)) - jnp.einsum("jg,jh,jgh->gh", n, n, q) * sign
    total = jnp.maximum(n.sum(0), 1e-9)
    return cov / total[:, None] / total[None, :], n.sum(0)


def make_obs(flux_folded, sigma, mask, period, t_ref, t0, dt=CADENCE_DAYS) -> Obs:
    cov, count = white_covariance(mask, dt, period, t0, t_ref)
    empty = count < 0.5
    cov = jnp.where(empty[:, None] | empty[None, :], 0.0, cov)
    # an empty bin carries no information: give it a huge variance
    cov = cov + jnp.diag(jnp.where(empty, 1e6, 0.0))
    # out-of-transit residuals are constrained by the fit, so the matrix is nearly singular
    jitter = 1e-6 * jnp.median(jnp.diag(cov))
    chol = jnp.linalg.cholesky(cov + jitter * jnp.eye(N_BINS))
    return Obs(flux_folded, chol, sigma, mask.sum(), period, t_ref)


N_SUB = 3


def model_curve(u, period, t_ref):
    """Folded noiseless transit: bin- and exposure-averaged, baseline line removed."""
    p = S.to_physical(u)
    width = 2 * WINDOW / N_BINS * t_ref
    total = jnp.sqrt(width**2 + transit.EXPOSURE_DAYS**2)  # bin and exposure boxes, combined
    off = ((jnp.arange(N_SUB) + 0.5) / N_SUB - 0.5) * total
    t = _x[:, None] * WINDOW * t_ref - p["tau"] * t_ref + off[None, :]
    f = transit.transit_flux(jnp.abs(t).ravel(), p["k"], p["b"], p["rho"], p["q1"], p["q2"], period)
    f = f.reshape(N_BINS, N_SUB).mean(1)
    o = _oot.astype(float)
    a = (f * o).sum() / o.sum()
    c = (f * o * _x).sum() / (o * _x**2).sum()
    return f - a - c * _x


def log_prior_cut(u, obs: Obs):
    """0 inside the truncated prior, -inf outside; plus the t_ref density given theta."""
    snr, t14 = S.expected_snr(u, obs.period, obs.sigma, obs.n_good)
    ok = (
        (t14 > S.T_LO) & (t14 < S.T_HI) & (t14 < obs.period / 6)
        & (transit.a_over_rstar(S.to_physical(u)["rho"], obs.period) > 2.0)
        & (snr > S.SNR_LO) & (snr < S.SNR_HI)
    )  # fmt: skip
    resid = jnp.log(obs.t_ref / jnp.maximum(t14, 1e-6)) / S.T_REF_SCATTER
    return jnp.where(ok, -0.5 * resid**2, -jnp.inf)


def log_like(u, obs: Obs, beta=1.0):
    r = obs.flux - model_curve(u, obs.period, obs.t_ref)
    z = jax.scipy.linalg.solve_triangular(obs.chol, r, lower=True) / (obs.sigma * beta)
    return -0.5 * (z**2).sum()


def log_post(u, obs: Obs, beta=1.0):
    return log_like(u, obs, beta) + log_prior_cut(u, obs)
