"""Generalised Bayes with a learning rate measured on the star itself.

The target is the explicit white-noise likelihood raised to the power 1 / beta^2, with
beta read off the star's own null folds (off-transit epochs, where the true depth is
zero). Sampling stays fast because a neural posterior provides the proposal and the
explicit likelihood only supplies importance weights.

Tempering widens a posterior. It does not move it, so it cannot repair bias.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import gammaln

from exosbi.data.bank import Bank
from exosbi.inference import likelihood as L
from exosbi.inference.npe import NPE, Z_SCALE, u_to_z
from exosbi.simulators import simulate as S
from exosbi.simulators.fold import N_NULL


class ShrunkBeta(NamedTuple):
    """Inverse-gamma population model for beta^2, fitted by marginal likelihood."""

    a: float
    b: float

    def estimate(self, null_rms: np.ndarray) -> np.ndarray:
        """Posterior mean of beta^2 given the rms of N_NULL null depths, as beta."""
        s = N_NULL * null_rms**2
        return np.sqrt((self.b + s / 2) / (self.a + N_NULL / 2 - 1))


def fit_beta_prior(null_rms: np.ndarray) -> ShrunkBeta:
    """Null depths are N(0, beta^2) and beta^2 is inverse gamma; integrate beta out."""
    s = N_NULL * null_rms**2

    def nll(v):
        a, b = np.exp(v)
        h = a + N_NULL / 2
        return -np.mean(gammaln(h) - gammaln(a) + a * np.log(b) - h * np.log(b + s / 2))

    r = minimize(nll, [0.5, 0.5], method="Nelder-Mead")
    return ShrunkBeta(*np.exp(r.x))


@jax.jit
@partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, 0))
def _obs(flux, sigma, mask, period, t_ref, t0):
    return L.make_obs(flux, sigma, mask, period, t_ref, t0)


@jax.jit
@partial(jax.vmap, in_axes=(0, 0, 0))
def _log_like(u, obs, beta):
    return jax.vmap(lambda v: L.log_like(v, obs, beta) + L.log_prior_cut(v, obs))(u)


def rebuild_obs(d: S.Design, s: S.Sims, bank: Bank) -> L.Obs:
    """Undo the depth normalisation of the network inputs to get the folded curves back."""
    depth = 10.0 ** np.asarray(s.ctx)[:, 0]
    flux = np.asarray(s.curve)[:, 0] * depth[:, None]
    sigma = 10.0 ** np.asarray(s.ctx)[:, 2]
    return _obs(flux, sigma, bank.mask[d.star], d.period, d.t_ref, d.t0)


@torch.no_grad()
def propose(npe: NPE, s: S.Sims, k: int, seed: int, inflate: float = 1.3, max_draws: int = 65536):
    """Samples and log densities from the network, slightly widened in latent space.

    A few percent of heavier-tailed draws protect the weights when the network is too
    narrow. The density returned is that of the actual mixture, so weights stay exact.
    """
    npe._mode(False)
    torch.manual_seed(seed)
    zs, lqs = [], []
    batch = max(max_draws // k, 1)
    for i in range(0, len(s.curve), batch):
        xs = npe._tensors(S.Sims(*(v[i : i + batch] for v in s)))
        flow = npe.flow(npe.encoder(*xs))
        z = flow.sample((k,))
        zs.append(z.transpose(0, 1).cpu())
        lqs.append(flow.log_prob(z).T.cpu())
    z, lq = torch.cat(zs), torch.cat(lqs)
    # Gaussian tail component matched to the flow samples, inflated
    n_tail = k // 5
    mu = z.mean(1, keepdim=True)
    c = z - mu
    cov = c.transpose(1, 2) @ c / (k - 1) + 1e-6 * torch.eye(6)
    tri = torch.linalg.cholesky(cov) * inflate
    z[:, :n_tail] = mu + (tri @ torch.randn(len(z), 6, n_tail)).transpose(1, 2)
    lq_flow = torch.empty(len(z), k)
    for i in range(0, len(s.curve), batch):
        xs = npe._tensors(S.Sims(*(v[i : i + batch] for v in s)))
        flow = npe.flow(npe.encoder(*xs))
        lq_flow[i : i + batch] = flow.log_prob(
            z[i : i + batch].transpose(0, 1).to(npe.device)
        ).T.cpu()
    g = torch.distributions.MultivariateNormal(mu, scale_tril=tri[:, None])
    lq_g = g.log_prob(z)
    w = n_tail / k
    lq = torch.logaddexp(lq_flow + np.log1p(-w), lq_g + np.log(w))
    return z.numpy().astype(float), lq.numpy().astype(float)


def log_jacobian(z):
    """log |du/dz| for u = sigmoid(Z_SCALE z)."""
    y = z * Z_SCALE
    return (np.log(Z_SCALE) - np.logaddexp(0, y) - np.logaddexp(0, -y)).sum(-1)


def tempered_samples(
    npe: NPE, d: S.Design, s: S.Sims, bank: Bank, beta: np.ndarray, n: int, k: int = 2048,
    seed: int = 0, batch: int = 128,
):  # fmt: skip
    """(n_obs, n, 6) samples of the tempered posterior, plus the effective sample size."""
    z, lq = propose(npe, s, k, seed)
    u = 1 / (1 + np.exp(-z * Z_SCALE))
    obs = rebuild_obs(d, s, bank)
    lp = np.concatenate(
        [
            np.asarray(
                _log_like(
                    u[i : i + batch],
                    jax.tree.map(lambda v, i=i: v[i : i + batch], obs),
                    jnp.asarray(beta[i : i + batch]),
                )
            )
            for i in range(0, len(u), batch)
        ]
    )
    lw = lp + log_jacobian(z) - lq
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    m = lw.max(1, keepdims=True)
    w = np.exp(lw - np.where(np.isfinite(m), m, 0.0))
    tot = w.sum(1, keepdims=True)
    w = np.where(tot > 0, w / np.maximum(tot, 1e-300), 1.0 / k)
    ess = 1 / (w**2).sum(1)
    # systematic resampling: fewer duplicates than multinomial
    rng = np.random.default_rng(seed)
    c = np.cumsum(w, 1)
    pos = (np.arange(n)[None, :] + rng.random((len(w), 1))) / n
    idx = np.stack([np.searchsorted(c[i], pos[i]) for i in range(len(w))]).clip(0, k - 1)
    out = np.take_along_axis(u, idx[..., None], 1)
    return out, ess


__all__ = ["ShrunkBeta", "fit_beta_prior", "rebuild_obs", "tempered_samples", "u_to_z"]
