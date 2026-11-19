"""Per-observation misspecification scores. Larger always means less trustworthy.

null      scatter of the star's own null-fold depths, relative to white noise
noise     Mahalanobis distance of all off-transit noise statistics from the simulations
maha      Mahalanobis distance in the learned summary space
knn       distance to the k-th nearest simulated summary
ppc       posterior predictive misfit of the folded curve (explicit white-noise chi-square)
mmd       MMD between standardised null-fold residuals and a unit normal

null, noise and mmd look only at off-transit data, so they cannot be confused by an
unusual planet. maha, knn and ppc look at the transit itself.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import torch

from exosbi.inference import likelihood as L


def mahalanobis_fit(x: np.ndarray):
    mu = x.mean(0)
    c = np.cov(x.T) + 1e-4 * np.eye(x.shape[1]) * x.var(0).mean()
    return mu, np.linalg.inv(c)


def mahalanobis(x: np.ndarray, fit) -> np.ndarray:
    mu, inv = fit
    d = x - mu
    return np.sqrt(np.einsum("ni,ij,nj->n", d, inv, d))


def knn_distance(x: np.ndarray, ref: np.ndarray, k: int = 10, device=None) -> np.ndarray:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sd = ref.std(0) + 1e-6
    r = torch.as_tensor(ref / sd, dtype=torch.float32, device=device)
    out = [
        torch.cdist(torch.as_tensor(q / sd, dtype=torch.float32, device=device), r)
        .topk(k, largest=False)
        .values[:, -1]
        .cpu()
        .numpy()
        for q in np.array_split(x, max(len(x) // 512, 1))
    ]
    return np.concatenate(out)


@jax.jit
@partial(jax.vmap, in_axes=(0, 0))
def _chi2(u, obs):
    return jax.vmap(lambda v: -2 * L.log_like(v, obs))(u).mean()


def ppc_chi2(samples: np.ndarray, obs: L.Obs, n_draws: int = 64, batch: int = 256) -> np.ndarray:
    """Average chi-square of the folded curve over posterior draws, per observation."""
    u = samples[:, :n_draws]
    return np.concatenate(
        [
            np.asarray(_chi2(u[i : i + batch], jax.tree.map(lambda v, i=i: v[i : i + batch], obs)))
            for i in range(0, len(u), batch)
        ]
    )


@partial(jax.jit, static_argnames="bandwidth")
def mmd2_to_normal(x, bandwidth: float = 1.0):
    """Unbiased squared MMD between rows of x and a standard normal, Gaussian kernel.

    The normal side is integrated exactly instead of sampled, which removes half of the
    Monte Carlo noise. x has shape (n_obs, n_points).
    """
    h2 = bandwidth**2
    n = x.shape[1]

    def one(v):
        kxx = jnp.exp(-((v[:, None] - v[None, :]) ** 2) / (2 * h2))
        within = (kxx.sum() - n) / (n * (n - 1))
        cross = jnp.sqrt(h2 / (h2 + 1)) * jnp.exp(-(v**2) / (2 * (h2 + 1))).mean()
        return within - 2 * cross + jnp.sqrt(h2 / (h2 + 2))

    return jax.vmap(one)(x)


def auc(clean: np.ndarray, bad: np.ndarray) -> float:
    """Probability that a random misspecified case scores above a random clean one."""
    r = np.concatenate([clean, bad]).argsort().argsort() + 1
    n, m = len(clean), len(bad)
    return float((r[n:].sum() - m * (m + 1) / 2) / (n * m))
