"""NUTS on the explicit folded-curve likelihood: slow, but it needs no training."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from numpyro.infer import MCMC, NUTS

from exosbi.inference import likelihood as L


def _potential(z, obs: L.Obs, beta):
    u = jax.nn.sigmoid(z)
    # uniform prior on u, so the only extra term is the Jacobian of the sigmoid
    jac = (jax.nn.log_sigmoid(z) + jax.nn.log_sigmoid(-z)).sum()
    lp = L.log_like(u, obs, beta) + L.log_prior_cut(u, obs) + jac
    return -jnp.where(jnp.isfinite(lp), lp, -1e10)


@jax.jit
def _starts(key, obs: L.Obs, beta):
    u = jr.uniform(key, (8192, 6))
    lp = jax.vmap(lambda v: L.log_post(v, obs, beta))(u)
    top = jax.lax.top_k(lp, 4)[1]
    u = u[top]

    # a short annealed random walk, so chains start near the bulk rather than at a corner
    def step(state, k):
        u, lp, scale = state
        k1, k2 = jr.split(k)
        prop = jnp.clip(u + scale * jr.normal(k1, u.shape), 1e-4, 1 - 1e-4)
        lpp = jax.vmap(lambda v: L.log_post(v, obs, beta))(prop)
        acc = jnp.log(jr.uniform(k2, lp.shape)) < lpp - lp
        return (jnp.where(acc[:, None], prop, u), jnp.where(acc, lpp, lp), scale * 0.997), None

    (u, _, _), _ = jax.lax.scan(step, (u, lp[top], 0.1), jr.split(key, 1000))
    return u


def run_nuts(obs: L.Obs, beta=1.0, seed=0, warmup=800, samples=800):
    """(chains * samples, 6) draws in the unit cube, plus max r-hat and divergences."""
    key = jr.key(seed)
    z0 = jax.scipy.special.logit(_starts(key, obs, beta))
    mcmc = MCMC(
        NUTS(
            potential_fn=lambda z: _potential(z, obs, beta), target_accept_prob=0.9, dense_mass=True
        ),
        num_warmup=warmup,
        num_samples=samples,
        num_chains=4,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(key, init_params=z0, extra_fields=("diverging",))
    z = np.asarray(mcmc.get_samples(group_by_chain=True))
    w = z.var(axis=1, ddof=1).mean(0)
    b = z.mean(axis=1).var(axis=0, ddof=1)
    rhat = np.sqrt((w * (samples - 1) / samples + b) / w)
    u = 1 / (1 + np.exp(-z.reshape(-1, 6)))
    return u, float(rhat.max()), int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
