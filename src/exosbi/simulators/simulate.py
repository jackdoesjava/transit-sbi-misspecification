"""Prior, selection and the batched forward simulator.

Parameters live on the unit cube, u in [0, 1]^6:

    k    planet-to-star radius ratio, log-uniform
    b    impact parameter, uniform in [0, 1 + k] (grazing transits included)
    rho  stellar density in solar units, log-uniform
    q1, q2  Kipping limb darkening, uniform
    tau  ephemeris error in units of the reference duration, uniform

Period, reference duration and noise level are context: known inputs, not inferred.
The prior is truncated to transits someone would have found (signal-to-noise cut,
at least two transits). The cut only uses parameters and context, never the noisy
data, so it is a legitimate part of the prior and every method uses the same one.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from exosbi.data.lightcurves import CADENCE_DAYS, N_CAD
from exosbi.noise import models
from exosbi.simulators import transit
from exosbi.simulators.fold import WINDOW, fold, network_inputs

NAMES = ("log10k", "bfrac", "log10rho", "q1", "q2", "tau")
LO = np.array([-2.0, 0.0, -1.0, 0.0, 0.0, -0.1])
HI = np.array([-0.8, 1.0, 1.3, 1.0, 1.0, 0.1])
P_LO, P_HI = 0.8, 13.0
T_LO, T_HI = 0.7 / 24, 12.0 / 24
SNR_LO, SNR_HI = 7.0, 200.0
T_REF_SCATTER = 0.10  # lognormal error of the catalogue duration


def to_physical(u):
    """Unit cube to a dict of physical parameters (works on the last axis)."""
    v = LO + (HI - LO) * u
    k = 10.0 ** v[..., 0]
    return {
        "k": k,
        "b": v[..., 1] * (1 + k),
        "rho": 10.0 ** v[..., 2],
        "q1": v[..., 3],
        "q2": v[..., 4],
        "tau": v[..., 5],
    }


def expected_snr(u, period, sigma, n_good):
    """White-noise signal-to-noise of the folded transit."""
    p = to_physical(u)
    t14 = transit.duration(p["k"], p["b"], p["rho"], period)
    depth = transit.mid_transit_depth(p["k"], p["b"], p["q1"], p["q2"])
    n_in = n_good * t14 / period
    return depth / sigma * jnp.sqrt(jnp.maximum(n_in, 1e-9)), t14


@jax.jit
@partial(jax.vmap, in_axes=(0, 0, 0, 0))
def _propose(key, sigma, n_good, _):
    k = jr.split(key, 3)
    u = jr.uniform(k[0], (6,))
    period = jnp.exp(jr.uniform(k[1], minval=jnp.log(P_LO), maxval=jnp.log(P_HI)))
    snr, t14 = expected_snr(u, period, sigma, n_good)
    t_ref = t14 * jnp.exp(T_REF_SCATTER * jr.normal(k[2]))
    longest = jnp.maximum(t14, t_ref)
    ok = (
        (t14 > T_LO)
        & (t14 < T_HI)
        & (longest < period / 6)
        & (transit.a_over_rstar(to_physical(u)["rho"], period) > 2.0)
        & (snr > SNR_LO)
        & (snr < SNR_HI)
    )
    return u, period, t_ref, snr, ok


class Design(NamedTuple):
    """Everything about a simulated transit except its noise."""

    u: np.ndarray
    period: np.ndarray
    t_ref: np.ndarray
    t0: np.ndarray
    sigma: np.ndarray
    snr: np.ndarray
    star: np.ndarray  # row in the noise bank that supplies sigma, gaps (and real noise)


def draw_design(seed: int, n: int, bank_sigma, bank_ngood, batch: int = 8192) -> Design:
    """Rejection-sample n prior draws. Stars are drawn uniformly from the bank.

    Rejection is per star: a star is fixed first and theta is redrawn until accepted,
    so noisy stars are not silently dropped from the sample.
    """
    rng = np.random.default_rng(seed)
    key = jr.key(seed)
    star = rng.integers(len(bank_sigma), size=n)
    out = {k: np.zeros((n, 6) if k == "u" else n) for k in ("u", "period", "t_ref", "snr")}
    todo = np.arange(n)
    for _ in range(5000):
        key, sub = jr.split(key)
        take = np.resize(todo, batch)
        s = star[take]
        u, per, t_ref, snr, ok = jax.device_get(
            _propose(jr.split(sub, batch), bank_sigma[s], bank_ngood[s].astype(float), s)
        )
        hit = np.flatnonzero(ok)
        where, first = np.unique(take[hit], return_index=True)
        rows = hit[first]
        for name, val in (("u", u), ("period", per), ("t_ref", t_ref), ("snr", snr)):
            out[name][where] = val[rows]
        todo = np.setdiff1d(todo, where, assume_unique=True)
        if todo.size == 0:
            break
    else:
        raise RuntimeError(f"{todo.size} stars never produced a detectable transit")
    t0 = rng.uniform(0, out["period"])
    return Design(out["u"], out["period"], out["t_ref"], t0, bank_sigma[star], out["snr"], star)


def inject(noise, u, period, t_ref, t0, dt=CADENCE_DAYS):
    """Multiply a transit into a light curve given as flux minus one.

    t0 is the catalogue epoch; the true one is shifted by tau reference durations.
    """
    p = to_physical(u)
    half = (WINDOW + 0.2) * t_ref
    tpl = transit.make_template(half, p["k"], p["b"], p["rho"], p["q1"], p["q2"], period)
    t = jnp.arange(N_CAD) * dt - (t0 + p["tau"] * t_ref)
    t = t - period * jnp.round(t / period)
    tr = transit.read_template(tpl, half, t)
    return (1 + noise) * (1 + tr) - 1


def observe(flux, mask, period, t_ref, t0, dt=CADENCE_DAYS):
    """Light curve to network inputs: the one path shared by simulations and real stars."""
    return network_inputs(fold(flux, mask, dt, period, t0, t_ref), period, t_ref)


def _one(noise_fn, key, u, period, t_ref, t0, sigma, mask):
    noise = noise_fn(key, sigma)
    return observe(inject(noise, u, period, t_ref, t0), mask, period, t_ref, t0)


_SIM = {
    name: jax.jit(jax.vmap(partial(_one, fn), in_axes=0)) for name, fn in models.SYNTHETIC.items()
}


@jax.jit
@partial(jax.vmap, in_axes=0)
def _real(noise, u, period, t_ref, t0, mask):
    return observe(inject(noise, u, period, t_ref, t0), mask, period, t_ref, t0)


class Sims(NamedTuple):
    curve: np.ndarray  # (n, 2, N_BINS)
    ctx: np.ndarray  # (n, 6)
    noise: np.ndarray  # (n, 6)


def simulate(design: Design, noise: str, seed: int, bank_flux, bank_mask, batch: int = 256) -> Sims:
    """Run the simulator. noise is a synthetic model name, or "real" for bank light curves."""
    n = len(design.u)
    keys = jr.split(jr.key(seed), n)
    parts: list[tuple] = []
    for i in range(0, n, batch):
        j = slice(i, min(i + batch, n))
        d = [np.asarray(v[j]) for v in design]
        u, period, t_ref, t0, sigma, _, star = d
        mask = bank_mask[star]
        if noise == "real":
            res = _real(bank_flux[star], u, period, t_ref, t0, mask)
        else:
            res = _SIM[noise](keys[j], u, period, t_ref, t0, sigma, mask)
        parts.append(jax.device_get(res))
    return Sims(*(np.concatenate([p[m] for p in parts]).astype(np.float32) for m in range(3)))
