"""Noise models: each one is a different claim about what stars and instruments do.

Every model is a function (key, sigma) -> noise array of length N_CAD, where sigma
is the white scatter of one 2-minute cadence. Amplitudes of the non-white parts are
expressed relative to sigma, so all models share the same white floor.

The stationary Gaussian parts are drawn from their power spectrum with one FFT. The
draw is on a ring twice the length of the sector and half is thrown away, so
wrap-around correlation is negligible except for very long rotation periods.
"""

from collections.abc import Callable

import jax.numpy as jnp
import jax.random as jr

from exosbi.data.lightcurves import CADENCE_DAYS, N_CAD

N_FFT = 2 * N_CAD
FREQ = jnp.fft.rfftfreq(N_FFT, CADENCE_DAYS)  # cycles per day
DF = 1.0 / (N_FFT * CADENCE_DAYS)
TIME = jnp.arange(N_CAD) * CADENCE_DAYS


def _log_uniform(key, lo, hi):
    return jnp.exp(jr.uniform(key, minval=jnp.log(lo), maxval=jnp.log(hi)))


def spectral_draw(key, psd):
    """Stationary Gaussian process with one-sided power spectrum psd(FREQ)."""
    k1, k2 = jr.split(key)
    re = jr.normal(k1, FREQ.shape, jnp.float32)
    im = jr.normal(k2, FREQ.shape, jnp.float32)
    # irfft counts every positive frequency twice, so half the amplitude goes in
    amp = (jnp.sqrt(psd * DF) / 2).astype(jnp.float32)
    spec = (amp * (re + 1j * im)).at[0].set(0.0)
    return (jnp.fft.irfft(spec, N_FFT) * N_FFT)[:N_CAD]


def unit_psd(shape):
    """Scale a spectral shape so that the process has unit variance."""
    shape = shape.at[0].set(0.0)
    return shape / (shape.sum() * DF)


def sho_shape(freq, f0, q):
    """Stochastically driven damped harmonic oscillator (Foreman-Mackey et al. 2017)."""
    x2 = (freq / f0) ** 2
    return 1.0 / ((x2 - 1) ** 2 + x2 / q**2)


def white(key, sigma):
    return sigma * jr.normal(key, (N_CAD,), jnp.float32)


def granulation(key, sigma):
    """White + granulation (low-Q oscillator) + rotational modulation (high-Q)."""
    k = jr.split(key, 8)
    f0 = 1.0 / (2 * jnp.pi * _log_uniform(k[0], 0.25 / 24, 4.0 / 24))
    a_gran = sigma * _log_uniform(k[1], 0.05, 1.0)
    f_rot = 1.0 / _log_uniform(k[2], 1.0, 15.0)
    q_rot = _log_uniform(k[3], 2.0, 20.0)
    a_rot = sigma * _log_uniform(k[4], 0.1, 10.0)
    psd = a_gran**2 * unit_psd(sho_shape(FREQ, f0, 1 / jnp.sqrt(2.0)))
    psd = psd + a_rot**2 * unit_psd(
        sho_shape(FREQ, f_rot, q_rot) + 0.3 * sho_shape(FREQ, 2 * f_rot, q_rot)
    )
    return white(k[5], sigma) + spectral_draw(k[6], psd)


def systematics(key, sigma):
    """White + power-law red noise + momentum-dump jumps + scattered-light ramps."""
    k = jr.split(key, 12)
    alpha = jr.uniform(k[0], minval=1.0, maxval=2.0)
    a_red = sigma * _log_uniform(k[1], 0.05, 1.0)
    # flat below 1/day so that the amplitude is set by the hours that matter for a transit
    psd = a_red**2 * unit_psd(1.0 / (1.0 + FREQ**2) ** (alpha / 2))
    out = white(k[2], sigma) + spectral_draw(k[3], psd)

    gap = jr.uniform(k[4], minval=2.5, maxval=6.5)
    start = jr.uniform(k[5], minval=0.0, maxval=gap)
    dumps = start + gap * jnp.arange(12)
    amp = sigma * 3.0 * jr.normal(k[6], (12,))
    tau = _log_uniform(k[7], 0.05, 0.5)
    since = TIME[None, :] - dumps[:, None]
    ramps = jnp.where(since >= 0, jnp.exp(-jnp.clip(since, 0.0) / tau), 0.0)
    out = out + (amp[:, None] * ramps).sum(0)

    # scattered light rises towards the end of each ~13.7 day orbit
    ends = jnp.array([13.0, 27.4])
    s_amp = sigma * 5.0 * jnp.abs(jr.normal(k[8], (2,)))
    s_tau = _log_uniform(k[9], 0.2, 1.0)
    before = ends[:, None] - TIME[None, :]
    light = jnp.where(before >= 0, jnp.exp(-jnp.clip(before, 0.0) / s_tau), 0.0)
    return (out + (s_amp[:, None] * light).sum(0)).astype(jnp.float32)


N_FLARES = 48
FLARE_LEN = 180  # cadences, 6 hours
FLARE_PRE = 10


def flare_profile(t):
    """Davenport et al. (2014) flare, unit peak, t in units of the half-maximum width."""
    rise = 1 + 1.941 * t - 0.175 * t**2 - 2.246 * t**3 - 1.125 * t**4
    decay = 0.6890 * jnp.exp(-1.600 * t) + 0.3030 * jnp.exp(-0.2783 * t)
    return jnp.where(t < -1, 0.0, jnp.where(t < 0, rise, decay))


def flares(key, sigma):
    """White + Poisson flares with power-law peak amplitudes."""
    k = jr.split(key, 6)
    rate = _log_uniform(k[0], 0.05, 2.0)  # per day
    u = jr.exponential(k[1], (N_FLARES,))
    times = jnp.cumsum(u / rate)
    # Pareto tail: many small flares, few huge ones
    amp = sigma * jnp.clip(2.0 * jr.uniform(k[2], (N_FLARES,), minval=1e-4) ** (-1.0), 2.0, 2000.0)
    width = jnp.exp(jr.uniform(k[3], (N_FLARES,), minval=jnp.log(2.0), maxval=jnp.log(20.0)))
    width = width / (24 * 60)  # minutes to days
    i0 = jnp.floor(times / CADENCE_DAYS).astype(jnp.int32)
    idx = i0[:, None] + jnp.arange(-FLARE_PRE, FLARE_LEN - FLARE_PRE)[None, :]
    t = (idx * CADENCE_DAYS - times[:, None]) / width[:, None]
    prof = amp[:, None] * flare_profile(t)
    out = white(k[4], sigma)
    return out.at[idx.ravel()].add(prof.ravel().astype(jnp.float32), mode="drop")


SYNTHETIC: dict[str, Callable] = {
    "white": white,
    "granulation": granulation,
    "systematics": systematics,
    "flares": flares,
}
