"""Circular-orbit transit model with quadratic limb darkening, in JAX.

A light curve has 20,000 cadences but a circular transit is symmetric and only
depends on time from mid-transit. So the exact model is evaluated on a short
half-grid (the template) and the cadences read it by linear interpolation.
"""

import math

import jax
import jax.numpy as jnp
from jaxoplanet.core.limb_dark import light_curve as ld_light_curve

jax.config.update("jax_enable_x64", True)

GM_SUN, R_SUN = 1.3271244e20, 6.957e8  # IAU nominal values, SI
# a/R* for a star of solar density and a period of one day (Kepler's third law)
AR_SUN_1D = (GM_SUN * 86400.0**2 / (4 * math.pi**2 * R_SUN**3)) ** (1 / 3)
N_TEMPLATE = 512
EXPOSURE_DAYS = 120.0 / 86400.0


def a_over_rstar(rho, period):
    """Scaled semi-major axis from stellar density (solar units) and period (days)."""
    return AR_SUN_1D * jnp.cbrt(rho) * period ** (2.0 / 3.0)


def duration(k, b, rho, period):
    """First-to-fourth contact duration in days, circular orbit (0 if no transit)."""
    ar = a_over_rstar(rho, period)
    cosi = b / ar
    sini = jnp.sqrt(jnp.clip(1 - cosi**2, 1e-12))
    arg = jnp.sqrt(jnp.clip((1 + k) ** 2 - b**2, 0.0)) / (ar * sini)
    return period / jnp.pi * jnp.arcsin(jnp.clip(arg, 0.0, 1.0))


def kipping_to_quadratic(q1, q2):
    """Kipping (2013): uniform (q1, q2) covers exactly the physical limb-darkening laws."""
    s = jnp.sqrt(q1)
    return 2 * s * q2, s * (1 - 2 * q2)


def separation(t, b, ar, period):
    """Sky-projected planet-star distance in stellar radii, near transit."""
    phi = 2 * jnp.pi * t / period
    return jnp.sqrt((ar * jnp.sin(phi)) ** 2 + (b * jnp.cos(phi)) ** 2)


def transit_flux(t, k, b, rho, q1, q2, period):
    """Relative flux minus one at times t from mid-transit (instantaneous)."""
    u1, u2 = kipping_to_quadratic(q1, q2)
    z = separation(t, b, a_over_rstar(rho, period), period)
    return ld_light_curve(jnp.array([u1, u2]), z, k)


def make_template(half_width, k, b, rho, q1, q2, period, n_sub: int = 3):
    """Exposure-averaged transit on a uniform grid over [0, half_width]."""
    t = jnp.linspace(0.0, half_width, N_TEMPLATE)
    off = (jnp.arange(n_sub) + 0.5) / n_sub - 0.5
    ts = t[:, None] + off[None, :] * EXPOSURE_DAYS
    f = transit_flux(jnp.abs(ts).ravel(), k, b, rho, q1, q2, period)
    return f.reshape(ts.shape).mean(1)


def read_template(template, half_width, dt):
    """Linear interpolation of the template at |dt|; zero outside the window."""
    x = jnp.abs(dt) / half_width * (N_TEMPLATE - 1)
    i = jnp.clip(x.astype(jnp.int32), 0, N_TEMPLATE - 2)
    w = x - i
    val = template[i] * (1 - w) + template[i + 1] * w
    return jnp.where(x <= N_TEMPLATE - 1, val, 0.0)


def mid_transit_depth(k, b, q1, q2):
    """Depth at mid-transit, used for the signal-to-noise cut."""
    u1, u2 = kipping_to_quadratic(q1, q2)
    return -ld_light_curve(jnp.array([u1, u2]), b, k)
