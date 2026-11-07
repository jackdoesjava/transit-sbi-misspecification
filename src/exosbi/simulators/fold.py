"""The processing pipeline: local detrending, phase folding, binning.

The same function runs on simulations, injected light curves and real planets.

Binning normally means scattering 20,000 cadences into bins. Here the light curve
is turned into prefix sums once, and every (transit, bin) total is the difference
of two entries, so a fold costs a few thousand lookups. That also makes "null"
folds cheap: the same fold at off-transit epochs, which shows what this star's own
noise does to a transit measurement.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from exosbi.data.lightcurves import N_CAD

N_BINS = 96
N_NULL = 8
MAX_TRANSITS = 36
WINDOW = 1.5  # half-width of the folded window, in reference durations
OOT = 0.6  # |t| beyond this many reference durations counts as out of transit
N_IN = 32  # the central bins, |t| < half a reference duration
BLOCKS = (1, 4, 16, 32)  # averaging scales (in bins, inside the transit) for the noise ratios

_x = (jnp.arange(N_BINS) + 0.5) / N_BINS * 2 - 1  # bin centres in units of the half-width
_oot = jnp.abs(_x) > OOT / WINDOW
_mid = slice((N_BINS - N_IN) // 2, (N_BINS + N_IN) // 2)


class Folded(NamedTuple):
    flux: jax.Array  # (N_BINS,) mean detrended flux per bin, relative to the local baseline
    count: jax.Array  # (N_BINS,) number of cadences per bin
    sigma: jax.Array  # point-to-point scatter of one cadence
    null_flux: jax.Array  # (N_NULL, N_BINS) the same fold at off-transit epochs
    null_count: jax.Array
    in_var: jax.Array  # white-noise variance of each in-transit block sum, in units of sigma^2
    null_var: jax.Array
    n_transits: jax.Array


def prefix_sums(flux, mask):
    m = mask.astype(jnp.float64)
    zero = jnp.zeros(1)
    c_n = jnp.concatenate([zero, jnp.cumsum(m)])
    c_f = jnp.concatenate([zero, jnp.cumsum(m * flux)])
    return c_n, c_f


def point_to_point(flux, mask):
    """Scatter per cadence from successive differences (insensitive to slow variability).

    For Gaussian noise the mean absolute difference is 2 sigma / sqrt(pi).
    """
    ok = mask[1:] & mask[:-1]
    d = jnp.abs(flux[1:] - flux[:-1])
    return jnp.sum(jnp.where(ok, d, 0.0)) / jnp.maximum(ok.sum(), 1) * jnp.sqrt(jnp.pi) / 2


def bin_indices(dt, period, t0, t_ref):
    """Cadence index of every (transit, bin edge). Cadence i lies in [edge, next edge).

    The small offset settles ties: an edge that falls exactly on a cadence would
    otherwise be rounded either way depending on how the compiler orders operations.
    """
    half = WINDOW * t_ref
    first = t0 - jnp.floor(t0 / period) * period
    mids = first + period * jnp.arange(MAX_TRANSITS)
    edges = mids[:, None] + half * jnp.linspace(-1.0, 1.0, N_BINS + 1)[None, :]
    return jnp.clip(jnp.ceil(edges / dt - 1e-6), 0, N_CAD).astype(jnp.int32)


def line_fit_terms(n, dt, t_ref):
    """Normal-equation sums of the out-of-transit line fit, and which transits are usable."""
    w = n * _oot
    sw, sx, sxx = w.sum(1), (w * _x).sum(1), (w * _x**2).sum(1)
    # both sides must be reasonably sampled, otherwise the line is an extrapolation
    side = 0.3 * (WINDOW - OOT) * t_ref / dt
    ok = ((w * (_x < 0)).sum(1) > side) & ((w * (_x > 0)).sum(1) > side)
    det = jnp.where(ok, sw * sxx - sx**2, 1.0)
    return sw, sx, sxx, det, ok


def fold_sums(c_n, c_f, dt, period, t0, t_ref):
    """Fold one ephemeris. Times are days since cadence 0; t0 may be any transit time."""
    idx = bin_indices(dt, period, t0, t_ref)
    n = jnp.diff(c_n[idx], axis=1)
    s = jnp.diff(c_f[idx], axis=1)

    # weighted straight-line fit to the out-of-transit bins of each transit
    sw, sx, sxx, safe, ok = line_fit_terms(n, dt, t_ref)
    sy, sxy = (s * _oot).sum(1), (s * _oot * _x).sum(1)
    icpt = jnp.where(ok, (sxx * sy - sx * sxy) / safe, 0.0)
    slope = jnp.where(ok, (sw * sxy - sx * sy) / safe, 0.0)
    base = icpt[:, None] + slope[:, None] * _x
    r = (s - n * base) / (1 + base)

    keep = ok[:, None].astype(n.dtype)
    cnt = (n * keep).sum(0)
    flux = (r * keep).sum(0) / jnp.maximum(cnt, 1.0)

    # White-noise variance of sums over in-transit blocks. Subtracting a fitted line adds
    # the line's own error: (number of points)^2 times the variance of the line there.
    var = []
    for size in BLOCKS:
        nb = (n * keep)[:, _mid].reshape(MAX_TRANSITS, -1, size).sum(-1)
        xb = _x[_mid].reshape(-1, size).mean(-1)
        line = (sxx[:, None] - 2 * xb * sx[:, None] + xb**2 * sw[:, None]) / safe[:, None]
        var.append((nb + nb**2 * line).sum(0))
    return flux, cnt, jnp.concatenate(var), ok.sum()


def fold(flux, mask, dt, period, t0, t_ref) -> Folded:
    c_n, c_f = prefix_sums(flux, mask)
    f, n, var, nt = fold_sums(c_n, c_f, dt, period, t0, t_ref)
    # null epochs: evenly spaced, windows never touching the transit itself
    lo = (WINDOW + OOT) * t_ref
    shifts = lo + (period - 2 * lo) * (jnp.arange(N_NULL) + 0.5) / N_NULL
    nf, nn, nvar, _ = jax.vmap(lambda d: fold_sums(c_n, c_f, dt, period, t0 + d, t_ref))(shifts)
    return Folded(f, n, point_to_point(flux, mask), nf, nn, var, nvar, nt)


def _block_sums(flux, count, size):
    """In-transit sums of flux over blocks of bins."""
    s = (flux * count)[..., _mid]
    return s.reshape(*s.shape[:-1], -1, size).sum(-1)


def noise_ratios(fd: Folded):
    """How much noisier this star's null folds are than white noise predicts.

    One ratio per averaging scale, all about 1 for white noise. This is the
    "time-averaging" red-noise test of Pont et al. (2006), done on the folded curve.
    """
    out, at = [], 0
    for size in BLOCKS:
        nb = N_IN // size
        s = _block_sums(fd.null_flux, fd.null_count, size)
        v = fd.null_var[:, at : at + nb] * fd.sigma**2
        out.append(jnp.sqrt((s**2).sum() / jnp.maximum(v.sum(), 1e-30)))
        at += nb
    return jnp.stack(out)


def null_depths(fd: Folded):
    """Depth measured at each null epoch (truth: zero), in units of its white-noise error."""
    s = _block_sums(fd.null_flux, fd.null_count, N_IN)[:, 0]
    return -s / (fd.sigma * jnp.sqrt(jnp.maximum(fd.null_var[:, -1], 1e-12)))


def network_inputs(fd: Folded, period, t_ref):
    """What a network sees: a depth-normalised curve, per-bin errors, scalar context."""
    n_in = jnp.maximum(fd.count[_mid].sum(), 1.0)
    raw = -_block_sums(fd.flux, fd.count, N_IN)[0] / n_in
    err = fd.sigma * jnp.sqrt(jnp.maximum(fd.in_var[-1], 1e-12)) / n_in
    depth = jnp.maximum(raw, err)  # never divide by zero or a negative depth
    sig_bin = fd.sigma / jnp.sqrt(jnp.maximum(fd.count, 0.5))
    curve = jnp.stack([fd.flux / depth, sig_bin / depth])
    nb = jnp.maximum(jnp.median(fd.count), 0.5)
    ctx = jnp.stack(
        [
            jnp.log10(depth),
            jnp.log10(err / depth),
            jnp.log10(fd.sigma),
            jnp.log10(period),
            jnp.log10(t_ref),
            jnp.log10(nb),
        ]
    )
    nd = null_depths(fd)
    noise = jnp.concatenate(
        [noise_ratios(fd), jnp.sqrt(jnp.mean(nd**2))[None], jnp.max(jnp.abs(nd))[None]]
    )
    return curve, ctx, jnp.log10(jnp.maximum(noise, 1e-3))
