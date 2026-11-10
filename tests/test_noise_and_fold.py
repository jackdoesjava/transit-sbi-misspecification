import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from exosbi.data.lightcurves import CADENCE_DAYS, N_CAD
from exosbi.noise import models
from exosbi.simulators import fold as F
from exosbi.simulators import simulate as S
from exosbi.simulators import transit


def test_spectral_draw_has_requested_variance_and_spectrum():
    psd = 4.0 * models.unit_psd(models.sho_shape(models.FREQ, 3.0, 1 / np.sqrt(2)))
    x = np.stack([models.spectral_draw(k, psd) for k in jr.split(jr.key(0), 200)])
    # per-draw variance scatters because the process is red; the mean over draws must not
    v = (x**2).mean(1)
    assert v.mean() == pytest.approx(4.0, abs=4 * v.std() / np.sqrt(len(v)))
    # autocorrelation equals the cosine transform of the spectrum
    for lag in (30, 120):
        want = float(
            (psd * jnp.cos(2 * jnp.pi * models.FREQ * lag * CADENCE_DAYS)).sum() * models.DF
        )
        c = (x[:, :-lag] * x[:, lag:]).mean(1)
        assert c.mean() == pytest.approx(want, abs=4 * c.std() / np.sqrt(len(c)))


@pytest.mark.parametrize("name", list(models.SYNTHETIC))
def test_noise_models_share_the_white_floor(name):
    x = models.SYNTHETIC[name](jr.key(3), 1e-3)
    assert x.shape == (N_CAD,) and np.isfinite(np.asarray(x)).all()
    got = float(F.point_to_point(x, jnp.ones(N_CAD, bool)))
    assert 0.95e-3 < got < 1.6e-3


def brute_fold(flux, mask, dt, period, t0, t_ref):
    """Plain-loop version of fold_sums, for comparison."""
    half = F.WINDOW * t_ref
    t = np.arange(N_CAD) * dt
    num, cnt, nt = np.zeros(F.N_BINS), np.zeros(F.N_BINS), 0
    first = t0 - np.floor(t0 / period) * period
    for j in range(F.MAX_TRANSITS):
        mid = first + j * period
        edges = mid + half * np.linspace(-1, 1, F.N_BINS + 1)
        s, n = np.zeros(F.N_BINS), np.zeros(F.N_BINS)
        for g in range(F.N_BINS):
            sel = (t >= edges[g] - 1e-9) & (t < edges[g + 1] - 1e-9) & mask
            s[g], n[g] = flux[sel].sum(), sel.sum()
        x = np.asarray(F._x)
        w = n * np.asarray(F._oot)
        side = 0.3 * (F.WINDOW - F.OOT) * t_ref / dt
        if w[x < 0].sum() <= side or w[x > 0].sum() <= side:
            continue
        o = w > 0
        c, a = np.polyfit(x[o], s[o] / n[o], 1, w=np.sqrt(w[o]))
        base = a + c * x
        num += (s - n * base) / (1 + base)
        cnt += n
        nt += 1
    return num / np.maximum(cnt, 1), cnt, nt


def test_fold_matches_brute_force():
    rng = np.random.default_rng(0)
    flux = 1e-3 * rng.normal(size=N_CAD) + 5e-3 * np.sin(np.arange(N_CAD) / 900)
    mask = rng.random(N_CAD) > 0.1
    mask[6000:7500] = False
    args = (CADENCE_DAYS, 3.21, 1.7, 0.11)
    c_n, c_f = F.prefix_sums(jnp.array(flux), jnp.array(mask))
    f, n, _, nt = F.fold_sums(c_n, c_f, *args)
    bf, bn, bnt = brute_fold(flux, mask, *args)
    assert int(nt) == bnt
    np.testing.assert_array_equal(np.asarray(n), bn)
    np.testing.assert_allclose(np.asarray(f), bf, atol=1e-10)


def test_fold_recovers_a_noiseless_transit():
    u = jnp.array([0.9, 0.3, 0.5, 0.3, 0.4, 0.5])  # tau = 0
    period, t0 = 4.0, 1.3
    p = S.to_physical(u)
    t14 = transit.duration(p["k"], p["b"], p["rho"], period)
    flux = S.inject(jnp.zeros(N_CAD), u, period, t14, t0)
    fd = F.fold(flux, jnp.ones(N_CAD, bool), CADENCE_DAYS, period, t0, t14)
    t = F._x * F.WINDOW * t14
    want = transit.transit_flux(t, p["k"], p["b"], p["rho"], p["q1"], p["q2"], period)
    depth = -float(want.min())
    assert (
        np.abs(np.asarray(fd.flux - want))[np.abs(np.asarray(t)) < 0.3 * float(t14)].max()
        < 0.01 * depth
    )
    assert np.abs(np.asarray(fd.flux))[np.asarray(F._oot)].max() < 0.01 * depth
    # null epochs contain no transit
    assert np.abs(np.asarray(fd.null_flux)).max() < 1e-12


def test_null_depths_see_red_noise():
    """Red noise must raise the ratio, more at long averaging scales than at short ones."""
    out = []
    for key in jr.split(jr.key(2), 30):
        k1, k2 = jr.split(key)
        psd = (5e-4) ** 2 * models.unit_psd(models.sho_shape(models.FREQ, 6.0, 1 / np.sqrt(2)))
        x = models.white(k1, 1e-3) + models.spectral_draw(k2, psd)
        out.append(F.noise_ratios(F.fold(x, jnp.ones(N_CAD, bool), CADENCE_DAYS, 4.0, 1.0, 0.12)))
    r = np.asarray(out).mean(0)
    assert r[-1] > 1.5 and r[-1] > r[0]


@jax.jit
@jax.vmap
def _null_stats(key):
    x = models.white(key, 1e-3)
    mask = jr.bernoulli(jr.key(0), 0.8, (N_CAD,)).at[3000:4100].set(False)
    fd = F.fold(x, mask, CADENCE_DAYS, 4.0, 1.0, 0.12)
    return F.noise_ratios(fd), F.null_depths(fd)


def test_noise_ratios_are_one_for_white_noise():
    ratios, depths = _null_stats(jr.split(jr.key(1), 400))
    r2 = np.asarray(ratios) ** 2
    se = r2.std(0) / np.sqrt(len(r2))
    assert np.all(np.abs(r2.mean(0) - 1) < 4 * se), (r2.mean(0), se)
    d2 = (np.asarray(depths) ** 2).mean(1)
    assert abs(d2.mean() - 1) < 4 * d2.std() / np.sqrt(len(d2))


@pytest.fixture(scope="module")
def tiny_bank():
    rng = np.random.default_rng(0)
    sigma = np.exp(rng.uniform(np.log(3e-4), np.log(4e-3), 16))
    mask = rng.random((16, N_CAD)) > 0.05
    flux = (sigma[:, None] * rng.normal(size=(16, N_CAD))).astype(np.float32)
    return {"sigma": sigma, "mask": mask, "flux": flux, "ngood": mask.sum(1)}


def test_design_respects_the_prior_cuts(tiny_bank):
    d = S.draw_design(0, 400, tiny_bank["sigma"], tiny_bank["ngood"])
    assert ((d.snr > S.SNR_LO) & (d.snr < S.SNR_HI)).all()
    assert ((d.u > 0) & (d.u < 1)).all()
    assert (d.t_ref < d.period / 6).all()
    # every star is used, noisy ones included
    assert set(d.star) == set(range(16))


def test_simulation_is_reproducible_and_finite(tiny_bank):
    d = S.draw_design(1, 32, tiny_bank["sigma"], tiny_bank["ngood"])
    for noise in [*models.SYNTHETIC, "real"]:
        a = S.simulate(d, noise, 5, tiny_bank["flux"], tiny_bank["mask"], batch=16)
        b = S.simulate(d, noise, 5, tiny_bank["flux"], tiny_bank["mask"], batch=16)
        for x, y in zip(a, b, strict=True):
            assert np.isfinite(x).all()
            np.testing.assert_array_equal(x, y)
        c = S.simulate(d, noise, 6, tiny_bank["flux"], tiny_bank["mask"], batch=16)
        assert (noise == "real") == np.array_equal(a.curve, c.curve)
