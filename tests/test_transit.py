import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exosbi.simulators import transit

batman = pytest.importorskip("batman")

CASES = [  # k, b, rho, q1, q2, period
    (0.01, 0.0, 1.0, 0.3, 0.4, 3.0),
    (0.10, 0.3, 1.0, 0.3, 0.4, 3.0),
    (0.05, 0.8, 0.5, 0.6, 0.2, 10.0),
    (0.15, 1.05, 2.0, 0.2, 0.7, 1.5),  # grazing
    (0.03, 0.97, 10.0, 0.9, 0.9, 0.9),
    (0.12, 0.5, 0.2, 0.0, 0.5, 5.0),  # no limb darkening
]


def batman_flux(t, k, b, rho, q1, q2, period, **kw):
    u1, u2 = transit.kipping_to_quadratic(q1, q2)
    ar = float(transit.a_over_rstar(rho, period))
    m = batman.TransitParams()
    m.t0, m.per, m.rp, m.a, m.ecc, m.w = 0.0, period, k, ar, 0.0, 90.0
    m.inc = np.degrees(np.arccos(b / ar))
    m.u, m.limb_dark = [float(u1), float(u2)], "quadratic"
    return batman.TransitModel(m, t, **kw).light_curve(m) - 1


@pytest.mark.parametrize("case", CASES)
def test_matches_batman(case):
    t14 = float(transit.duration(*case[:3], case[5]))
    t = np.linspace(-1.2 * t14, 1.2 * t14, 2001)
    ours = np.asarray(transit.transit_flux(jnp.array(t), *case))
    assert np.abs(ours - batman_flux(t, *case)).max() < 1e-6


@pytest.mark.parametrize("case", CASES)
def test_template_matches_batman_with_exposure(case):
    """Interpolated, exposure-averaged template against batman's supersampling."""
    t14 = float(transit.duration(*case[:3], case[5]))
    half = 1.7 * t14
    tpl = transit.make_template(half, *case)
    t = np.linspace(-1.4 * t14, 1.4 * t14, 1511)
    ours = np.asarray(transit.read_template(tpl, half, jnp.array(t)))
    ref = batman_flux(t, *case, supersample_factor=21, exp_time=transit.EXPOSURE_DAYS)
    depth = -ref.min()
    assert np.abs(ours - ref).max() < 0.02 * depth
    assert np.sqrt(np.mean((ours - ref) ** 2)) < 0.002 * depth


@pytest.mark.parametrize("case", CASES)
def test_duration_is_where_flux_returns_to_one(case):
    t14 = float(transit.duration(*case[:3], case[5]))
    f = transit.transit_flux(jnp.array([0.501 * t14, 0.49 * t14]), *case)
    assert f[0] == pytest.approx(0.0, abs=1e-12)
    assert f[1] < 0


def test_gradients_are_finite_and_match_differences():
    def loss(v):
        return transit.transit_flux(jnp.linspace(-0.1, 0.1, 57), *v, 3.0).sum()

    v = jnp.array([0.08, 0.4, 1.0, 0.3, 0.4])
    g = jax.grad(loss)(v)
    assert np.isfinite(np.asarray(g)).all()
    for i in range(5):
        e = jnp.zeros(5).at[i].set(1e-6)
        num = (loss(v + e) - loss(v - e)) / 2e-6
        assert g[i] == pytest.approx(float(num), rel=2e-3)
