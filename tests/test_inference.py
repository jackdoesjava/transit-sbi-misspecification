"""Neural methods against a toy problem whose posterior can be computed on a grid.

The "observation" is each logit-space parameter plus Gaussian noise, hidden in the
context channel, so the posterior factorises and one dimension is enough for the truth.
"""

import numpy as np
import pytest
import torch

from exosbi.diagnostics import calibration as C
from exosbi.inference.npe import NPE, Config, u_to_z
from exosbi.inference.nre import NRE
from exosbi.simulators.fold import N_BINS
from exosbi.simulators.simulate import Sims

S = 0.5


def toy(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.random((n, 6))
    z = u_to_z(torch.as_tensor(u)).numpy()
    x = z + S * rng.normal(size=z.shape)
    curve = np.ones((n, 2, N_BINS), np.float32)
    return u, Sims(curve, x.astype(np.float32), rng.normal(size=(n, 6)).astype(np.float32))


def exact_mean_sd(x):
    """Posterior mean and sd of u for each observation, on a grid."""
    g = (np.arange(4000) + 0.5) / 4000
    z = u_to_z(torch.as_tensor(g)).numpy()
    w = np.exp(-0.5 * ((x[:, None] - z) / S) ** 2)
    w /= w.sum(1, keepdims=True)
    m = w @ g
    return m, np.sqrt(w @ g**2 - m**2)


@pytest.mark.parametrize("method,epochs", [(NPE, 12), (NRE, 20)])
def test_recovers_known_posterior(method, epochs):
    torch.set_num_threads(4)
    u, s = toy(24000, 0)
    m = method(Config(epochs=epochs, batch=256, transforms=3, hidden=64, embed=32, lr=2e-3), "cpu")
    m.fit(u, s, verbose=False)
    ut, st = toy(300, 1)
    samp = m.sample(st, 256)
    assert samp.shape == (300, 256, 6) and (samp > 0).all() and (samp < 1).all()
    mean, sd = exact_mean_sd(st.ctx[:, 0])
    assert np.abs(samp[:, :, 0].mean(1) - mean).mean() < 0.03
    assert abs(samp[:, :, 0].std(1).mean() / sd.mean() - 1) < 0.15
    cov = C.coverage_curve(ut, samp, [0.95]).mean()
    assert 0.92 < cov < 0.98


def test_save_and_load_give_the_same_posterior(tmp_path):
    u, s = toy(2000, 0)
    m = NPE(Config(epochs=1, batch=256, transforms=4, hidden=32, embed=16, seed=3), "cpu")
    m.fit(u, s, verbose=False)
    m.save(tmp_path / "m.pt")
    torch.manual_seed(99)  # loading must not depend on the global random state
    k = NPE.load(tmp_path / "m.pt", "cpu")
    few = Sims(*(v[:50] for v in s))
    np.testing.assert_allclose(m.log_prob(u[:50], few), k.log_prob(u[:50], few), rtol=1e-5)


def test_flow_log_prob_matches_its_samples():
    """Density and sampler must describe the same distribution (importance weights rely on it)."""
    u, s = toy(4000, 0)
    m = NPE(Config(epochs=2, batch=256, transforms=3, hidden=32, embed=16), "cpu")
    m.fit(u, s, verbose=False)
    xs = m._tensors(Sims(*(v[:1] for v in s)))
    with torch.no_grad():
        flow = m.flow(m.encoder(*xs))
        z, lq = flow.rsample_and_log_prob((2000,))
        assert torch.allclose(lq, flow.log_prob(z), atol=1e-3)
