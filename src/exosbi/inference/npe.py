"""Neural posterior estimation with a conditional neural spline flow.

Every inference method in this package exposes the same two calls:

    fit(u, sims)         train on parameters (unit cube) and simulated observations
    sample(sims, n)      (n_obs, n, 6) posterior samples in the unit cube
"""

from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
import torch
import zuko
from torch import nn

from exosbi.simulators.fold import N_BINS, WINDOW
from exosbi.simulators.simulate import Sims

EPS = 1e-6
Z_SCALE = 1.8  # standard deviation of the logit of a uniform variable


def u_to_z(u: torch.Tensor) -> torch.Tensor:
    u = u.clamp(EPS, 1 - EPS)
    return torch.log(u / (1 - u)) / Z_SCALE


def z_to_u(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(z * Z_SCALE)


@dataclass
class Config:
    summary: str = "cnn"  # "cnn" or "hand"
    noise_context: bool = False  # also condition on the off-transit noise statistics
    embed: int = 96
    transforms: int = 6
    passes: int | None = 2  # 2: coupling layers (fast to sample); None: autoregressive
    hidden: int = 128
    bins: int = 8
    epochs: int = 30
    batch: int = 1024
    lr: float = 1e-3
    val_frac: float = 0.05
    seed: int = 0


class CNN(nn.Module):
    """Small residual-free 1D CNN on the folded curve and its per-bin errors."""

    def __init__(self, out: int):
        super().__init__()
        ch = [2, 32, 64, 96, 128]
        layers: list[nn.Module] = []
        for a, b in pairwise(ch):
            layers += [nn.Conv1d(a, b, 5, stride=2, padding=2), nn.GroupNorm(8, b), nn.GELU()]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Linear(ch[-1] * (N_BINS // 16), out)

    def forward(self, curve):
        flux, err = curve[:, 0], curve[:, 1]
        x = torch.stack([torch.asinh(flux), torch.log10(err.clamp(1e-4, 1e2))], 1)
        return self.head(self.conv(x).flatten(1))


class Trapezoid(nn.Module):
    """Hand-crafted summaries: a weighted least-squares trapezoid fit plus residual shape.

    The fit is a grid search (the amplitude is linear, so it is closed form), which makes
    it a single matrix product. Returns best-fit values, their likelihood-weighted means
    and spreads, the fit improvement, and residual statistics.
    """

    def __init__(self):
        super().__init__()
        x = (torch.arange(N_BINS) + 0.5) / N_BINS * 2 - 1
        t = x * WINDOW  # units of the reference duration
        dur = torch.linspace(0.6, 1.4, 17)
        ing = torch.logspace(np.log10(0.03), 0.0, 12)  # ingress over half-duration
        shift = torch.linspace(-0.14, 0.14, 9)
        grid = torch.stack(torch.meshgrid(dur, ing, shift, indexing="ij"), -1).reshape(-1, 3)
        half = grid[:, :1] / 2
        s = (half - (t[None] - grid[:, 2:]).abs()) / (half * grid[:, 1:2])
        self.register_buffer("grid", grid)
        self.register_buffer("shape", -s.clamp(0, 1))
        self.register_buffer("t", t)

    out = 16

    def forward(self, curve):
        f, w = curve[:, 0], 1 / curve[:, 1].clamp(1e-4, 1e4) ** 2
        num = (f * w) @ self.shape.T
        den = w @ (self.shape.T**2)
        gain = num.clamp(min=0) ** 2 / den.clamp(min=1e-12)
        amp = num / den.clamp(min=1e-12)
        best = gain.argmax(1)
        p = torch.softmax(gain / 2, 1)
        mean = p @ self.grid
        var = (p @ self.grid**2 - mean**2).clamp(min=0)
        a_mean = (p * amp).sum(1)
        a_var = ((p * amp**2).sum(1) - a_mean**2).clamp(min=0)
        a_best = amp.gather(1, best[:, None])[:, 0]
        model = a_best[:, None] * self.shape[best]
        r = (f - model) * w.sqrt()
        inside = (self.t.abs() < 0.35).float()
        core = (self.t.abs() < 0.15).float()
        curv = ((f - model) * w * (core - inside * core.sum() / inside.sum())).sum(1)
        curv = curv / (w * inside).sum(1).sqrt()
        feats = torch.stack(
            [
                a_best,
                a_mean,
                torch.log10(a_var.sqrt() + 1e-4),
                torch.log10(gain.max(1).values + 1),
                torch.asinh(curv),
                torch.log10((r**2).mean(1) + 1e-3),
                torch.asinh(r[:, : N_BINS // 2].sum(1) - r[:, N_BINS // 2 :].sum(1)),
            ],
            1,
        )
        g = torch.cat([self.grid[best], mean, torch.log10(var.sqrt() + 1e-3)], 1)
        return torch.cat([feats, g], 1)


class Encoder(nn.Module):
    def __init__(self, cfg: Config, stats: dict):
        super().__init__()
        self.cfg = cfg
        self.curve = CNN(cfg.embed) if cfg.summary == "cnn" else Trapezoid()
        n_curve = cfg.embed if cfg.summary == "cnn" else Trapezoid.out
        n_ctx = 6 + (6 if cfg.noise_context else 0)
        self.norm = (
            nn.BatchNorm1d(n_curve, affine=False) if cfg.summary == "hand" else nn.Identity()
        )
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v))
        self.mix = nn.Sequential(
            nn.Linear(n_curve + n_ctx, 2 * cfg.embed),
            nn.GELU(),
            nn.Linear(2 * cfg.embed, cfg.embed),
            nn.GELU(),
            nn.Linear(cfg.embed, cfg.embed),
        )

    def forward(self, curve, ctx, noise):
        c = [(ctx - self.ctx_mean) / self.ctx_std]
        if self.cfg.noise_context:
            c.append((noise - self.noise_mean) / self.noise_std)
        return self.mix(torch.cat([self.norm(self.curve(curve)), *c], 1))


class NPE:
    name = "npe"

    def __init__(self, cfg: Config | None = None, device: str | None = None):
        self.cfg = cfg or Config()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.history: list[tuple[float, float]] = []

    def _build(self, stats):
        c = self.cfg
        self.encoder = Encoder(c, stats).to(self.device)
        # Random permutations matter for coupling layers: with a fixed split, k, b and rho
        # would sit in the same half and never condition on each other directly.
        torch.manual_seed(c.seed)
        self.flow = zuko.flows.NSF(
            6, c.embed, transforms=c.transforms, bins=c.bins, passes=c.passes,
            randperm=c.passes is not None, hidden_features=[c.hidden] * 2,
        ).to(self.device)  # fmt: skip

    def _tensors(self, sims: Sims):
        return [
            torch.as_tensor(np.asarray(v), dtype=torch.float32, device=self.device) for v in sims
        ]

    def fit(self, u: np.ndarray, sims: Sims, verbose: bool = True) -> "NPE":
        c = self.cfg
        torch.manual_seed(c.seed)
        ctx, noise = np.asarray(sims.ctx), np.asarray(sims.noise)
        stats = {
            "ctx_mean": ctx.mean(0), "ctx_std": ctx.std(0) + 1e-6,
            "noise_mean": noise.mean(0), "noise_std": noise.std(0) + 1e-6,
        }  # fmt: skip
        self._build(stats)
        z = u_to_z(torch.as_tensor(u, dtype=torch.float32, device=self.device))
        xs = self._tensors(sims)
        n = len(z)
        n_val = max(int(c.val_frac * n), 1)
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(c.seed)).to(self.device)
        val, train = perm[:n_val], perm[n_val:]
        params = [*self.encoder.parameters(), *self.flow.parameters()]
        opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=1e-4)
        steps = c.epochs * (len(train) // c.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, c.lr, total_steps=steps, pct_start=0.1)
        best, best_state = np.inf, None
        for epoch in range(c.epochs):
            self._mode(True)
            order = train[torch.randperm(len(train), device=self.device)]
            tot = 0.0
            for i in range(len(train) // c.batch):
                j = order[i * c.batch : (i + 1) * c.batch]
                loss = -self.flow(self.encoder(*(x[j] for x in xs))).log_prob(z[j]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                sched.step()
                tot += loss.detach()
            tr = float(tot) / (len(train) // c.batch)
            va = -float(np.mean(self.log_prob_z(z[val], [x[val] for x in xs])))
            self.history.append((tr, va))
            if va < best:
                best = va
                best_state = [
                    {k: v.detach().clone() for k, v in m.state_dict().items()}
                    for m in (self.encoder, self.flow)
                ]
            if verbose and (epoch % 5 == 4 or epoch == 0):
                print(f"  epoch {epoch + 1}: train {tr:.3f} val {va:.3f}", flush=True)
        self.encoder.load_state_dict(best_state[0])
        self.flow.load_state_dict(best_state[1])
        self._mode(False)
        return self

    def _mode(self, train: bool):
        self.encoder.train(train)
        self.flow.train(train)

    @torch.no_grad()
    def log_prob_z(self, z, xs, batch: int = 4096):
        self._mode(False)
        out = [
            self.flow(self.encoder(*(x[i : i + batch] for x in xs))).log_prob(z[i : i + batch])
            for i in range(0, len(z), batch)
        ]
        return torch.cat(out).cpu().numpy()

    @torch.no_grad()
    def log_prob(self, u: np.ndarray, sims: Sims) -> np.ndarray:
        """Posterior log density in the logit space the flow works in."""
        z = u_to_z(torch.as_tensor(u, dtype=torch.float32, device=self.device))
        return self.log_prob_z(z, self._tensors(sims))

    @torch.no_grad()
    def sample(self, sims: Sims, n: int, seed: int = 0, max_draws: int = 65536) -> np.ndarray:
        self._mode(False)
        torch.manual_seed(seed)
        out = []
        batch = max(max_draws // n, 1)  # keeps memory bounded on small GPUs
        for i in range(0, len(sims.curve), batch):
            xs = self._tensors(Sims(*(v[i : i + batch] for v in sims)))
            z = self.flow(self.encoder(*xs)).sample((n,))
            out.append(z_to_u(z).transpose(0, 1).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def embed(self, sims: Sims, batch: int = 4096) -> np.ndarray:
        self._mode(False)
        out = []
        for i in range(0, len(sims.curve), batch):
            out.append(self.encoder(*self._tensors(Sims(*(v[i : i + batch] for v in sims)))))
        return torch.cat(out).cpu().numpy()

    def save(self, path):
        torch.save(
            {
                "cfg": asdict(self.cfg),
                "encoder": self.encoder.state_dict(),
                "flow": self.flow.state_dict(),
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path, device: str | None = None) -> "NPE":
        d = torch.load(path, map_location="cpu", weights_only=True)
        self = cls(Config(**d["cfg"]), device)
        stats = {k: d["encoder"][k] for k in ("ctx_mean", "ctx_std", "noise_mean", "noise_std")}
        self._build(stats)
        self.encoder.load_state_dict(d["encoder"])
        self.flow.load_state_dict(d["flow"])
        self.history = d["history"]
        self._mode(False)
        return self
