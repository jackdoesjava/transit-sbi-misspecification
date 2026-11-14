"""Neural ratio estimation: the second, independent inference family.

A classifier tells (parameters, data) pairs that belong together from pairs whose
parameters were drawn uniformly on the unit cube. Its log-odds is the log posterior
density on the cube, so no separate prior is needed. Sampling is MCMC, which is the
price: there is no one-shot draw as in NPE.
"""

import numpy as np
import torch
from torch import nn

from exosbi.inference.npe import NPE, Encoder, u_to_z
from exosbi.simulators.simulate import Sims


class Ratio(nn.Module):
    def __init__(self, embed: int, hidden: int):
        super().__init__()
        h = 2 * hidden
        self.net = nn.Sequential(
            nn.Linear(embed + 12, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, 1),
        )  # fmt: skip

    def forward(self, e, u):
        return self.net(torch.cat([e, 2 * u - 1, u_to_z(u)], -1))[..., 0]


class NRE(NPE):
    """Shares the encoder and the training data format with NPE."""

    name = "nre"

    def _build(self, stats):
        self.encoder = Encoder(self.cfg, stats).to(self.device)
        self.flow = Ratio(self.cfg.embed, self.cfg.hidden).to(self.device)

    def _loss(self, e, u, n_neg: int = 4):
        """Binary cross-entropy, one true pair against n_neg uniform ones (reweighted)."""
        pos = self.flow(e, u)
        neg_u = torch.rand(len(u), n_neg, 6, device=u.device)
        neg = self.flow(e[:, None, :].expand(-1, n_neg, -1), neg_u)
        # averaging the negatives keeps the classes balanced, so the log-odds is unshifted
        return nn.functional.softplus(-pos).mean() + nn.functional.softplus(neg).mean()

    def fit(self, u: np.ndarray, sims: Sims, verbose: bool = True) -> "NRE":
        c = self.cfg
        torch.manual_seed(c.seed)
        ctx, noise = np.asarray(sims.ctx), np.asarray(sims.noise)
        stats = {
            "ctx_mean": ctx.mean(0), "ctx_std": ctx.std(0) + 1e-6,
            "noise_mean": noise.mean(0), "noise_std": noise.std(0) + 1e-6,
        }  # fmt: skip
        self._build(stats)
        ut = torch.as_tensor(u, dtype=torch.float32, device=self.device)
        xs = self._tensors(sims)
        n_val = max(int(c.val_frac * len(ut)), 1)
        gen = torch.Generator().manual_seed(c.seed)
        perm = torch.randperm(len(ut), generator=gen).to(self.device)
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
                loss = self._loss(self.encoder(*(x[j] for x in xs)), ut[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                sched.step()
                tot += loss.detach()
            self._mode(False)
            with torch.no_grad():
                va = np.mean(
                    [
                        float(self._loss(self.encoder(*(x[k] for x in xs)), ut[k], 16))
                        for k in val.split(4096)
                    ]
                )
            self.history.append((float(tot) / (len(train) // c.batch), float(va)))
            if va < best:
                best = va
                best_state = [
                    {k: v.detach().clone() for k, v in m.state_dict().items()}
                    for m in (self.encoder, self.flow)
                ]
            if verbose and (epoch % 5 == 4 or epoch == 0):
                print(
                    f"  epoch {epoch + 1}: train {self.history[-1][0]:.4f} val {va:.4f}", flush=True
                )
        self.encoder.load_state_dict(best_state[0])
        self.flow.load_state_dict(best_state[1])
        self._mode(False)
        return self

    @torch.no_grad()
    def sample(
        self, sims: Sims, n: int, seed: int = 0, batch: int = 64, chains: int = 64, steps: int = 400
    ) -> np.ndarray:
        """Differential-evolution MCMC on the unit cube, many observations at once.

        Chains start from a cloud of uniform draws resampled by the ratio. Proposals that
        leave the cube are rejected, which is what a uniform prior requires.
        """
        self._mode(False)
        torch.manual_seed(seed)
        out = []
        n_init = 8192
        for i in range(0, len(sims.curve), batch):
            e = self.encoder(*self._tensors(Sims(*(v[i : i + batch] for v in sims))))
            m = len(e)
            u0 = torch.rand(m, n_init, 6, device=self.device)
            lp0 = torch.cat(
                [self.flow(e[:, None].expand(-1, 2048, -1), q) for q in u0.split(2048, 1)], 1
            )
            pick = torch.distributions.Categorical(logits=lp0).sample((chains,)).T
            u = u0.gather(1, pick[..., None].expand(-1, -1, 6))
            # break exact duplicates so differential evolution can move
            u = (u + 1e-3 * torch.randn_like(u)).clamp(1e-4, 1 - 1e-4)
            ex = e[:, None].expand(-1, chains, -1)
            lp = self.flow(ex, u)
            keep = []
            n_keep = -(-n // chains)
            thin = max((steps // 2) // n_keep, 1)
            for s in range(steps):
                a = torch.argsort(torch.rand(m, chains, chains, device=self.device), -1)[..., :2]
                p1 = u.gather(1, a[..., :1].expand(-1, -1, 6))
                p2 = u.gather(1, a[..., 1:].expand(-1, -1, 6))
                g = 1.0 if s % 10 == 9 else 2.38 / np.sqrt(12)
                prop = u + g * (p1 - p2) + 2e-4 * torch.randn_like(u)
                inside = ((prop > 0) & (prop < 1)).all(-1)
                lpp = self.flow(ex, prop.clamp(1e-6, 1 - 1e-6))
                acc = inside & (torch.log(torch.rand_like(lp)) < lpp - lp)
                u = torch.where(acc[..., None], prop, u)
                lp = torch.where(acc, lpp, lp)
                if s >= steps // 2 and (s - steps // 2) % thin == 0 and len(keep) < n_keep:
                    keep.append(u.clone())
            out.append(torch.cat(keep, 1)[:, :n].cpu().numpy())
        return np.concatenate(out)
