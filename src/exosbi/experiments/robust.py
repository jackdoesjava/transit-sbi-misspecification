"""Tempered (generalised Bayes) posteriors and conformal widening on the grid's test sets.

    python -m exosbi.experiments.robust configs/grid.yaml

Results land next to the grid's, in the same per-observation format, so the report
treats them as extra rows. Nothing here looks at test-set truths: the population model
for beta and the conformal quantiles come from training stars only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from exosbi import paths
from exosbi.diagnostics import calibration as C
from exosbi.experiments import grid as G
from exosbi.inference.npe import NPE
from exosbi.robust import tempered as T
from exosbi.simulators import simulate as S

PROPOSAL = "mix__cnn__0"
N_CAL = 4096


class Fixed:
    """Wraps precomputed samples in the interface evaluate() expects."""

    def __init__(self, samples):
        self.samples = samples

    def sample(self, sims, n, seed=0):
        return self.samples


def head(d, s, tic, n):
    pick = np.random.default_rng(0).choice(len(tic), n, replace=False)
    return S.Design(*(v[pick] for v in d)), S.Sims(*(v[pick] for v in s)), tic[pick]


def miss_rate(u, samp, j=0, level=0.95):
    return float((np.abs(C.ranks(u, samp)[:, j] - 0.5) > level / 2).mean())


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out = paths.RUNS / cfg["name"]
    results = out / "results"
    banks = {
        "train_all": G.get_bank("train", ("quiet", "active")),
        "test": G.get_bank("test", ("quiet",)),
        "test_active": G.get_bank("test", ("active",)),
    }
    tests = {
        name: G.make_sims(f"test_{name}", t["noise"], None, 0, 0, out / "sims")
        for name, t in cfg["tests"].items()
    }
    npe = NPE.load(out / "models" / f"{PROPOSAL}.pt")
    n = cfg["n_samples"]

    # population model for beta, from the null folds of training stars (no truths involved)
    cal = G.make_sims("train_real_all", ["real"], None, 0, 0, out / "sims")
    prior = T.fit_beta_prior(10.0 ** cal[1].noise[:40000, 4])
    print("beta prior", prior, flush=True)

    # one global learning rate: the smallest beta whose 95% interval for the radius ratio
    # covers 95% of the injected truths on training stars (Syring and Martin 2019)
    cd, cs, ctic = head(*cal, N_CAL)
    betas = np.geomspace(1.0, 6.0, 12)
    misses = [
        miss_rate(
            cd.u, T.tempered_samples(npe, cd, cs, banks["train_all"], np.full(N_CAL, b), n)[0]
        )
        for b in betas
    ]
    good = [b for b, m in zip(betas, misses, strict=True) if m <= 0.05]
    global_beta = good[0] if good else betas[-1]
    print("global beta", global_beta, dict(zip(betas.round(2), np.round(misses, 3), strict=True)))

    meta = {"prior": prior._asdict(), "global_beta": float(global_beta), "ess": {}}
    for name, (d, s, tic) in tests.items():
        bank = banks[cfg["tests"][name]["bank"]]
        star = np.maximum(prior.estimate(10.0 ** s.noise[:, 4]), 1.0)
        for tag, beta in {
            "one": np.ones(len(tic)),
            "global": np.full(len(tic), global_beta),
            "star": star,
        }.items():
            f = results / f"tempered__{tag}__0__{name}.parquet"
            t = time.time()
            samp, ess = T.tempered_samples(npe, d, s, bank, beta, n)
            meta["ess"][f"{tag}/{name}"] = [float(v) for v in np.quantile(ess, [0.05, 0.5, 0.95])]
            df = G.evaluate(Fixed(samp), d, s, tic, n, 0)
            df["ess"], df["beta"], df["latency"] = ess, beta, (time.time() - t) / len(tic)
            df.to_parquet(f)
            print(name, tag, "median ess", np.median(ess).round(0), flush=True)

    conformal(cfg, out, tests, cal)
    (out / "robust.json").write_text(json.dumps(meta, indent=1))


def conformal(cfg, out, tests, cal) -> None:
    """Split conformal: mean +/- q sd, with q the 95% quantile of |error| / sd.

    The calibration stars never appear in the test sets. The networks calibrated here
    were trained on synthetic noise, so the calibration light curves are new to them too.
    """
    cd, cs, ctic = head(*cal, N_CAL)
    rows = []
    for tag in ("white__cnn__0", "mix__cnn__0", "mix__cnn_ctx__0"):
        path = out / "models" / f"{tag}.pt"
        if not path.exists():
            continue
        m = NPE.load(path)
        samp = m.sample(cs, cfg["n_samples"])
        score = np.abs(samp.mean(1) - cd.u) / samp.std(1)
        q = np.quantile(score, np.ceil((N_CAL + 1) * 0.95) / N_CAL, axis=0)
        for name, (_, _, tic) in tests.items():
            r = pd.read_parquet(out / "results" / f"{tag}__{name}.parquet")
            for j, p in enumerate(S.NAMES):
                hit = (np.abs(r[f"mean_{p}"] - r[f"u_{p}"]) <= q[j] * r[f"sd_{p}"]).to_numpy(float)
                lo, hi = C.bootstrap_mean(hit, tic, 300)
                rows.append(
                    {
                        "base": tag, "test": name, "param": p, "q": q[j],
                        "coverage": hit.mean(), "cov_lo": lo, "cov_hi": hi,
                        "half_width": np.median(q[j] * r[f"sd_{p}"]) * (S.HI[j] - S.LO[j]),
                    }
                )  # fmt: skip
    pd.DataFrame(rows).to_csv(out / "conformal.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    main(ap.parse_args().config)
