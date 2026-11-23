"""Neural posterior against NUTS and exact importance weights, white noise only.

python -m exosbi.experiments.reference configs/grid.yaml --n 12
"""

import argparse
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import yaml

from exosbi import paths
from exosbi.experiments import grid as G
from exosbi.inference.mcmc import run_nuts
from exosbi.inference.npe import NPE
from exosbi.robust import tempered as T
from exosbi.simulators import simulate as S

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--n", type=int, default=12)
a = ap.parse_args()
cfg = yaml.safe_load(Path(a.config).read_text())
out = paths.RUNS / cfg["name"]
d, s, tic = G.make_sims("test_white", ["white"], None, 0, 0, out / "sims")
bank = G.get_bank("test", ("quiet",))
npe = NPE.load(out / "models" / "white__cnn__0.pt")

exact, ess = T.tempered_samples(npe, d, s, bank, np.ones(len(tic)), 256)
print("importance weights, white test set: ess of 2048 draws, 5/50/95%:",
      np.quantile(ess, [0.05, 0.5, 0.95]).round(0))  # fmt: skip
npe_s = npe.sample(s, 256)
for j, p in enumerate(S.NAMES):
    sd = exact[:, :, j].std(1)
    shift = (npe_s[:, :, j].mean(1) - exact[:, :, j].mean(1)) / sd
    ratio = npe_s[:, :, j].std(1) / sd
    print(f"  {p:9s} mean shift {np.median(np.abs(shift)):.2f} sd (median abs), "
          f"width ratio {np.median(ratio):.3f}")  # fmt: skip

obs = T.rebuild_obs(d, s, bank)
pick = np.argsort(d.snr)[np.linspace(50, len(tic) - 50, a.n).astype(int)]
rows = []
for i in pick:
    t = time.time()
    u, rhat, div = run_nuts(jax.tree.map(lambda v, i=i: v[i], obs), seed=int(i))
    rows.append(
        {"i": i, "snr": d.snr[i], "rhat": rhat, "div": div, "sec": time.time() - t, "ess": ess[i]}
    )
    for j, p in enumerate(S.NAMES):
        rows[-1][f"z_npe_{p}"] = (npe_s[i, :, j].mean() - u[:, j].mean()) / u[:, j].std()
        rows[-1][f"r_npe_{p}"] = npe_s[i, :, j].std() / u[:, j].std()
        rows[-1][f"z_is_{p}"] = (exact[i, :, j].mean() - u[:, j].mean()) / u[:, j].std()
        rows[-1][f"r_is_{p}"] = exact[i, :, j].std() / u[:, j].std()
    print({k: round(float(v), 2) for k, v in rows[-1].items() if k in
           ("snr", "rhat", "div", "sec", "ess", "z_npe_log10k", "r_npe_log10k", "z_is_log10k",
            "r_is_log10k", "z_npe_bfrac", "r_npe_bfrac", "z_is_bfrac", "r_is_bfrac")}, flush=True)  # fmt: skip  # noqa: E501
df = pd.DataFrame(rows)
df.to_csv(out / "reference.csv", index=False)
print(df.filter(regex="^[zr]_").agg(["mean", "std"]).T.round(2).to_string())
