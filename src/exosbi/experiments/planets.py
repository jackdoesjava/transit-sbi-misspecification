"""Known planets: one TESS sector, every trained method, compared with published values.

    python -m exosbi.experiments.planets configs/grid.yaml

Published values are a reference, not the truth: most used more data than one sector,
different detrending and different priors, and TESS-based ones share our photons.
"""

import argparse
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import yaml

from exosbi import paths
from exosbi.data import catalog
from exosbi.inference.npe import NPE
from exosbi.simulators import simulate as S
from exosbi.simulators.fold import N_IN, _block_sums, fold
from exosbi.simulators.transit import a_over_rstar

BTJD0 = 2457000.0
METHODS = ("white__cnn__0", "real_all__cnn_ctx__0", "mix__cnn_ctx__0")


def references() -> pd.DataFrame:
    """One published parameter set per planet: the archive default when complete."""
    ps = catalog.planet_table()
    need = ["pl_orbper", "pl_tranmid", "pl_trandur", "pl_ratror", "pl_ratrorerr1", "pl_imppar"]
    ps = ps.dropna(subset=[*need, "tic"])
    ps = ps[ps.pl_ratrorerr1 > 0]
    return ps.sort_values("default_flag", ascending=False).drop_duplicates("pl_name")


@jax.jit
def _snr(flux, mask, dt, period, t0, t_ref):
    fd = fold(flux, mask, dt, period, t0, t_ref)
    n = fd.count[32:64].sum()
    depth = -_block_sums(fd.flux, fd.count, N_IN)[0] / n
    return depth / (fd.sigma * fd.in_var[-1] ** 0.5 / n), depth, fd.n_transits


_observe = jax.jit(S.observe)


def build() -> tuple[pd.DataFrame, S.Sims]:
    man = pd.read_parquet(paths.CATALOG / "manifest.parquet").drop_duplicates("tic")
    ref = references()
    rows, sims = [], []
    for _, m in man[man.host].iterrows():
        with np.load(paths.HOME / m.path) as z:
            flux, mask, t_lc, dt = z["flux"], z["mask"], float(z["t0"]), float(z["dt"])
        for _, p in ref[ref.tic == m.tic].iterrows():
            period, t_ref = p.pl_orbper, p.pl_trandur / 24
            if not (S.P_LO < period < S.P_HI and S.T_LO < t_ref < min(S.T_HI, period / 6)):
                continue
            t0 = p.pl_tranmid - BTJD0 - t_lc
            # old ephemerides drift: recentre on the deepest box within half a duration
            shifts = np.linspace(-0.5, 0.5, 41) * t_ref
            snr = [float(_snr(flux, mask, dt, period, t0 + x, t_ref)[0]) for x in shifts]
            best = shifts[int(np.argmax(snr))]
            s, depth, nt = (float(v) for v in _snr(flux, mask, dt, period, t0 + best, t_ref))
            if not (S.SNR_LO < s < S.SNR_HI and nt >= 2):
                continue
            x = _observe(flux, mask, period, t_ref, t0 + best, dt)
            if not all(np.isfinite(np.asarray(v)).all() for v in x):
                continue
            sims.append(x)
            rho = p.pl_ratdor**3 / float(a_over_rstar(1.0, period)) ** 3 if p.pl_ratdor else np.nan
            rows.append(
                {
                    "planet": p.pl_name, "tic": int(m.tic), "sector": m.sector, "period": period,
                    "t_ref": t_ref, "snr": s, "depth": depth, "n_transits": nt,
                    "shift": best / t_ref,
                    "pnum": p.sy_pnum, "tmag": m.tmag, "label": m.label, "crowdsap": m.crowdsap,
                    "var_ratio": m.var_ratio, "ref": str(p.pl_refname)[:120],
                    "k_pub": p.pl_ratror,
                    "k_err": 0.5 * (abs(p.pl_ratrorerr1) + abs(p.pl_ratrorerr2)),
                    "b_pub": p.pl_imppar, "b_err": p.pl_impparerr1, "rho_pub": rho,
                    "ecc": p.pl_orbeccen,
                }
            )  # fmt: skip
    x = S.Sims(*(np.stack([np.asarray(s[i], np.float32) for s in sims]) for i in range(3)))
    return pd.DataFrame(rows), x


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out = paths.RUNS / cfg["name"]
    tab, x = build()
    print(len(tab), "planets;", tab.label.value_counts().to_dict())
    tab["beta"] = 10.0 ** x.noise[:, 4]
    for tag in METHODS:
        path = out / "models" / f"{tag}.pt"
        if not path.exists():
            continue
        p = S.to_physical(NPE.load(path).sample(x, 1024))
        name = tag.rsplit("__", 1)[0].replace("__", "_")
        k, b = p["k"], p["b"]
        tab[f"k_{name}"], tab[f"ksd_{name}"] = np.median(k, 1), k.std(1)
        tab[f"b_{name}"], tab[f"rho_{name}"] = np.median(b, 1), np.median(p["rho"], 1)
        z = (tab[f"k_{name}"] - tab.k_pub) / np.hypot(tab[f"ksd_{name}"], tab.k_err)
        tab[f"z_{name}"] = z
        width = tab[f"ksd_{name}"] / tab[f"k_{name}"]
        ok = tab.k_pub.between(0.0105, 0.15)
        for lab in ("quiet", "active"):
            g = z[ok & (tab.label == lab)]
            print(
                f"{name:22s} {lab:7s} n={len(g):3d} median z {g.median():+.2f} "
                f"robust sd {1.4826 * (g - g.median()).abs().median():.2f} "
                f"|z|>3: {(g.abs() > 3).mean():.2f} "
                f"median width {100 * width[g.index].median():.1f}%"
            )
    tab.to_csv(out / "planets.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    main(ap.parse_args().config)
