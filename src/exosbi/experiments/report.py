"""Tables and figures from the per-observation results of a grid run.

python -m exosbi.experiments.report configs/grid.yaml
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import TwoSlopeNorm

from exosbi import paths
from exosbi.diagnostics import calibration as C
from exosbi.plotting import style
from exosbi.simulators.simulate import HI, LO, NAMES

SHOW = {"log10k": "radius ratio", "bfrac": "impact parameter", "log10rho": "stellar density"}
PRETTY = {
    "white": "white", "granulation": "granulation", "systematics": "systematics",
    "flares": "flares", "real_quiet": "real, quiet", "real_active": "real, active",
    "real_all": "real, quiet+active", "mix": "mixture",
    "mix_no_granulation": "mixture, no granul.", "mix_no_systematics": "mixture, no syst.",
    "mix_no_flares": "mixture, no flares",
}  # fmt: skip


def load(run: str) -> pd.DataFrame:
    out = []
    for f in sorted((paths.RUNS / run / "results").glob("*.parquet")):
        train, net, seed, test = f.stem.split("__")
        out.append(pd.read_parquet(f).assign(train=train, net=net, seed=int(seed), test=test))
    return pd.concat(out, ignore_index=True)


def cells(df: pd.DataFrame, level: float = 0.95, n_boot: int = 300) -> pd.DataFrame:
    """One row per (train, network, test, parameter), intervals by resampling stars."""
    rows = []
    for (train, net, test), g in df.groupby(["train", "net", "test"]):
        for j, p in enumerate(NAMES):
            err = (g[f"mean_{p}"] - g[f"u_{p}"]).to_numpy()
            sd = g[f"sd_{p}"].to_numpy()
            rank = g[f"rank_{p}"].to_numpy()
            miss = (np.abs(rank - 0.5) > level / 2).astype(float)
            lo, hi = C.bootstrap_mean(miss, g["tic"].to_numpy(), n_boot)
            span = HI[j] - LO[j]
            rows.append(
                {
                    "train": train, "net": net, "test": test, "param": p, "n": len(g),
                    "stars": g["tic"].nunique(),
                    "coverage": 1 - miss.mean(), "cov_lo": 1 - hi, "cov_hi": 1 - lo,
                    "bias": err.mean() * span, "rmse": np.sqrt((err**2).mean()) * span,
                    "median_abs_err": np.median(np.abs(err)) * span,
                    "width": np.median(sd) * span,
                    "zrms": np.sqrt(((err / np.maximum(sd, 1e-9)) ** 2).mean()),
                    "tarp_ks": C.ks_uniform(g["tarp"].to_numpy()),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def heatmap(tab: pd.DataFrame, net: str, trains, tests, path) -> None:
    """Coverage of the 95% interval, one panel per parameter."""
    style.use()
    fig, axes = plt.subplots(
        1, len(SHOW), figsize=(4.0 * len(SHOW) + 1.2, 0.42 * len(trains) + 1.6)
    )
    norm = TwoSlopeNorm(vcenter=95, vmin=60, vmax=100)
    for ax, (p, title) in zip(axes, SHOW.items(), strict=True):
        t = tab[(tab.net == net) & (tab.param == p)]
        m = 100 * t.pivot(index="train", columns="test", values="coverage").reindex(trains)[tests]
        im = ax.imshow(m, cmap=style.DIV.reversed(), norm=norm, aspect="auto")
        for i in range(len(trains)):
            for j in range(len(tests)):
                v = m.to_numpy()[i, j]
                if np.isfinite(v):
                    dark = v < 72
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                            color="white" if dark else style.INK, fontsize=8)  # fmt: skip
        ax.set_title(title)
        ax.set_xticks(range(len(tests)), [PRETTY[x] for x in tests], rotation=40, ha="right")
        ax.set_yticks(range(len(trains)), [PRETTY[x] for x in trains] if ax is axes[0] else [])
        ax.grid(False)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(tests)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(trains)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
    axes[0].set_ylabel("trained on")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("% of 95% intervals containing the truth\n(red: overconfident)")
    cb.outline.set_visible(False)
    style.save(fig, path)


def coverage_lines(df: pd.DataFrame, methods: dict, test: str, param: str, ax) -> None:
    levels = np.linspace(0.02, 0.99, 50)
    ax.plot([0, 1], [0, 1], color=style.INK2, lw=1, ls=":")
    for (label, (train, net)), col in zip(methods.items(), style.SERIES, strict=False):
        g = df[(df.train == train) & (df.net == net) & (df.test == test)]
        if len(g) == 0:
            continue
        r = np.abs(g[f"rank_{param}"].to_numpy() - 0.5) * 2
        hit = (r[:, None] <= levels).astype(float)
        lo, hi = C.bootstrap_mean(hit, g["tic"].to_numpy(), 200)
        ax.fill_between(levels, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(levels, hit.mean(0), color=col, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="nominal coverage", ylabel="actual coverage")


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    df = load(cfg["name"])
    out = paths.ensure(paths.RUNS / cfg["name"] / "report")
    tab = cells(df)
    tab.to_csv(out / "cells.csv", index=False)
    tests = [t for t in cfg["tests"] if t in set(df.test)]
    for net in sorted(set(df.net)):
        trains = [t for t in cfg["trains"] if t in set(df[df.net == net].train)]
        heatmap(tab, net, trains, tests, out / f"coverage_{net}.png")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        k = tab[tab.param == "log10k"]
        for net in sorted(set(k.net)):
            print(f"\n{net}: coverage of the 95% interval, radius ratio")
            t = k[k.net == net]
            print((100 * t.pivot(index="train", columns="test", values="coverage"))[tests].round(1))
            print("rmse (dex)")
            print(t.pivot(index="train", columns="test", values="rmse")[tests].round(4))
            print("median posterior sd (dex)")
            print(t.pivot(index="train", columns="test", values="width")[tests].round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    main(ap.parse_args().config)
