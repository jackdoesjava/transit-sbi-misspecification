"""The train-noise x test-noise grid.

    python -m exosbi.experiments.grid configs/grid.yaml

Each stage writes to disk and is skipped if its output exists: bank, simulations,
trained networks, per-observation results. Delete a file to redo that stage.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from exosbi import paths
from exosbi.data import bank as B
from exosbi.diagnostics import calibration as C
from exosbi.simulators import simulate as S

LEVELS = np.linspace(0.05, 0.95, 19)


def source_hash() -> str:
    """Hash of the package source, recorded with every result."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parents[1].rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def log_run(out: Path, cfg: dict, extra: dict) -> None:
    import jax
    import torch

    info = {
        "config": cfg,
        "source": source_hash(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "jax": jax.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    (out / "run.json").write_text(json.dumps(info, indent=1, default=str))


def get_bank(split: str, labels: tuple[str, ...]) -> B.Bank:
    man = pd.read_parquet(paths.CATALOG / "manifest.parquet")
    return B.load_bank(man, split, labels)


def make_sims(name: str, noise: list[str], bank: B.Bank, n: int, seed: int, out: Path):
    """Simulate n observations, split equally over the noise models listed."""
    f = out / f"{name}.npz"
    if not f.exists():
        parts = []
        for i, model in enumerate(noise):
            m = n // len(noise)
            t = time.time()
            d = S.draw_design(seed + 1000 * i, m, bank.sigma, bank.ngood)
            s = S.simulate(d, model, seed + 1000 * i + 1, bank.flux, bank.mask)
            print(f"  {name}/{model}: {m / (time.time() - t):.0f} sims/s", flush=True)
            parts.append((d, s, np.full(m, i)))
        d = S.Design(*(np.concatenate(v) for v in zip(*(p[0] for p in parts), strict=True)))
        s = S.Sims(*(np.concatenate(v) for v in zip(*(p[1] for p in parts), strict=True)))
        tmp = f.with_suffix(".tmp.npz")
        np.savez(
            tmp, **d._asdict(), **{f"x_{k}": v for k, v in s._asdict().items()},
            model=np.concatenate([p[2] for p in parts]), tic=bank.tic[d.star],
        )  # fmt: skip
        tmp.replace(f)
    with np.load(f) as z:
        d = S.Design(*(z[k] for k in S.Design._fields))
        s = S.Sims(*(z[f"x_{k}"] for k in S.Sims._fields))
        return d, s, z["tic"]


def mixture(sets, n: int):
    """Equal parts of several simulated sets, n rows in total."""
    m = n // len(sets)
    cut = [(S.Design(*(v[:m] for v in d)), S.Sims(*(v[:m] for v in s)), t[:m]) for d, s, t in sets]
    d = S.Design(*(np.concatenate(v) for v in zip(*(c[0] for c in cut), strict=True)))
    s = S.Sims(*(np.concatenate(v) for v in zip(*(c[1] for c in cut), strict=True)))
    return d, s, np.concatenate([c[2] for c in cut])


def evaluate(method, d: S.Design, s: S.Sims, tic, n_samples: int, seed: int) -> pd.DataFrame:
    """Per-observation results; everything later is a groupby on this table."""
    t = time.time()
    samp = method.sample(s, n_samples, seed)
    latency = (time.time() - t) / len(d.u)
    r = C.ranks(d.u, samp)
    mean, sd = samp.mean(1), samp.std(1)
    rng = np.random.default_rng(seed)
    ref = C.tarp_references(np.asarray(s.ctx)[:, [0, 1, 4]], 6, rng)
    df = pd.DataFrame(
        {"tic": tic, "snr": d.snr, "sigma": d.sigma, "period": d.period, "t_ref": d.t_ref}
    )
    df["tarp"] = C.tarp(d.u, samp, ref)
    df["latency"] = latency
    for j, p in enumerate(S.NAMES):
        df[f"u_{p}"], df[f"mean_{p}"], df[f"sd_{p}"], df[f"rank_{p}"] = (
            d.u[:, j], mean[:, j], sd[:, j], r[:, j],
        )  # fmt: skip
    return df


def main(cfg_path: str, stage: str = "all") -> None:
    from exosbi.inference.npe import NPE, Config

    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out = paths.ensure(paths.RUNS / cfg["name"])
    sims = paths.ensure(out / "sims")
    models, results = paths.ensure(out / "models"), paths.ensure(out / "results")
    banks = {
        "train": get_bank("train", ("quiet",)),
        "train_all": get_bank("train", ("quiet", "active")),
        "test": get_bank("test", ("quiet",)),
        "test_active": get_bank("test", ("active",)),
    }
    print({k: len(v) for k, v in banks.items()}, flush=True)
    log_run(out, cfg, {"bank_sizes": {k: len(v) for k, v in banks.items()}})

    tests = {
        name: make_sims(
            f"test_{name}", t["noise"], banks[t["bank"]], cfg["n_test"], t["seed"], sims
        )
        for name, t in cfg["tests"].items()
    }
    trains = {}
    for name, t in cfg["trains"].items():
        if "from" in t:  # a mixture of sets that already exist
            trains[name] = mixture([trains[k] for k in t["from"]], cfg["n_train"])
        else:
            trains[name] = make_sims(
                f"train_{name}", t["noise"], banks[t["bank"]], cfg["n_train"], t["seed"], sims
            )
    if stage == "sims":
        return
    for name, (d, s, _) in trains.items():
        for variant, net in cfg["networks"].items():
            if name in net.get("skip", []):
                continue
            net = {k: v for k, v in net.items() if k != "skip"}
            for seed in cfg["seeds"]:
                tag = f"{name}__{variant}__{seed}"
                path = models / f"{tag}.pt"
                if not path.exists():
                    t0 = time.time()
                    print(tag, flush=True)
                    m = NPE(Config(**net, seed=seed)).fit(d.u, s)
                    m.save(path)
                    print(f"  {time.time() - t0:.0f} s", flush=True)
                m = None
                for test, (dt, st, tic) in tests.items():
                    f = results / f"{tag}__{test}.parquet"
                    if f.exists():
                        continue
                    m = m or NPE.load(path)
                    evaluate(m, dt, st, tic, cfg["n_samples"], 0).to_parquet(f)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stage", choices=["sims", "all"], default="all")
    a = ap.parse_args()
    main(a.config, a.stage)
