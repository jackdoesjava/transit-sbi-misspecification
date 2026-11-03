"""Download a random sample of 2-minute stars (the noise bank) or known-planet hosts."""

import argparse

import numpy as np

from exosbi import paths
from exosbi.data import catalog
from exosbi.data import lightcurves as lc

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["random", "planets"])
ap.add_argument("--sectors", type=int, nargs="+", default=[5, 21, 33, 47, 61, 75])
ap.add_argument("--per-sector", type=int, default=250)
ap.add_argument("--max-planets", type=int, default=150)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=12)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
targets = []
if a.kind == "random":
    hosts = catalog.known_transit_hosts()
    seen: set[int] = set()
    for s in a.sectors:
        pool = [t for t in lc.sector_targets(s) if t.tic not in hosts and t.tic not in seen]
        pick = [pool[i] for i in rng.choice(len(pool), a.per_sector, replace=False)]
        seen |= {t.tic for t in pick}
        targets += pick
else:
    ps = catalog.planet_table()
    ok = ps.dropna(subset=["pl_imppar", "pl_ratrorerr1", "pl_tranmid", "pl_trandur", "tic"])
    ok = ok[(ok.pl_orbper < 13) & (ok.sy_tmag < 12.5)]
    keep = set(ok.tic.astype(int))
    first: dict[int, lc.Target] = {}
    for s in a.sectors:
        for t in lc.sector_targets(s):
            if t.tic in keep:
                first.setdefault(t.tic, t)
    targets = sorted(first.values(), key=lambda t: t.tic)
    if len(targets) > a.max_planets:
        pick = sorted(rng.choice(len(targets), a.max_planets, replace=False))
        targets = [targets[i] for i in pick]

# interleave sectors so an interrupted run is still a fair sample
targets = [targets[i] for i in rng.permutation(len(targets))]
print(f"{len(targets)} targets", flush=True)
log = lc.download(targets, a.workers)
print(log.status.str.split(":").str[0].value_counts().to_string())
log.to_parquet(paths.ensure(paths.CATALOG) / f"download_{a.kind}.parquet")
