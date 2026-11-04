"""The noise bank: cleaned star-sectors, quality statistics, labels and the split.

The train/test split is a hash of the TIC number. A star is on one side forever, no
matter how many sectors it has or how many stars are added later.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from exosbi import paths
from exosbi.data import catalog
from exosbi.data.lightcurves import N_CAD

TEST_FRACTION = 0.4
MAX_SIGMA = 0.01  # beyond this a 2-minute cadence is too noisy to find small planets
HOUR = 30  # cadences


def in_test(tic) -> np.ndarray:
    h = (np.asarray(tic, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    return h.astype(float) / 2**32 < TEST_FRACTION


def binned(flux, mask, size: int):
    n = N_CAD // size
    m = mask[: n * size].reshape(n, size)
    f = np.where(m, flux[: n * size].reshape(n, size), 0.0)
    cnt = m.sum(1)
    good = cnt > size / 2
    return f.sum(1)[good] / cnt[good], cnt[good]


def star_statistics(flux, mask, sigma) -> dict:
    """Simple numbers used to call a star quiet, active or contaminated."""
    hb, cnt = binned(flux, mask, HOUR)
    expect = sigma / np.sqrt(np.median(cnt))
    local = np.median(np.abs(np.diff(hb))) * 1.4826 / np.sqrt(2)
    kernel = 13  # hours; eclipses and flares are short compared with this
    pad = np.pad(hb, kernel // 2, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, kernel), axis=1)
    r = (hb - med) / max(local, expect)
    d = np.diff(flux)[mask[1:] & mask[:-1]]
    d = d / (1.4826 * np.median(np.abs(d)) + 1e-12)
    return {
        "var_ratio": float((np.quantile(hb, 0.975) - np.quantile(hb, 0.025)) / (3.92 * expect)),
        "hour_ratio": float(local / expect),
        "dip": float(-r.min()),
        "spike": float(r.max()),
        "jumps": float(np.mean(np.abs(d) > 5)),
    }


def build_manifest() -> pd.DataFrame:
    """One row per downloaded star-sector, with provenance and quality statistics."""
    hosts = catalog.known_transit_hosts()
    rows = []
    for f in sorted(paths.LIGHTCURVES.glob("s*/*.npz")):
        if ".tmp" in f.name:
            continue
        with np.load(f) as z:
            meta = {k: z[k].item() for k in z.files if k not in ("flux", "mask")}
            stats = star_statistics(z["flux"], z["mask"], meta["sigma_p2p"])
        rows.append({**meta, **stats, "path": str(f.relative_to(paths.HOME)).replace("\\", "/")})
    df = pd.DataFrame(rows)
    df["host"] = df.tic.isin(hosts)
    df["split"] = np.where(in_test(df.tic), "test", "train")
    df["label"] = label(df)
    df.to_parquet(paths.ensure(paths.CATALOG) / "manifest.parquet")
    return df


def label(df: pd.DataFrame) -> np.ndarray:
    """quiet / active / eclipse-like, by fixed cuts on the whole light curve.

    The cuts never look at inference results. Deep isolated dips are most likely
    eclipses, which are a different problem from stellar noise and are left out.
    """
    quiet = (df.var_ratio < 2.5) & (df.hour_ratio < 1.5) & (df.spike < 8)
    out = np.where(quiet, "quiet", "active")
    out = np.where(df.dip > 12, "eclipse", out)
    return np.where(df.sigma_p2p > MAX_SIGMA, "faint", out)


@dataclass
class Bank:
    flux: np.ndarray
    mask: np.ndarray
    sigma: np.ndarray
    ngood: np.ndarray
    tic: np.ndarray

    def __len__(self):
        return len(self.tic)


def load_bank(manifest: pd.DataFrame, split: str, labels) -> Bank:
    df = manifest[(manifest.split == split) & manifest.label.isin(labels) & ~manifest.host]
    flux = np.zeros((len(df), N_CAD), np.float32)
    mask = np.zeros((len(df), N_CAD), bool)
    for i, p in enumerate(df.path):
        with np.load(paths.HOME / p) as z:
            flux[i], mask[i] = z["flux"], z["mask"]
    # same estimator as the pipeline, so sigma means the same thing everywhere
    sigma = np.empty(len(df))
    for i in range(len(df)):
        d = np.abs(np.diff(flux[i])[mask[i, 1:] & mask[i, :-1]])
        sigma[i] = d.mean() * np.sqrt(np.pi) / 2
    return Bank(flux, mask, sigma, mask.sum(1), df.tic.to_numpy())


def to_parquet(manifest: pd.DataFrame, shard: int = 256) -> None:
    """Columnar copy of the processed light curves, for sharing and bulk reads."""
    out = paths.ensure(paths.HOME / "parquet")
    for s, start in enumerate(range(0, len(manifest), shard)):
        part = manifest.iloc[start : start + shard]
        rec = []
        for p in part.path:
            with np.load(paths.HOME / p) as z:
                rec.append((z["flux"].astype(np.float32), np.packbits(z["mask"]).tobytes()))
        tbl = pd.DataFrame({"tic": part.tic.to_numpy(), "sector": part.sector.to_numpy()})
        tbl["flux"] = [r[0] for r in rec]
        tbl["mask"] = [r[1] for r in rec]
        tbl.to_parquet(out / f"lc-{s:04d}.parquet", compression="zstd")
