"""Download and clean TESS 2-minute SPOC light curves.

Every star-sector becomes one small .npz on a regular cadence grid. The .npz
is written atomically and existing ones are skipped, so a run can be stopped
and restarted at any point.
"""

import hashlib
import io
import os
import re
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from exosbi import paths

N_CAD = 20736  # fixed grid length: longer than any sector, and 2^8 * 3^4 for the FFT
CADENCE_DAYS = 120.0 / 86400.0
QUALITY_MASK = 0b0101001010111111  # bits recommended in the TESS archive manual
SCRIPT_URL = (
    "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{}_lc.sh"
)
S3 = "https://stpubdata.s3.us-east-1.amazonaws.com/tess/public/tid"
MAST = "https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/{}"
NAME_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d{4}-s_lc\.fits")


@dataclass(frozen=True)
class Target:
    tic: int
    sector: int
    filename: str

    @property
    def s3_url(self) -> str:
        t = f"{self.tic:016d}"
        return f"{S3}/s{self.sector:04d}/{t[:4]}/{t[4:8]}/{t[8:12]}/{t[12:]}/{self.filename}"

    @property
    def out(self) -> Path:
        return paths.LIGHTCURVES / f"s{self.sector:04d}" / f"{self.tic:016d}.npz"


def sector_targets(sector: int) -> list[Target]:
    """Every 2-minute target SPOC processed in a sector (cached list)."""
    cache = paths.ensure(paths.CATALOG) / f"sector_{sector:04d}.txt"
    if not cache.exists():
        r = requests.get(SCRIPT_URL.format(sector), timeout=120)
        r.raise_for_status()
        cache.write_text("\n".join(sorted({m.group(0) for m in NAME_RE.finditer(r.text)})))
    out = []
    for name in cache.read_text().split():
        m = NAME_RE.fullmatch(name)
        if m:
            out.append(Target(int(m.group(2)), int(m.group(1)), name))
    return out


def clean(raw: bytes) -> dict:
    """FITS bytes to arrays on a regular cadence grid, plus header metadata.

    Only quality-flagged and non-finite cadences are dropped here. Sigma clipping
    and detrending belong to the folding pipeline, because simulations have to go
    through them too.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(io.BytesIO(raw), memmap=False) as h:
            d, h0, h1 = h[1].data, h[0].header, h[1].header
            time = np.asarray(d["TIME"], float)
            flux = np.asarray(d["PDCSAP_FLUX"], float)
            err = np.asarray(d["PDCSAP_FLUX_ERR"], float)
            quality = np.asarray(d["QUALITY"], int)
            cad = np.asarray(d["CADENCENO"], int)
    good = np.isfinite(time) & np.isfinite(flux) & ((quality & QUALITY_MASK) == 0)
    idx = cad - cad[0]
    good &= (idx >= 0) & (idx < N_CAD)
    if good.sum() < 5000:
        raise ValueError(f"only {good.sum()} good cadences")
    med = np.median(flux[good])
    if not med > 0:
        raise ValueError("non-positive median flux")

    grid = np.zeros(N_CAD, np.float32)
    mask = np.zeros(N_CAD, bool)
    grid[idx[good]] = flux[good] / med - 1.0
    mask[idx[good]] = True
    # Barycentric times are almost, not exactly, two minutes apart: keep a linear map.
    dt, t0 = np.polyfit(idx[good], time[good], 1)
    resid = time[good] - (t0 + dt * idx[good])

    def get(hdr, key):
        v = hdr.get(key)
        return float(v) if isinstance(v, (int, float)) else np.nan

    f = grid[mask]
    d1 = np.diff(grid)[mask[1:] & mask[:-1]]
    return {
        "flux": grid,
        "mask": mask,
        "t0": t0,
        "dt": dt,
        "time_resid_s": float(np.abs(resid).max() * 86400),
        "sigma_p2p": 1.4826 * float(np.median(np.abs(d1 - np.median(d1)))) / np.sqrt(2),
        "sigma_pipe": float(np.nanmedian(err[good]) / med),
        "rms": float(np.std(f)),
        "n_good": int(mask.sum()),
        "tmag": get(h0, "TESSMAG"),
        "teff": get(h0, "TEFF"),
        "radius": get(h0, "RADIUS"),
        "logg": get(h0, "LOGG"),
        "camera": get(h0, "CAMERA"),
        "ccd": get(h0, "CCD"),
        "crowdsap": get(h1, "CROWDSAP"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fetch(target: Target, retries: int = 3) -> bytes:
    last: Exception | None = None
    for i in range(retries):
        url = target.s3_url if i < retries - 1 else MAST.format(target.filename)
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            if int(r.headers.get("Content-Length", len(r.content))) != len(r.content):
                raise OSError("truncated download")
            return r.content
        except (requests.RequestException, OSError) as exc:
            last = exc
    raise RuntimeError(f"{target.filename}: {last}")


def process(target: Target) -> str:
    if target.out.exists():
        return "cached"
    try:
        rec = clean(fetch(target))
    except ValueError as exc:
        return f"rejected: {exc}"
    paths.ensure(target.out.parent)
    # suffix must end in .npz, otherwise numpy appends it and the rename misses the file
    tmp = target.out.with_suffix(f".{os.getpid()}-{threading.get_ident()}.tmp.npz")
    np.savez_compressed(tmp, tic=target.tic, sector=target.sector, filename=target.filename, **rec)
    os.replace(tmp, target.out)
    return "ok"


def download(targets: list[Target], workers: int = 12) -> pd.DataFrame:
    """Download targets in parallel; failures are recorded, not raised."""
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(process, t): t for t in targets}
        for i, job in enumerate(as_completed(jobs), 1):
            t = jobs[job]
            try:
                status = job.result()
            except (RuntimeError, OSError, KeyError, TypeError) as exc:  # carry on with the rest
                status = f"failed: {exc}"
            rows.append((t.tic, t.sector, t.filename, status))
            if i % 25 == 0 or i == len(targets):
                print(f"{i}/{len(targets)}", flush=True)
    return pd.DataFrame(rows, columns=["tic", "sector", "filename", "status"])
