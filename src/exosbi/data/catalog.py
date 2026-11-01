"""Planet and candidate catalogues from the NASA Exoplanet Archive."""

import io

import pandas as pd
import requests

from exosbi import paths

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

TOI_QUERY = """
select toi, tid, tfopwg_disp, pl_orbper, pl_tranmid, pl_trandurh, pl_trandep,
       pl_rade, st_rad, st_teff, st_logg, st_tmag
from toi
"""

# One row per (planet, reference). The table keeps every published parameter set,
# so which reference to trust is decided later and explicitly.
PS_QUERY = """
select pl_name, hostname, tic_id, default_flag, pl_refname, pl_orbper, pl_tranmid, pl_trandur,
       pl_ratror, pl_ratrorerr1, pl_ratrorerr2,
       pl_imppar, pl_impparerr1, pl_impparerr2,
       pl_ratdor, pl_ratdorerr1, pl_ratdorerr2,
       pl_orbeccen, pl_rade, pl_radeerr1, pl_radeerr2, sy_tmag,
       st_rad, st_raderr1, st_raderr2, st_dens, st_teff, sy_pnum
from ps where tran_flag = 1 and pl_ratror is not null
"""


def _tap(query: str, name: str, refresh: bool) -> pd.DataFrame:
    path = paths.ensure(paths.CATALOG) / f"{name}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    r = requests.get(TAP, params={"query": " ".join(query.split()), "format": "csv"}, timeout=300)
    r.raise_for_status()
    if r.text.lstrip().startswith("<"):  # TAP reports errors as XML with status 200
        raise RuntimeError(f"TAP error: {r.text[:500]}")
    df = pd.read_csv(io.StringIO(r.text))
    df.to_parquet(path)
    return df


def toi_table(refresh: bool = False) -> pd.DataFrame:
    return _tap(TOI_QUERY, "toi", refresh)


def planet_table(refresh: bool = False) -> pd.DataFrame:
    df = _tap(PS_QUERY, "planets", refresh)
    df["tic"] = pd.to_numeric(df["tic_id"].astype(str).str.replace("TIC", ""), errors="coerce")
    return df


def known_transit_hosts() -> set[int]:
    """TICs that must never enter the noise bank: every TOI and every transiting host."""
    toi = set(toi_table()["tid"].dropna().astype(int))
    ps = set(planet_table()["tic"].dropna().astype(int))
    return toi | ps
