"""Where data and results live.

Light curves and checkpoints are kept out of the repository. Set EXOSBI_HOME to
choose the location (default: ~/.exosbi).
"""

import os
from pathlib import Path

HOME = Path(os.environ.get("EXOSBI_HOME", Path.home() / ".exosbi"))
CATALOG = HOME / "catalog"
LIGHTCURVES = HOME / "lightcurves"
SIMS = HOME / "sims"
RUNS = HOME / "runs"


def ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
