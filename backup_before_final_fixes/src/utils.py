"""Shared helpers: logging, file lookup, column aliasing, haversine."""
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config


class MissingInputError(FileNotFoundError):
    """A prepared input file or required column is unavailable (message is user-friendly)."""


def setup_logging(name: str = "app") -> logging.Logger:
    """Technical details go to outputs/logs/app.log; users see short messages only."""
    config.ensure_dirs()
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(config.LOGS_DIR / "app.log")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(fh)
        logger.propagate = False
    return logger


def search_dirs() -> List[Path]:
    return [config.PREPARED_DIR] + list(config.EXTRA_SEARCH_DIRS)


def find_prepared_file(key: str, required: bool = True) -> Optional[Path]:
    """Locate a prepared file by logical name (see config.FILE_CANDIDATES)."""
    names = config.FILE_CANDIDATES[key]
    for d in search_dirs():
        for n in names:
            p = Path(d) / n
            if p.exists():
                return p
    if required:
        raise MissingInputError(
            f"Prepared input '{names[0]}' was not found. Put it in {config.PREPARED_DIR} "
            f"(or set the PREPARED_DIR environment variable). Looked for: {', '.join(names)}.")
    return None


def apply_aliases(df: pd.DataFrame, aliases: Dict[str, List[str]], required: List[str],
                  what: str) -> pd.DataFrame:
    """Rename columns to the standard names; raise a clear error if a required one is absent."""
    rename, missing = {}, []
    for std, cands in aliases.items():
        hit = next((c for c in cands if c in df.columns), None)
        if hit is not None:
            if hit != std:
                rename[hit] = std
        elif std in required:
            missing.append(f"{std} (accepted names: {', '.join(cands)})")
    if missing:
        raise MissingInputError(f"{what} is missing required column(s): " + "; ".join(missing))
    return df.rename(columns=rename)


def haversine_m(lat1, lng1, lat2, lng2):
    """Great-circle (straight-line) distance in metres. NOT road distance."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def fmt_seconds(s: Optional[float]) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "n/a"
    s = int(round(s))
    return f"{s // 3600}h {(s % 3600) // 60}m {s % 60}s" if s >= 3600 else f"{s // 60}m {s % 60}s"
