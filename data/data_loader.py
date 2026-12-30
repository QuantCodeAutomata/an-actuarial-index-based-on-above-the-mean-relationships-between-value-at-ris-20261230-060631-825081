"""Danish fire insurance losses (``danishuni``) from the CASdatasets R package.

The file is downloaded from the package repository at a pinned commit and cached
outside the repository; it holds the inflation-adjusted losses of 1980-1990 in
millions of Danish kroner analysed in paper Section 7.
"""

import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd
import rdata
import requests

COMMIT = "a609b07b3a72acde087e2aba54544f5ad30fbb79"
URL = f"https://raw.githubusercontent.com/dutangc/CASdatasets/{COMMIT}/data/danishuni.rda"
CACHE_DIR = Path(tempfile.gettempdir()) / "theta_index_data"
EXPECTED_ROWS = 2167  # paper Section 7


class DataLoadError(RuntimeError):
    """The dataset could not be downloaded or does not have the expected content."""


def _download(path: Path) -> None:
    response = requests.get(URL, timeout=60)
    if response.status_code != 200:
        raise DataLoadError(f"download of danishuni failed: HTTP {response.status_code}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.part")
    temporary.write_bytes(response.content)
    temporary.replace(path)


def load_danish_fire() -> pd.DataFrame:
    """Columns ``date`` (datetime) and ``loss`` (million DKK), in date order."""
    path = CACHE_DIR / f"danishuni_{COMMIT[:12]}.rda"
    if not path.exists():
        _download(path)
    # R stores dates as days since 1970-01-01.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor")
        raw = rdata.read_rda(str(path))["danishuni"]
    if not {"Date", "Loss"} <= set(raw.columns):
        raise DataLoadError(f"unexpected columns: {list(raw.columns)}")
    table = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"].to_numpy(), unit="D"),
        "loss": raw["Loss"].to_numpy(dtype=float),
    })
    if len(table) != EXPECTED_ROWS or not (table["loss"] > 0).all():
        raise DataLoadError(f"expected {EXPECTED_ROWS} positive losses, got {len(table)} rows")
    return table.sort_values("date", ignore_index=True)
