"""Shared fixtures."""

import pandas as pd
import pytest

from data.data_loader import load_danish_fire


@pytest.fixture(scope="session")
def danish() -> pd.DataFrame:
    """Danish fire losses, downloaded once and cached outside the repository."""
    return load_danish_fire()
