"""Saving of aggregate tables, metrics and static figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIGURE_DPI = 150


def _plain(value: object) -> object:
    """NumPy scalars and arrays as JSON-serialisable Python objects."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_table(table: pd.DataFrame, name: str, output_dir: Path = RESULTS_DIR) -> Path:
    """Write a summary table as ``<name>.csv``."""
    if table.empty:
        raise ValueError(f"table {name} is empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.8g")
    return path


def save_metrics(metrics: dict, name: str, output_dir: Path = RESULTS_DIR) -> Path:
    """Write scalar metrics as ``<name>.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.json"
    path.write_text(json.dumps(_plain(metrics), indent=2) + "\n")
    return path


def save_figure(figure: plt.Figure, name: str, output_dir: Path = RESULTS_DIR) -> Path:
    """Write a figure as ``<name>.png`` and close it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path
