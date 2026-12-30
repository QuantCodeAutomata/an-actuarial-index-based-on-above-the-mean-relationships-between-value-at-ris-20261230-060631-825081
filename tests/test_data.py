"""Danish fire dataset and simulated samples."""

import numpy as np
import pandas as pd
import pytest

from data import generate_synthetic


def test_danish_dataset_matches_paper_description(danish: pd.DataFrame) -> None:
    assert len(danish) == 2167
    assert list(danish.columns) == ["date", "loss"]
    assert danish["date"].is_monotonic_increasing
    assert (danish["date"].dt.year.min(), danish["date"].dt.year.max()) == (1980, 1990)
    assert (danish["loss"] > 0).all()
    assert danish["loss"].median() < danish["loss"].mean() < danish["loss"].max()


def test_simulation_is_reproducible() -> None:
    first = generate_synthetic.iid_sample(np.random.default_rng(1), "pareto", 2.0, 100)
    second = generate_synthetic.iid_sample(np.random.default_rng(1), "pareto", 2.0, 100)
    assert np.array_equal(first, second)
    with pytest.raises(ValueError):
        generate_synthetic.iid_sample(np.random.default_rng(1), "pareto", 2.0, 0)
