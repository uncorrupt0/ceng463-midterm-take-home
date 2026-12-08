"""Shared fixtures: a small synthetic dataset and the real SUPPORT2 data."""

import numpy as np
import pandas as pd
import pytest

from ceng463 import config, data
from ceng463.config import ColumnRoles

TOY_ROLES = ColumnRoles(
    numeric=("a", "b"),
    binary=("flag",),
    nominal=("group",),
    ordinal=("grade",),
    ordinal_levels={"grade": ("low", "mid", "high")},
)


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """Synthetic frame with missing values in numeric and categorical columns."""
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame(
        {
            "a": rng.normal(10, 3, n),
            "b": rng.exponential(2.0, n),
            "flag": rng.integers(0, 2, n),
            "group": rng.choice(["x", "y", "z"], n),
            "grade": rng.choice(["low", "mid", "high"], n),
        }
    )
    frame.loc[rng.choice(n, 60, replace=False), "a"] = np.nan
    frame.loc[rng.choice(n, 40, replace=False), "grade"] = np.nan
    return frame


@pytest.fixture(scope="session")
def support2() -> pd.DataFrame:
    """The raw SUPPORT2 data, or a skip if it cannot be obtained offline."""
    try:
        return data.load_support2()
    except OSError:
        pytest.skip("SUPPORT2 data are not available offline")


@pytest.fixture(scope="session")
def ames() -> pd.DataFrame:
    """The raw Ames Housing data, or a skip if it cannot be obtained offline."""
    try:
        return data.load_ames()
    except OSError:
        pytest.skip("Ames data are not available offline")


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Redirect split and artifact directories to a temporary location."""
    monkeypatch.setattr(config, "DATA_SPLITS", tmp_path / "splits")
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir()
    return tmp_path
