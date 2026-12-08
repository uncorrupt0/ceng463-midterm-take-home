"""Persisted train/validation/test splits with a guard on the test set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.model_selection import train_test_split

from ceng463 import config


class TestSetLockedError(RuntimeError):
    """Raised when the test set is requested before the models are frozen."""

    __test__ = False  # not a pytest test class despite the name


# Number of times this process has been handed test rows. The development notebooks assert
# that it is still zero, which stays meaningful after the freeze record exists.
_test_reads: list[int] = [0]


def count_test_reads() -> int:
    """Return how many times the test partition has been returned in this process."""
    return _test_reads[0]


def make_three_way_split(
    n_rows: int, strata: ArrayLike | None, seed: int = config.SEED
) -> dict[str, list[int]]:
    """Split row positions into 64/16/20 training/validation/test sets.

    The development rows (80%) are first separated from the test rows (20%);
    the development rows are then divided 80/20 into training and validation.

    Parameters
    ----------
    n_rows : int
        Number of rows in the dataset.
    strata : array-like or None
        Stratification labels, one per row. ``None`` gives ordinary random
        sampling, used only for the comparison with stratified sampling.
    seed : int
        Seed of both splitting steps.

    Returns
    -------
    dict[str, list[int]]
        Sorted row positions under the keys ``train``, ``val`` and ``test``.

    """
    positions = np.arange(n_rows)
    labels = None if strata is None else np.asarray(strata)
    development, test = train_test_split(
        positions, test_size=config.TEST_FRACTION, stratify=labels, random_state=seed
    )
    train, validation = train_test_split(
        development,
        test_size=config.VALIDATION_FRACTION,
        stratify=None if labels is None else labels[development],
        random_state=seed,
    )
    return {
        "train": sorted(train.tolist()),
        "val": sorted(validation.tolist()),
        "test": sorted(test.tolist()),
    }


def ames_strata(sale_price: pd.Series) -> np.ndarray:
    """Return decile labels of the sale price, used only to stratify the split."""
    strata = pd.qcut(sale_price, config.AMES_STRATA_QUANTILES, labels=False, duplicates="drop")
    if strata.nunique() != config.AMES_STRATA_QUANTILES:
        msg = "sale-price deciles collapsed; the stratification would be coarser than documented"
        raise ValueError(msg)
    return strata.to_numpy()


def write_split_indices(dataset: str, indices: dict[str, list[int]]) -> Path:
    """Persist the row positions of every partition for later notebooks."""
    config.DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    path = config.DATA_SPLITS / f"{dataset}_splits.json"
    path.write_text(json.dumps(indices), encoding="utf-8")
    return path


def load_split_indices(dataset: str) -> dict[str, np.ndarray]:
    """Return the persisted row positions for ``train``, ``val`` and ``test``."""
    path = config.DATA_SPLITS / f"{dataset}_splits.json"
    with path.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    return {name: np.asarray(indices, dtype=int) for name, indices in raw.items()}


def get_partition(
    frame: pd.DataFrame, dataset: str, partition: str, *, allow_test: bool = False
) -> pd.DataFrame:
    """Return one partition of ``frame``.

    The test partition is returned only when ``allow_test`` is true and the
    freeze record ``artifacts/freeze.json`` exists, so that no development
    step can read test rows by accident.

    Raises
    ------
    TestSetLockedError
        If the test set is requested without ``allow_test`` or before the
        freeze record has been written.

    """
    if partition == "test":
        freeze_record = Path(config.ARTIFACTS / "freeze.json")
        if not allow_test or not freeze_record.exists():
            msg = "The test set is locked until the candidates are frozen."
            raise TestSetLockedError(msg)
        _test_reads[0] += 1
    indices = load_split_indices(dataset)[partition]
    return frame.iloc[indices]
