"""The partitions are deterministic, disjoint and the test set is guarded."""

import numpy as np
import pandas as pd
import pytest

from ceng463 import config, data, features, splits


def _labels(n: int = 1000) -> np.ndarray:
    return (np.arange(n) % 4 == 0).astype(int)


def test_split_is_deterministic():
    first = splits.make_three_way_split(1000, _labels(), seed=config.SEED)
    second = splits.make_three_way_split(1000, _labels(), seed=config.SEED)
    assert first == second


def test_partitions_are_disjoint_and_complete():
    parts = splits.make_three_way_split(1000, _labels(), seed=config.SEED)
    train, val, test = (set(parts[name]) for name in ("train", "val", "test"))
    assert train | val | test == set(range(1000))
    assert not (train & val or train & test or val & test)


def test_stratification_keeps_prevalence():
    labels = _labels()
    parts = splits.make_three_way_split(1000, labels, seed=config.SEED)
    for name in ("train", "val", "test"):
        assert labels[parts[name]].mean() == pytest.approx(labels.mean(), abs=0.01)


def test_persisted_support2_split_matches_recomputation(support2):
    path = config.DATA_SPLITS / "support2_splits.json"
    if not path.exists():
        pytest.skip("splits have not been persisted yet")
    _, target = features.support2_features(support2)
    expected = splits.make_three_way_split(len(target), target, seed=config.SEED)
    stored = splits.load_split_indices("support2")
    assert {name: len(index) for name, index in stored.items()} == {
        "train": 5827,
        "val": 1457,
        "test": 1821,
    }
    for name, index in expected.items():
        assert stored[name].tolist() == index


def test_persisted_ames_split_matches_recomputation():
    path = config.DATA_SPLITS / "ames_splits.json"
    if not path.exists():
        pytest.skip("splits have not been persisted yet")
    try:
        ames = data.load_ames()
    except OSError:
        pytest.skip("Ames data are not available offline")
    expected = splits.make_three_way_split(
        len(ames), splits.ames_strata(ames[config.AMES_TARGET]), seed=config.SEED
    )
    stored = splits.load_split_indices("ames")
    assert {name: len(index) for name, index in stored.items()} == {
        "train": 1875,
        "val": 469,
        "test": 586,
    }
    for name, index in expected.items():
        assert stored[name].tolist() == index


def test_test_set_is_locked(isolated_storage):
    frame = pd.DataFrame({"x": range(100)})
    splits.write_split_indices("toy", splits.make_three_way_split(100, None, seed=1))
    with pytest.raises(splits.TestSetLockedError):
        splits.get_partition(frame, "toy", "test")
    with pytest.raises(splits.TestSetLockedError):
        splits.get_partition(frame, "toy", "test", allow_test=True)  # no freeze record yet
    (config.ARTIFACTS / "freeze.json").write_text("{}", encoding="utf-8")
    with pytest.raises(splits.TestSetLockedError):
        splits.get_partition(frame, "toy", "test")  # allow_test is still required
    before = splits.count_test_reads()
    assert len(splits.get_partition(frame, "toy", "train")) == 64
    assert splits.count_test_reads() == before  # other partitions are not counted
    assert len(splits.get_partition(frame, "toy", "test", allow_test=True)) == 20
    assert splits.count_test_reads() == before + 1
