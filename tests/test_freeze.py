"""Freeze record: serialisation, verification and the interaction with the test-set guard."""

import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ceng463 import config, freeze, splits

SELECTION = {
    "selected": "tree",
    "selected_label": "Decision tree",
    "rule": "highest weighted utility",
    "weights": {"performance": 0.5, "cost": 0.5},
    "decision_threshold": 0.5,
}


def _write(tmp_path):
    model_file = tmp_path / "frozen" / "classifier_tree.joblib"
    model_file.parent.mkdir()
    model_file.write_bytes(b"fitted model")
    data_file = tmp_path / "data.csv"
    data_file.write_text("a,b\n1,2\n", encoding="utf-8")
    record_file = tmp_path / "freeze.json"
    record = freeze.write_freeze_record(
        {"tree": {"file": model_file, "label": "Decision tree", "parameters": {"max_depth": 3}}},
        [data_file],
        selection=SELECTION,
        git_commit="abc123",
        path=record_file,
        root=tmp_path,
        frozen_at=datetime(2026, 12, 8, 9, 30, tzinfo=UTC),
    )
    return record, record_file, model_file, data_file


def test_record_lists_models_hashes_and_selection(tmp_path):
    record, record_file, _, _ = _write(tmp_path)
    assert json.loads(record_file.read_text(encoding="utf-8")) == record
    assert record["frozen_at"] == "2026-12-08T09:30:00+00:00"
    assert record["selected"] == "tree"
    assert record["decision_threshold"] == 0.5
    assert record["models"]["tree"]["file"] == "frozen/classifier_tree.joblib"
    assert set(record["sha256"]) == {"frozen/classifier_tree.joblib", "data.csv"}
    assert all(len(digest) == 64 for digest in record["sha256"].values())


def test_unchanged_files_verify(tmp_path):
    record, record_file, _, _ = _write(tmp_path)
    assert freeze.verify_freeze_record(record_file, root=tmp_path) == record


def test_changed_model_is_detected(tmp_path):
    _, record_file, model_file, _ = _write(tmp_path)
    model_file.write_bytes(b"refitted model")
    with pytest.raises(freeze.FrozenFileChangedError, match="classifier_tree"):
        freeze.verify_freeze_record(record_file, root=tmp_path)


def test_changed_and_missing_data_files_are_detected(tmp_path):
    _, record_file, _, data_file = _write(tmp_path)
    data_file.write_text("a,b\n1,3\n", encoding="utf-8")
    with pytest.raises(freeze.FrozenFileChangedError, match="data.csv"):
        freeze.verify_freeze_record(record_file, root=tmp_path)
    data_file.unlink()
    with pytest.raises(freeze.FrozenFileChangedError, match="data.csv"):
        freeze.verify_freeze_record(record_file, root=tmp_path)


def test_tuned_parameters_list_only_scalar_changes_from_defaults():
    model = Pipeline(
        [("scale", StandardScaler()), ("model", LogisticRegression(C=0.1, random_state=42))]
    )
    assert freeze.tuned_parameters(model) == {"C": 0.1, "random_state": 42}


def test_tuned_parameters_list_the_weak_learner_changes_of_boosting():
    model = Pipeline(
        [
            (
                "model",
                AdaBoostClassifier(
                    DecisionTreeClassifier(max_depth=3, random_state=42), n_estimators=80
                ),
            )
        ]
    )
    assert freeze.tuned_parameters(model) == {
        "n_estimators": 80,
        "estimator__max_depth": 3,
        "estimator__random_state": 42,
    }


def test_record_opens_the_test_set_guard(isolated_storage, tmp_path):
    frame = pd.DataFrame({"x": range(100)})
    splits.write_split_indices("toy", splits.make_three_way_split(100, None, seed=1))
    with pytest.raises(splits.TestSetLockedError):
        splits.get_partition(frame, "toy", "test", allow_test=True)
    model_file = tmp_path / "model.joblib"
    model_file.write_bytes(b"fitted model")
    freeze.write_freeze_record(
        {"tree": {"file": model_file}},
        [],
        selection=SELECTION,
        git_commit="abc123",
        path=freeze.record_path(),
        root=tmp_path,
    )
    assert freeze.record_path() == config.ARTIFACTS / "freeze.json"
    assert len(splits.get_partition(frame, "toy", "test", allow_test=True)) == 20
