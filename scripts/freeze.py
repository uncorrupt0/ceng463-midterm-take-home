"""Freeze the finalized models and the selection rule before the test set is opened.

The script copies every finalized model into ``artifacts/frozen`` (compressed), checks that
each copy reproduces the original's validation predictions exactly, copies the selection
record, and writes ``artifacts/freeze.json``, which lists the settings and the SHA-256
digests of everything the test evaluation reads. The guarded loader refuses the test set
until that record exists, and the test notebook reads only the frozen copies, so rerunning
the development notebooks later cannot change the models that were tested.

Usage
-----
python scripts/freeze.py
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from ceng463 import ames, config, data, evaluation, features, freeze, preprocessing, splits

CANDIDATES = config.CORE_CANDIDATES
OTHER_CLASSIFIERS = {
    "dummy": ("q2_dummy", "majority-class baseline"),
    "knn": ("q2_knn", "pool member that did not meet the inclusion rule"),
    "adaboost": ("q4_adaboost", "pool member that did not meet the inclusion rule"),
}
REGRESSORS = (
    "dummy_mean",
    "dummy_median",
    "ols",
    "ridge",
    "lasso",
    "tree",
    "forest",
    "ridge_log",
)
LABELS = {
    "logistic": "Logistic regression",
    "naive_bayes": "Naive Bayes",
    "knn": "k-NN",
    "tree": "Decision tree",
    "forest": "Random forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient boosting",
    "dummy": "Majority-class baseline",
    "dummy_mean": "Dummy (mean)",
    "dummy_median": "Dummy (median)",
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "ridge_log": "Ridge, log target",
}


def git(*arguments: str) -> str:
    """Return the output of a read-only git command run in the repository root."""
    done = subprocess.run(
        ["git", *arguments], cwd=config.ROOT, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def freeze_model(source: Path, name: str, kind: str, predict_validation) -> tuple[Path, np.ndarray]:
    """Copy one fitted model compressed and prove that the copy predicts identically.

    Parameters
    ----------
    source : Path
        Fitted model written by a development notebook.
    name : str
        Model key used in the frozen file name.
    kind : str
        ``classifier`` or ``regressor``.
    predict_validation : callable
        Function that maps a fitted model to its validation predictions.

    Returns
    -------
    tuple[Path, np.ndarray]
        The frozen file and the validation predictions of the original model.

    Raises
    ------
    RuntimeError
        If the frozen copy does not reproduce the original predictions exactly.

    """
    model = joblib.load(source)
    reference = predict_validation(model)
    target = freeze.frozen_directory() / f"{kind}_{name}.joblib"
    joblib.dump(model, target, compress=3)
    if not np.array_equal(predict_validation(joblib.load(target)), reference):
        msg = f"The frozen copy of {name} predicts differently from the original."
        raise RuntimeError(msg)
    return target, reference


def main() -> None:
    """Write the frozen models and the freeze record."""
    if freeze.record_path().exists():
        sys.exit("artifacts/freeze.json exists: the freeze is already recorded.")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("The working tree has uncommitted changes; commit them before the freeze.")
    selection = json.loads((config.METRICS / "selection.json").read_text(encoding="utf-8"))
    assert selection["candidates"] == list(CANDIDATES), selection["candidates"]
    freeze.frozen_directory().mkdir(parents=True, exist_ok=True)

    support2 = data.load_support2()
    x_s, y_s = features.support2_features(support2)
    x_val, y_val = (
        splits.get_partition(x_s, "support2", "val"),
        splits.get_partition(y_s, "support2", "val"),
    )
    cleaned = ames.clean_ames(data.load_ames())
    x_a, y_a = ames.split_target(cleaned)
    xa_val, ya_val = (
        splits.get_partition(x_a, "ames", "val"),
        splits.get_partition(y_a, "ames", "val"),
    )

    def classify(model):
        with preprocessing.tolerate_merged_bins():
            return model.predict(x_val)

    def regress(model):
        return np.asarray(model.predict(xa_val))

    entries: dict[str, dict] = {}
    plan = [
        (name, f"candidate_{name}", "classifier", "candidate", classify) for name in CANDIDATES
    ] + [
        (name, source, "classifier", role, classify)
        for name, (source, role) in OTHER_CLASSIFIERS.items()
    ]
    plan += [(name, f"q3_{name}", "regressor", "Ames regressor", regress) for name in REGRESSORS]
    for name, source, kind, role, predict in plan:
        target, reference = freeze_model(config.MODELS / f"{source}.joblib", name, kind, predict)
        model = joblib.load(target)
        entry = {
            "file": target,
            "label": LABELS[name],
            "kind": kind,
            "role": role,
            "parameters": freeze.tuned_parameters(model),
        }
        if kind == "classifier":
            entry["validation_macro_f1"] = float(f1_score(y_val, reference, average="macro"))
        else:
            entry["validation_rmse"] = evaluation.regression_metrics(ya_val, reference)["rmse"]
        entries[f"{kind}:{name}"] = entry
        print(f"froze {kind}:{name} ({target.stat().st_size / 1e6:.1f} MB)")

    frozen_selection = freeze.frozen_directory() / "selection.json"
    shutil.copyfile(config.METRICS / "selection.json", frozen_selection)
    files = [
        frozen_selection,
        config.DATA_SPLITS / "support2_splits.json",
        config.DATA_SPLITS / "ames_splits.json",
        config.DATA_RAW / config.SUPPORT2_FILE,
        config.DATA_RAW / config.AMES_FILE,
        data.CHECKSUM_FILE,
        config.ROOT / "requirements.txt",
        config.ROOT / "uv.lock",
    ]
    record = freeze.write_freeze_record(
        entries, files, selection=selection, git_commit=git("rev-parse", "HEAD")
    )
    print(
        f"wrote {freeze.record_path().relative_to(config.ROOT)}: "
        f"{len(record['models'])} models, {len(record['sha256'])} digests, "
        f"selected {record['selected']}"
    )


if __name__ == "__main__":
    main()
