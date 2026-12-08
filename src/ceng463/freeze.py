"""Freeze record: what the single test evaluation depends on, and its verification.

The record lists the finalized models, their tuned settings, the selection rule and the
SHA-256 digest of every file that the test evaluation reads. The test notebook verifies
the digests before it opens the test partition, so a model, a split file or a data file
that changed after the freeze stops the evaluation instead of altering its result.
"""

import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ceng463 import config
from ceng463.data import sha256_of


class FrozenFileChangedError(RuntimeError):
    """Raised when a file listed in the freeze record no longer matches its digest."""


def record_path() -> Path:
    """Return the location of the freeze record (read at call time, so tests can redirect it)."""
    return Path(config.ARTIFACTS / "freeze.json")


def frozen_directory() -> Path:
    """Return the folder that holds the frozen copies of the finalized models."""
    return Path(config.ARTIFACTS / "frozen")


def tuned_parameters(model: Any) -> dict[str, Any]:
    """Return the settings of a fitted pipeline's final estimator that differ from its defaults.

    A ``TransformedTargetRegressor`` is unwrapped to the pipeline it fitted. Only scalar
    settings are listed, so that the record stays readable and serialisable as JSON.

    Parameters
    ----------
    model : Any
        A fitted pipeline whose last step is named ``model``, or a transformed-target wrapper
        around one.

    Returns
    -------
    dict[str, Any]
        Setting name to value, for settings that differ from the estimator class defaults.

    """
    inner = getattr(model, "regressor_", model)
    final = inner.named_steps["model"] if hasattr(inner, "named_steps") else inner
    defaults = type(final).__call__().get_params()
    nested = final.get_params().get("estimator")  # the weak learner of a boosting ensemble
    if hasattr(nested, "get_params"):
        defaults |= {f"estimator__{k}": v for k, v in type(nested).__call__().get_params().items()}
    settings: dict[str, Any] = {}
    for key, value in final.get_params().items():
        if not isinstance(value, bool | int | float | str | type(None)):
            continue
        if key in defaults and defaults[key] == value:
            continue
        settings[key] = value
    return settings


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def write_freeze_record(
    entries: Mapping[str, Mapping[str, Any]],
    files: Iterable[Path],
    *,
    selection: Mapping[str, Any],
    git_commit: str,
    path: Path | None = None,
    root: Path | None = None,
    frozen_at: datetime | None = None,
) -> dict[str, Any]:
    """Write the freeze record and return it.

    Parameters
    ----------
    entries : Mapping[str, Mapping[str, Any]]
        One entry per frozen model: ``file`` (a path inside ``root``), plus any descriptive
        fields such as the label, role and tuned settings. Every ``file`` is hashed.
    files : Iterable[Path]
        Further files the evaluation depends on (split files, data files, requirements).
    selection : Mapping[str, Any]
        The selection record produced before the freeze: rule, selected model, threshold.
    git_commit : str
        Commit of the code at the time of the freeze.
    path : Path, optional
        Destination; defaults to ``artifacts/freeze.json``.
    root : Path, optional
        Folder that recorded paths are relative to; defaults to the repository root.
    frozen_at : datetime, optional
        Time of the freeze; defaults to the current UTC time.

    Returns
    -------
    dict[str, Any]
        The record as written.

    """
    root = config.ROOT if root is None else root
    destination = record_path() if path is None else path
    frozen_at = datetime.now(UTC) if frozen_at is None else frozen_at
    described: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    for name, entry in entries.items():
        file = Path(entry["file"])
        relative = _relative(file, root)
        digests[relative] = sha256_of(file)
        described[name] = {**entry, "file": relative}
    for file in files:
        digests[_relative(Path(file), root)] = sha256_of(Path(file))
    record = {
        "frozen_at": frozen_at.isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "selected": selection["selected"],
        "selected_label": selection["selected_label"],
        "rule": selection["rule"],
        "weights": selection["weights"],
        "decision_threshold": selection["decision_threshold"],
        "models": described,
        "sha256": dict(sorted(digests.items())),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def verify_freeze_record(path: Path | None = None, root: Path | None = None) -> dict[str, Any]:
    """Recompute every digest of the freeze record and return the record.

    Parameters
    ----------
    path : Path, optional
        Record to verify; defaults to ``artifacts/freeze.json``.
    root : Path, optional
        Folder that the recorded paths are relative to; defaults to the repository root.

    Returns
    -------
    dict[str, Any]
        The verified record.

    Raises
    ------
    FrozenFileChangedError
        If a listed file is missing or its digest differs from the recorded one.

    """
    root = config.ROOT if root is None else root
    source = record_path() if path is None else path
    record: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    changed = [
        name
        for name, digest in record["sha256"].items()
        if not (root / name).is_file() or sha256_of(root / name) != digest
    ]
    if changed:
        msg = "Files changed after the freeze: " + ", ".join(changed)
        raise FrozenFileChangedError(msg)
    return record
