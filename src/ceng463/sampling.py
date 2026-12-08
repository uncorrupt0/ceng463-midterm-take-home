"""Quantifying class-proportion deviations of random and stratified partitioning."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from ceng463 import config
from ceng463.splits import make_three_way_split

UNITS = ("train", "val", "test", "fold")


def deviation_study(y: np.ndarray, n_seeds: int = config.SAMPLING_SEEDS) -> pd.DataFrame:
    """Compare stratified and ordinary random partitioning over many seeds.

    For each seed the 64/16/20 split is built twice, once stratified on the
    label and once by simple random sampling. Within each training set a
    five-fold split is built both ways as well.

    Returns
    -------
    pandas.DataFrame
        One row per seed, scheme and partition (``train``, ``val``, ``test``
        or one of the five held-out ``fold`` parts) with the positive share
        ``p_hat``, the size ``n`` and the absolute deviation ``deviation_pp``
        from the full-data prevalence, in percentage points.

    """
    y = np.asarray(y)
    prevalence = y.mean()
    rows = []
    for seed in range(n_seeds):
        for scheme in ("stratified", "random"):
            stratify = y if scheme == "stratified" else None
            parts = make_three_way_split(len(y), stratify, seed)
            splitter_cls = StratifiedKFold if scheme == "stratified" else KFold
            splitter = splitter_cls(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
            train = np.asarray(parts["train"])
            held_out = [train[test] for _, test in splitter.split(train, y[train])]
            groups = [("train", parts["train"]), ("val", parts["val"]), ("test", parts["test"])]
            groups += [("fold", fold) for fold in held_out]
            for unit, positions in groups:
                p_hat = float(y[positions].mean())
                rows.append(
                    {
                        "seed": seed,
                        "scheme": scheme,
                        "unit": unit,
                        "n": len(positions),
                        "p_hat": p_hat,
                        "deviation_pp": 100 * abs(p_hat - prevalence),
                    }
                )
    return pd.DataFrame(rows)


def summarise_deviation(study: pd.DataFrame) -> pd.DataFrame:
    """Median, 95th percentile and maximum deviation per partition and scheme."""
    grouped = study.groupby(["unit", "scheme"])["deviation_pp"]
    summary = pd.DataFrame(
        {
            "median": grouped.median(),
            "p95": grouped.quantile(0.95),
            "max": grouped.max(),
        }
    ).reset_index()
    summary["unit"] = pd.Categorical(summary["unit"], categories=list(UNITS), ordered=True)
    return summary.sort_values(["unit", "scheme"], ascending=[True, False]).reset_index(drop=True)


def analytical_sd(prevalence: float, n: int, population: int) -> float:
    """SD of a sample proportion under sampling without replacement.

    Uses the finite-population correction ``(N - n) / (N - 1)``.
    """
    return float(np.sqrt(prevalence * (1 - prevalence) / n * (population - n) / (population - 1)))
