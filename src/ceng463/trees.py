"""Reading trees and ensembles: decision paths, importances, staged curves, agreement, timing."""

import re
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import BaseCrossValidator
from threadpoolctl import threadpool_limits

from ceng463 import config
from ceng463.config import ColumnRoles
from ceng463.reporting import escape_latex

_TRANSFORMER_PREFIX = re.compile(r"^(numeric|binary|nominal|ordinal)__")
_MISSING_INDICATOR = "missingindicator_"


def source_predictor(encoded: str, predictors: Sequence[str]) -> str:
    """Return the original predictor that an encoded column was derived from.

    One-hot levels (``dzgroup_Coma``), infrequent-level groups and missing-value
    indicators all map back to their predictor, and the longest matching predictor
    name wins so that ``adlsc`` is never read as ``adls``.

    Raises
    ------
    ValueError
        If no predictor matches, which would silently lose importance.

    """
    name = _TRANSFORMER_PREFIX.sub("", encoded).removeprefix(_MISSING_INDICATOR)
    matches = [p for p in predictors if name == p or name.startswith(f"{p}_")]
    if not matches:
        msg = f"encoded column {encoded!r} does not belong to any predictor"
        raise ValueError(msg)
    return max(matches, key=len)


def aggregate_importances(
    encoded_names: Sequence[str], importances: Sequence[float], predictors: Sequence[str]
) -> pd.Series:
    """Sum the importance of every encoded column into its original predictor.

    The result is indexed by predictor and sorted in decreasing order; its total
    equals the total of ``importances``.
    """
    grouped: dict[str, float] = {p: 0.0 for p in predictors}
    for name, value in zip(encoded_names, importances, strict=True):
        grouped[source_predictor(name, predictors)] += float(value)
    return pd.Series(grouped, name="importance").sort_values(ascending=False)


def readable_name(encoded: str) -> str:
    """Short label of an encoded column for figures (transformer prefix removed)."""
    kind, _, rest = encoded.partition("__")
    if kind == "numeric" and rest.startswith(_MISSING_INDICATOR):
        return f"{rest.removeprefix(_MISSING_INDICATOR)} missing"
    if kind == "nominal":
        head, _, level = rest.partition("_")
        return f"{head}={level}" if level else head
    return rest


def describe_split(
    encoded: str, threshold: float, *, is_left: bool, roles: ColumnRoles, latex: bool = False
) -> str:
    """Describe one side of a split in the units of the original predictor.

    A one-hot column splits at 0.5, so its left branch reads "is not <level>". Ordinal
    codes count a missing value below the lowest level. With ``latex`` set, the text
    is escaped and the inequality signs are math symbols.
    """
    kind, _, rest = encoded.partition("__")
    less, greater = (r"$\leq$", r"$>$") if latex else ("<=", ">")
    quote = escape_latex if latex else str
    if kind == "numeric" and rest.startswith(_MISSING_INDICATOR):
        predictor = quote(rest.removeprefix(_MISSING_INDICATOR))
        return f"{predictor} {'recorded' if is_left else 'not recorded'}"
    if kind == "numeric":
        return f"{quote(rest)} {less if is_left else greater} {threshold:.4g}"
    if kind == "binary":
        return f"{quote(rest)} is {'no' if is_left else 'yes'}"
    if kind == "nominal":
        predictor = source_predictor(encoded, roles.nominal)
        level = rest.removeprefix(f"{predictor}_")
        return f"{quote(predictor)} is {'not ' if is_left else ''}{quote(level)}"
    levels = [config.MISSING_LEVEL, *roles.ordinal_levels[rest]]
    cut = min(max(int(np.floor(threshold)), 0), len(levels) - 1)
    return f"{quote(rest)} {less if is_left else greater} {quote(levels[cut])}"


def leaf_table(
    tree: Any, encoded_names: Sequence[str], roles: ColumnRoles, *, latex: bool = False
) -> pd.DataFrame:
    """List every root-to-leaf path of a fitted ``DecisionTreeClassifier``.

    Returns one row per leaf with its node id, depth, the number of training rows,
    the share of the positive class and the list of conditions on the path. The
    shares are those of the training rows, so the tree must be fitted without
    class weights for them to be plain proportions.
    """
    structure = tree.tree_
    rows = []
    stack: list[tuple[int, list[str]]] = [(0, [])]
    while stack:
        node, conditions = stack.pop()
        left, right = structure.children_left[node], structure.children_right[node]
        if left == right:  # a leaf has no children
            proportions = structure.value[node][0]
            rows.append(
                {
                    "leaf": node,
                    "depth": len(conditions),
                    "n_rows": int(structure.n_node_samples[node]),
                    "death_share": float(proportions[1] / proportions.sum()),
                    "conditions": conditions,
                }
            )
            continue
        name = encoded_names[structure.feature[node]]
        threshold = float(structure.threshold[node])
        for child, is_left in ((right, False), (left, True)):
            text = describe_split(name, threshold, is_left=is_left, roles=roles, latex=latex)
            stack.append((int(child), [*conditions, text]))
    return pd.DataFrame(rows).sort_values("leaf").reset_index(drop=True)


def leaf_statistics(tree: Any, transformed: Any, y: Any) -> pd.DataFrame:
    """Rows and positive share per leaf for any set of (already transformed) rows."""
    frame = pd.DataFrame({"leaf": tree.apply(transformed), "y": np.asarray(y)})
    grouped = frame.groupby("leaf")["y"].agg(n_rows="size", death_share="mean")
    return grouped


def select_paths(
    leaves: pd.DataFrame, *, min_rows: int = config.PATH_MIN_ROWS, target: float = 0.5
) -> pd.DataFrame:
    """Choose three leaves by a fixed rule, among those with at least ``min_rows`` rows.

    The high-risk leaf has the largest death share, the low-risk leaf the smallest,
    and the ambiguous leaf the share closest to ``target``. Ties go to the lower node
    id, and a leaf is never chosen twice.
    """
    eligible = leaves[leaves["n_rows"] >= min_rows].sort_values("leaf")
    if len(eligible) < 3:
        msg = f"only {len(eligible)} leaves hold at least {min_rows} rows"
        raise ValueError(msg)
    high = eligible.loc[eligible["death_share"].idxmax()]
    remaining = eligible[eligible["leaf"] != high["leaf"]]
    low = remaining.loc[remaining["death_share"].idxmin()]
    remaining = remaining[remaining["leaf"] != low["leaf"]]
    ambiguous = remaining.loc[(remaining["death_share"] - target).abs().idxmin()]
    chosen = pd.DataFrame([high, low, ambiguous])
    chosen.insert(0, "kind", ["high risk", "low risk", "ambiguous"])
    return chosen.reset_index(drop=True)


def macro_f1_per_stage(y_true: Any, predictions: np.ndarray) -> np.ndarray:
    """Macro-F1 of each row of ``predictions`` (stages by rows); an undefined F1 is zero."""
    y = np.asarray(y_true) == 1
    positive = predictions == 1
    tp = (positive & y).sum(axis=1)
    fp = (positive & ~y).sum(axis=1)
    fn = (~positive & y).sum(axis=1)
    tn = (~positive & ~y).sum(axis=1)

    def f1(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        denominator = 2 * a + b + c
        out = np.zeros(denominator.shape, dtype=float)
        np.divide(2 * a, denominator, out=out, where=denominator > 0)
        return out

    stages: np.ndarray = (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2
    return stages


def staged_cv_curve(
    pipeline: Any, X: pd.DataFrame, y: pd.Series, cv: BaseCrossValidator, *, n_jobs: int = -1
) -> pd.DataFrame:
    """Macro-F1 after each boosting stage, on the training and held-out part of every fold.

    Each fold fits the pipeline on its training part and scores both parts after
    every stage with ``staged_predict``, so the curve comes from cross-validation
    only. The last pipeline step must be a boosting classifier.

    Returns
    -------
    pandas.DataFrame
        Columns ``stage``, ``train_mean``, ``train_sd``, ``test_mean`` and ``test_sd``
        (sample standard deviation over folds).

    """

    def one_fold(train: np.ndarray, test: np.ndarray) -> dict[str, np.ndarray]:
        fitted = clone(pipeline).fit(X.iloc[train], y.iloc[train])
        preprocess, booster = fitted[:-1], fitted[-1]
        scores = {}
        for part, rows in (("train", train), ("test", test)):
            transformed = preprocess.transform(X.iloc[rows])
            staged = np.array(list(booster.staged_predict(transformed)))
            scores[part] = macro_f1_per_stage(y.iloc[rows], staged)
        return scores

    folds = Parallel(n_jobs=n_jobs)(delayed(one_fold)(a, b) for a, b in cv.split(X, y))
    stages = min(len(fold["train"]) for fold in folds)
    out: dict[str, np.ndarray] = {"stage": np.arange(1, stages + 1)}
    for part in ("train", "test"):
        matrix = np.vstack([fold[part][:stages] for fold in folds])
        out[f"{part}_mean"] = matrix.mean(axis=0)
        out[f"{part}_sd"] = matrix.std(axis=0, ddof=1)
    return pd.DataFrame(out)


def tree_agreement(tree_probabilities: np.ndarray, y_true: Any) -> dict[str, float]:
    """Measure how much the trees of a forest agree, from their predicted probabilities.

    Parameters
    ----------
    tree_probabilities : numpy.ndarray
        Probability of the positive class from each tree, shape ``(trees, rows)``.
    y_true : array-like
        Binary outcomes of the rows.

    Returns
    -------
    dict[str, float]
        ``rho``: mean pairwise correlation of the trees' predictions across rows.
        ``sigma2``: mean variance of one tree's predictions across rows.
        ``formula_variance``: ``rho * sigma2 + (1 - rho) * sigma2 / B``.
        ``observed_variance``: variance of the forest's predictions across rows.
        ``tree_brier``, ``forest_brier`` and ``ambiguity``: mean squared error of a
        single tree, of the forest, and the mean variance among trees at a row. They
        satisfy ``tree_brier = forest_brier + ambiguity`` exactly, so the gain of
        averaging is the disagreement among the trees.

    """
    probabilities = np.asarray(tree_probabilities, dtype=float)
    y = np.asarray(y_true, dtype=float)
    n_trees = probabilities.shape[0]
    variances = probabilities.var(axis=1, ddof=1)
    varying = probabilities[variances > 0]  # a constant tree has no correlation
    k = varying.shape[0]
    correlation = np.corrcoef(varying)
    rho = float((correlation.sum() - k) / (k * (k - 1)))
    sigma2 = float(variances[variances > 0].mean())
    ensemble = probabilities.mean(axis=0)
    return {
        "trees": float(n_trees),
        "rho": rho,
        "sigma2": sigma2,
        "formula_variance": rho * sigma2 + (1 - rho) * sigma2 / k,
        "observed_variance": float(ensemble.var(ddof=1)),
        "tree_brier": float(((probabilities - y) ** 2).mean()),
        "forest_brier": float(((ensemble - y) ** 2).mean()),
        "ambiguity": float(probabilities.var(axis=0, ddof=0).mean()),
    }


def individual_tree_probabilities(forest: Any, transformed: Any) -> np.ndarray:
    """Positive-class probability of every tree of a fitted forest, shape ``(trees, rows)``."""
    return np.vstack([tree.predict_proba(transformed)[:, 1] for tree in forest.estimators_])


def time_pipeline(
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: Any,
    X_eval: pd.DataFrame,
    *,
    fit_repeats: int = config.TIMING_FIT_REPEATS,
    predict_repeats: int = config.TIMING_PREDICT_REPEATS,
    warmup: int = config.TIMING_WARMUP,
) -> dict[str, float]:
    """Wall-clock cost of fitting on the training set and predicting a batch and one row.

    Everything runs on one thread. Discarded warm-up runs come first, then each
    quantity is repeated and summarised by its median and interquartile range, which
    resist the occasional slow run. Prediction time is per 1,000 rows of ``X_eval``.
    """

    def summary(values: list[float], scale: float = 1.0) -> tuple[float, float]:
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        return float(median * scale), float((q3 - q1) * scale)

    with threadpool_limits(limits=1):
        for _ in range(warmup):
            clone(pipeline).fit(X_train, y_train).predict(X_eval)
        fit_seconds = []
        for _ in range(fit_repeats):
            model = clone(pipeline)
            start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_seconds.append(time.perf_counter() - start)
        batch_seconds, row_seconds = [], []
        one_row = X_eval.iloc[[0]]
        for _ in range(predict_repeats):
            start = time.perf_counter()
            model.predict(X_eval)
            batch_seconds.append(time.perf_counter() - start)
            start = time.perf_counter()
            model.predict(one_row)
            row_seconds.append(time.perf_counter() - start)
    per_thousand = 1000.0 * 1000.0 / len(X_eval)  # seconds per batch to ms per 1,000 rows
    fit_median, fit_iqr = summary(fit_seconds)
    predict_median, predict_iqr = summary(batch_seconds, per_thousand)
    row_median, _ = summary(row_seconds, 1000.0)
    return {
        "fit_s": fit_median,
        "fit_iqr_s": fit_iqr,
        "predict_ms_per_1000": predict_median,
        "predict_iqr_ms_per_1000": predict_iqr,
        "single_row_ms": row_median,
    }
