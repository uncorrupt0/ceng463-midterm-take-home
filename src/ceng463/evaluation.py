"""Shared cross-validation protocol, search runner and evaluation helpers.

Every model of a study is compared on the same folds: the splitters below are
deterministic given their seed, so all candidates see identical partitions.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    BaseCrossValidator,
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_predict,
)

from ceng463 import config

CLASSIFICATION_SCORING: str = "f1_macro"
REGRESSION_SCORING: str = "rmse"

# ``zero_division=0`` makes the value of an undefined precision explicit: a model that
# never predicts a class has precision 0 for it, as for the majority-class baseline.
CLASSIFICATION_METRICS: dict[str, Any] = {
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
}
REGRESSION_METRICS: dict[str, str] = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def classification_cv() -> StratifiedKFold:
    """Return the five-fold stratified splitter shared by every classification model."""
    return StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)


def regression_cv() -> KFold:
    """Return the five-fold splitter shared by every regression model."""
    return KFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)


def tune(
    estimator: BaseEstimator,
    grid: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    X: pd.DataFrame,  # noqa: N803
    y: Any,
    *,
    cv: BaseCrossValidator,
    scoring: Mapping[str, Any],
    refit: str,
    n_jobs: int = -1,
) -> GridSearchCV:
    """Grid-search ``estimator`` on the shared folds and refit the winner on all rows.

    The estimator is a pipeline, so every preprocessing step is refitted on the
    training rows of each fold. ``error_score="raise"`` makes a broken
    configuration fail loudly instead of being scored as missing. Worker processes do
    not inherit a parent's warning filters, so a search that must run under one passes
    ``n_jobs=1``.
    """
    search = GridSearchCV(
        estimator,
        grid,
        scoring=dict(scoring),
        refit=refit,
        cv=cv,
        n_jobs=n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    return search.fit(X, y)


def best_cv_scores(search: GridSearchCV) -> dict[str, tuple[float, float]]:
    """Return mean and sample standard deviation over folds for the selected configuration.

    The standard deviation uses ``ddof=1`` over the per-fold scores, so that it is
    comparable with the other fold-level summaries of this study. Error metrics are
    returned with their natural sign (scikit-learn negates losses internally).
    """
    results = pd.DataFrame(search.cv_results_)
    row = results.iloc[search.best_index_]
    scores: dict[str, tuple[float, float]] = {}
    for name in search.scorer_:
        folds = np.array(
            [row[f"split{i}_test_{name}"] for i in range(search.n_splits_)], dtype=float
        )
        if name in {"rmse", "mae"}:
            folds = -folds
        scores[name] = (float(folds.mean()), float(folds.std(ddof=1)))
    return scores


def n_configurations(search: GridSearchCV) -> int:
    """Return the number of hyperparameter settings that were evaluated."""
    return len(search.cv_results_["params"])


def binary_metrics(
    y_true: Any, probability: Any, threshold: float = 0.5, predicted: Any = None
) -> dict[str, float]:
    """Return the study's metrics for a binary classifier at one decision threshold.

    ``probability`` is the predicted probability of the positive class (death).
    Threshold-free metrics (ROC-AUC, PR-AUC, Brier score) ignore ``threshold``.
    ``predicted`` supplies the class labels of a model's own decision rule, which
    differs from ``probability >= threshold`` only where the probability equals the
    threshold exactly (``predict`` assigns such a tie to the first class); when it is
    omitted the labels are ``probability >= threshold``.
    """
    y_true = np.asarray(y_true)
    probability = np.asarray(probability, dtype=float)
    if predicted is None:
        predicted = (probability >= threshold).astype(int)
    else:
        predicted = np.asarray(predicted).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "macro_f1": float(f1_score(y_true, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "precision_death": float(precision_score(y_true, predicted, zero_division=0)),
        "recall_death": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_death": float(f1_score(y_true, predicted, zero_division=0)),
        "fnr": float(fn / (fn + tp)),
        "fpr": float(fp / (fp + tn)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def regression_metrics(y_true: Any, predicted: Any) -> dict[str, float]:
    """Return MAE, RMSE and R-squared, with errors in the units of the response."""
    return {
        "mae": float(mean_absolute_error(y_true, predicted)),
        "rmse": float(root_mean_squared_error(y_true, predicted)),
        "r2": float(r2_score(y_true, predicted)),
    }


def threshold_grid() -> np.ndarray:
    """Return the candidate probability thresholds, rounded to two decimals."""
    count = round((config.THRESHOLD_GRID_STOP - config.THRESHOLD_GRID_START) / 0.01) + 1
    return np.round(config.THRESHOLD_GRID_START + config.THRESHOLD_GRID_STEP * np.arange(count), 2)


def out_of_fold_probabilities(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: Any,
    cv: BaseCrossValidator,
    n_jobs: int = -1,
) -> np.ndarray:
    """Return the probability of the positive class for every training row.

    Each row is scored by a model that did not see it, with the shared folds.
    """
    return cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]


def threshold_curve(y_true: Any, probability: Any, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Return Macro-F1, precision and recall for deaths at every candidate threshold."""
    grid = threshold_grid() if grid is None else grid
    y_true = np.asarray(y_true)
    probability = np.asarray(probability, dtype=float)
    rows = []
    for threshold in grid:
        predicted = (probability >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "macro_f1": f1_score(y_true, predicted, average="macro", zero_division=0),
                "precision_death": precision_score(y_true, predicted, zero_division=0),
                "recall_death": recall_score(y_true, predicted, zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame) -> float:
    """Return the threshold with the highest Macro-F1 on out-of-fold predictions.

    Ties go to the smallest threshold. Only training rows enter the curve, so the
    value is fixed before the validation set is scored.
    """
    return float(curve.loc[curve["macro_f1"].idxmax(), "threshold"])


def select_errors(
    errors: pd.DataFrame, threshold: float, per_group: int = config.ERRORS_PER_GROUP
) -> pd.DataFrame:
    """Select misclassified rows by four fixed rules, without any manual choice.

    ``errors`` holds only misclassified rows, with the columns ``id``, ``y_true``,
    ``probability`` and ``n_missing``. Groups are filled in this order, skipping rows
    that an earlier group already took, and ties are broken by ``id``:

    1. false negatives with the lowest probability (most confident misses);
    2. false positives with the highest probability (most confident false alarms);
    3. errors whose probability is closest to the decision threshold;
    4. errors with the most missing laboratory values.
    """
    taken: set[Any] = set()
    chosen: list[pd.DataFrame] = []

    def take(candidates: pd.DataFrame, group: str) -> None:
        candidates = candidates[~candidates["id"].isin(taken)].head(per_group)
        taken.update(candidates["id"])
        chosen.append(candidates.assign(group=group))

    negatives = errors[errors["y_true"] == 1].sort_values(["probability", "id"])
    take(negatives, "confident miss")
    positives = errors[errors["y_true"] == 0].sort_values(
        ["probability", "id"], ascending=[False, True]
    )
    take(positives, "confident false alarm")
    near = errors.assign(distance=(errors["probability"] - threshold).abs()).sort_values(
        ["distance", "id"]
    )
    take(near.drop(columns="distance"), "near threshold")
    sparse = errors.sort_values(["n_missing", "id"], ascending=[False, True])
    take(sparse, "most missing labs")
    return pd.concat(chosen, ignore_index=True)


def error_breakdown(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    """Summarise errors per level of ``by``: size, error rate, and the FN/FP split.

    ``frame`` needs the columns ``y_true`` and ``y_pred`` plus ``by``.
    """
    wrong = frame["y_true"] != frame["y_pred"]
    grouped = frame.assign(
        error=wrong,
        false_negative=wrong & (frame["y_true"] == 1),
        false_positive=wrong & (frame["y_true"] == 0),
    ).groupby(by, observed=True)
    summary = grouped.agg(
        n=("error", "size"),
        errors=("error", "sum"),
        false_negatives=("false_negative", "sum"),
        false_positives=("false_positive", "sum"),
    )
    summary["error_rate"] = summary["errors"] / summary["n"]
    return summary.reset_index()
