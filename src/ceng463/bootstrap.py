"""Paired bootstrap of the Macro-F1 difference between two binary classifiers."""

import numpy as np
from scipy import stats

from ceng463 import config


def macro_f1_from_counts(y_true: np.ndarray, pred: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Macro-F1 of ``pred`` for every row of instance counts.

    Parameters
    ----------
    y_true, pred : numpy.ndarray
        Binary labels and predictions, shape ``(n,)``.
    counts : numpy.ndarray
        How often each instance appears in each resample, shape ``(B, n)``.
        A row of ones reproduces the ordinary Macro-F1.

    Returns
    -------
    numpy.ndarray
        Macro-F1 of every resample, shape ``(B,)``. An undefined F1 is zero,
        which matches ``sklearn.metrics.f1_score(zero_division=0)``.

    """
    true_positive = counts @ ((pred == 1) & (y_true == 1))
    false_positive = counts @ ((pred == 1) & (y_true == 0))
    false_negative = counts @ ((pred == 0) & (y_true == 1))
    true_negative = counts @ ((pred == 0) & (y_true == 0))

    def f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
        denominator = 2 * tp + fp + fn
        out = np.zeros(denominator.shape, dtype=float)
        np.divide(2 * tp, denominator, out=out, where=denominator > 0)
        return out

    return (
        f1(true_positive, false_positive, false_negative)
        + f1(true_negative, false_negative, false_positive)
    ) / 2


def bootstrap_scores(
    y_true: np.ndarray,
    pred: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = config.SEED,
) -> np.ndarray:
    """Macro-F1 of one classifier in each of ``n_resamples`` resamples of the instances.

    The resampling is that of :func:`bootstrap_differences`: the same seed draws the
    same resamples for every classifier, so scores of different models are paired.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_resamples)
    return macro_f1_from_counts(y_true, pred, counts)


def percentile_interval(values: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Return the central percentile interval and the SD of resampled values."""
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return {"low": float(low), "high": float(high), "resample_sd": float(np.std(values, ddof=1))}


def bootstrap_differences(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = config.SEED,
) -> np.ndarray:
    """Macro-F1 of A minus Macro-F1 of B in each of ``n_resamples`` paired resamples.

    Each resample draws instances with replacement; both models are scored on
    the same draw. Resampling is expressed as multinomial instance counts,
    which is equivalent to drawing indices and lets the confusion counts be
    computed with one matrix product.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_resamples)
    return macro_f1_from_counts(y_true, pred_a, counts) - macro_f1_from_counts(
        y_true, pred_b, counts
    )


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = config.SEED,
    level: float = 0.95,
) -> dict[str, float]:
    """Paired bootstrap of the Macro-F1 difference between two binary classifiers.

    The resampling is that of :func:`bootstrap_differences`.

    Returns
    -------
    dict[str, float]
        ``low`` and ``high`` percentile bounds of ``MacroF1(A) - MacroF1(B)``,
        the share of resamples with a positive difference and the resample SD.

    """
    differences = bootstrap_differences(y_true, pred_a, pred_b, n_resamples, seed)
    tail = (1 - level) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    return {
        "low": float(low),
        "high": float(high),
        "share_positive": float(np.mean(differences > 0)),
        "resample_sd": float(np.std(differences, ddof=1)),
    }


def discordant_counts(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, int]:
    """Count the instances on which two classifiers agree or disagree in correctness.

    ``only_a`` is the number of instances that A classifies correctly and B does
    not, ``only_b`` the reverse. Only these discordant instances separate the models.
    """
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    return {
        "both_correct": int(np.sum(correct_a & correct_b)),
        "only_a": int(np.sum(correct_a & ~correct_b)),
        "only_b": int(np.sum(~correct_a & correct_b)),
        "both_wrong": int(np.sum(~correct_a & ~correct_b)),
    }


def _macro_f1_along_last_axis(y_true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Macro-F1 over the last axis, for any leading batch shape."""
    positive_true = y_true == 1
    positive_pred = pred == 1
    tp = np.sum(positive_pred & positive_true, axis=-1)
    fp = np.sum(positive_pred & ~positive_true, axis=-1)
    fn = np.sum(~positive_pred & positive_true, axis=-1)
    tn = np.sum(~positive_pred & ~positive_true, axis=-1)

    def f1(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        denominator = 2 * a + b + c
        out = np.zeros(denominator.shape, dtype=float)
        np.divide(2 * a, denominator, out=out, where=denominator > 0)
        return out

    result: np.ndarray = (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2
    return result


def bca_interval(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = config.SEED,
    level: float = 0.95,
) -> dict[str, float]:
    """Bias-corrected and accelerated interval of the Macro-F1 difference of two classifiers.

    The percentile interval of :func:`paired_bootstrap_macro_f1` is corrected for the
    bias and skewness of the bootstrap distribution. Instances are resampled jointly
    for both models, as in the percentile version. Identical predictions have a zero
    difference in every resample, for which the correction is undefined, so the
    interval is returned as zero without resampling.
    """
    if np.array_equal(pred_a, pred_b):
        return {"low": 0.0, "high": 0.0}

    def difference(y: np.ndarray, a: np.ndarray, b: np.ndarray, axis: int = -1) -> np.ndarray:
        del axis  # the statistic always reduces the last axis
        return _macro_f1_along_last_axis(y, a) - _macro_f1_along_last_axis(y, b)

    result = stats.bootstrap(
        (np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)),
        difference,
        paired=True,
        vectorized=True,
        method="BCa",
        n_resamples=n_resamples,
        confidence_level=level,
        random_state=np.random.default_rng(seed),
        batch=500,
    )
    return {
        "low": float(result.confidence_interval.low),
        "high": float(result.confidence_interval.high),
    }
