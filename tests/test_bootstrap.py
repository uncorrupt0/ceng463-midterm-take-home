"""The paired bootstrap is exact on toy cases and consistent with scikit-learn."""

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import f1_score

from ceng463.bootstrap import (
    bca_interval,
    bootstrap_differences,
    bootstrap_scores,
    discordant_counts,
    macro_f1_from_counts,
    paired_bootstrap_macro_f1,
    percentile_interval,
)


def _toy(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    noisy = np.where(rng.random(n) < 0.2, 1 - y, y)
    return y, noisy


def test_identical_models_give_zero_interval():
    y, pred = _toy()
    result = paired_bootstrap_macro_f1(y, pred, pred, n_resamples=500)
    assert result["low"] == 0.0
    assert result["high"] == 0.0
    assert result["share_positive"] == 0.0


def test_unit_counts_reproduce_macro_f1():
    y, pred = _toy()
    value = macro_f1_from_counts(y, pred, np.ones((1, len(y)), dtype=int))[0]
    assert value == pytest.approx(f1_score(y, pred, average="macro"))


def test_interval_agrees_with_scipy_percentile_bootstrap():
    y, pred_a = _toy(seed=1)
    _, pred_b = _toy(seed=2)

    def difference(y_true, a, b):
        return f1_score(y_true, a, average="macro") - f1_score(y_true, b, average="macro")

    reference = stats.bootstrap(
        (y, pred_a, pred_b),
        difference,
        paired=True,
        vectorized=False,
        n_resamples=2000,
        method="percentile",
        random_state=0,
    ).confidence_interval
    ours = paired_bootstrap_macro_f1(y, pred_a, pred_b, n_resamples=10_000)
    assert ours["low"] == pytest.approx(reference.low, abs=0.01)
    assert ours["high"] == pytest.approx(reference.high, abs=0.01)


def test_discordant_counts_on_a_hand_case():
    y = np.array([1, 1, 0, 0, 1, 0])
    a = np.array([1, 0, 0, 1, 1, 0])  # right on 0, 2, 4, 5
    b = np.array([1, 1, 1, 1, 0, 0])  # right on 0, 1, 5
    counts = discordant_counts(y, a, b)
    assert counts == {"both_correct": 2, "only_a": 2, "only_b": 1, "both_wrong": 1}
    assert sum(counts.values()) == len(y)


def test_bca_interval_is_zero_for_identical_models():
    y, pred = _toy()
    result = bca_interval(y, pred, pred, n_resamples=500)
    assert result["low"] == 0.0
    assert result["high"] == 0.0


def test_bca_interval_is_close_to_the_percentile_interval_and_contains_the_estimate():
    y, pred_a = _toy(seed=1)
    _, pred_b = _toy(seed=2)
    percentile = paired_bootstrap_macro_f1(y, pred_a, pred_b, n_resamples=10_000)
    bca = bca_interval(y, pred_a, pred_b, n_resamples=10_000)
    estimate = f1_score(y, pred_a, average="macro") - f1_score(y, pred_b, average="macro")
    assert bca["low"] < estimate < bca["high"]
    assert bca["low"] == pytest.approx(percentile["low"], abs=0.03)
    assert bca["high"] == pytest.approx(percentile["high"], abs=0.03)


def test_the_differences_behind_the_interval_are_reproducible_and_paired():
    y, pred_a = _toy(seed=1)
    _, pred_b = _toy(seed=2)
    first = bootstrap_differences(y, pred_a, pred_b, n_resamples=2000, seed=5)
    second = bootstrap_differences(y, pred_a, pred_b, n_resamples=2000, seed=5)
    np.testing.assert_array_equal(first, second)
    reversed_sign = bootstrap_differences(y, pred_b, pred_a, n_resamples=2000, seed=5)
    np.testing.assert_allclose(first, -reversed_sign)  # the same draws score both models
    interval = paired_bootstrap_macro_f1(y, pred_a, pred_b, n_resamples=2000, seed=5)
    assert interval["low"] == pytest.approx(np.quantile(first, 0.025))
    assert interval["share_positive"] == pytest.approx(np.mean(first > 0))


def test_scores_of_two_models_reproduce_the_paired_differences():
    y, pred_a = _toy(seed=1)
    _, pred_b = _toy(seed=2)
    scores_a = bootstrap_scores(y, pred_a, n_resamples=400, seed=7)
    scores_b = bootstrap_scores(y, pred_b, n_resamples=400, seed=7)
    np.testing.assert_allclose(
        scores_a - scores_b, bootstrap_differences(y, pred_a, pred_b, 400, 7)
    )


def test_single_model_interval_brackets_the_estimate_and_is_degenerate_for_a_perfect_model():
    y, pred = _toy(n=800)
    interval = percentile_interval(bootstrap_scores(y, pred, n_resamples=2000), level=0.95)
    assert interval["low"] < f1_score(y, pred, average="macro") < interval["high"]
    perfect = percentile_interval(bootstrap_scores(y, y, n_resamples=200))
    assert perfect["low"] == perfect["high"] == 1.0
