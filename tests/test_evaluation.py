"""Search runner, metric helpers, threshold choice and the fixed error-selection rules."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from ceng463 import config, evaluation


def test_threshold_grid_runs_from_five_to_ninety_five_percent():
    grid = evaluation.threshold_grid()
    assert grid[0] == 0.05
    assert grid[-1] == 0.95
    assert len(grid) == 91
    assert np.allclose(np.diff(grid), 0.01)


def test_binary_metrics_match_a_hand_computed_case():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.6, 0.1, 0.1, 0.2, 0.3])
    result = evaluation.binary_metrics(y, p, threshold=0.5)
    # Predictions: 1 1 0 1 0 0 0 0 -> tp=2, fn=1, fp=1, tn=4.
    assert (result["tp"], result["fn"], result["fp"], result["tn"]) == (2, 1, 1, 4)
    assert result["accuracy"] == pytest.approx(6 / 8)
    assert result["recall_death"] == pytest.approx(2 / 3)
    assert result["precision_death"] == pytest.approx(2 / 3)
    assert result["fnr"] == pytest.approx(1 / 3)
    assert result["fpr"] == pytest.approx(1 / 5)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_binary_metrics_of_a_constant_predictor_are_defined():
    y = np.array([1, 0, 0, 0])
    result = evaluation.binary_metrics(y, np.full(4, 0.25), threshold=0.5)
    assert result["recall_death"] == 0.0
    assert result["precision_death"] == 0.0
    assert result["accuracy"] == pytest.approx(0.75)


def test_choose_threshold_returns_a_grid_value_and_prefers_the_lowest_on_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 500), 0, 1)
    curve = evaluation.threshold_curve(y, p)
    chosen = evaluation.choose_threshold(curve)
    assert chosen in set(curve["threshold"])
    assert curve.loc[curve["threshold"] == chosen, "macro_f1"].item() == curve["macro_f1"].max()
    tied = pd.DataFrame({"threshold": [0.2, 0.3, 0.4], "macro_f1": [0.5, 0.6, 0.6]})
    assert evaluation.choose_threshold(tied) == 0.3


def _errors() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 60
    y_true = rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "id": np.arange(100, 100 + n),
            "y_true": y_true,
            "probability": np.round(rng.uniform(0, 1, n), 1),  # rounded: many ties
            "n_missing": rng.integers(0, 6, n),
        }
    )


def test_select_errors_returns_twelve_distinct_rows_in_four_groups():
    chosen = evaluation.select_errors(_errors(), threshold=0.5)
    assert len(chosen) == 4 * config.ERRORS_PER_GROUP
    assert chosen["id"].is_unique
    assert chosen["group"].value_counts().eq(config.ERRORS_PER_GROUP).all()


def test_select_errors_is_deterministic_and_independent_of_row_order():
    frame = _errors()
    first = evaluation.select_errors(frame, threshold=0.4)
    shuffled = frame.sample(frac=1.0, random_state=0)
    second = evaluation.select_errors(shuffled, threshold=0.4)
    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))


def test_select_errors_applies_each_rule_and_breaks_ties_by_id():
    frame = pd.DataFrame(
        {
            "id": [5, 4, 3, 2, 1, 6, 7, 8, 9, 10, 11, 12],
            "y_true": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            "probability": [0.1, 0.1, 0.1, 0.2, 0.4, 0.9, 0.9, 0.8, 0.7, 0.6, 0.55, 0.52],
            "n_missing": [0, 0, 0, 0, 0, 3, 3, 3, 3, 4, 2, 1],
        }
    )
    chosen = evaluation.select_errors(frame, threshold=0.5, per_group=2)
    by_group = chosen.groupby("group")["id"].apply(list)
    # Lowest probabilities among false negatives tie at 0.1, so the smaller ids win.
    assert by_group["confident miss"] == [3, 4]
    # Highest probabilities among false positives tie at 0.9: ids 6 and 7.
    assert by_group["confident false alarm"] == [6, 7]
    # Closest to 0.5 among the rest: 0.52 (id 12) then 0.55 (id 11).
    assert by_group["near threshold"] == [12, 11]
    # Most missing labs among the rest: id 10 has 4, then ids 8 and 9 tie at 3, so id 8.
    assert by_group["most missing labs"] == [10, 8]


def test_error_breakdown_counts_false_negatives_and_positives():
    frame = pd.DataFrame(
        {
            "y_true": [1, 1, 0, 0, 1, 0],
            "y_pred": [0, 1, 1, 0, 1, 0],
            "group": ["a", "a", "a", "b", "b", "b"],
        }
    )
    summary = evaluation.error_breakdown(frame, "group").set_index("group")
    assert summary.loc["a", "errors"] == 2
    assert summary.loc["a", "false_negatives"] == 1
    assert summary.loc["a", "false_positives"] == 1
    assert summary.loc["b", "errors"] == 0
    assert summary.loc["a", "error_rate"] == pytest.approx(2 / 3)


def test_best_cv_scores_report_errors_with_their_natural_sign():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc"))  # noqa: N806
    y = X["a"] * 3 + rng.normal(size=120)
    cv = KFold(5, shuffle=True, random_state=0)
    search = evaluation.tune(
        Ridge(),
        {"alpha": [0.1, 10.0]},
        X,
        y,
        cv=cv,
        scoring=evaluation.REGRESSION_METRICS,
        refit=evaluation.REGRESSION_SCORING,
    )
    scores = evaluation.best_cv_scores(search)
    assert scores["rmse"][0] > 0
    assert scores["mae"][0] > 0
    assert scores["rmse"][1] >= 0
    assert evaluation.n_configurations(search) == 2


def test_regression_metrics_use_the_units_of_the_response():
    y = np.array([100.0, 200.0, 300.0])
    prediction = np.array([110.0, 190.0, 330.0])
    result = evaluation.regression_metrics(y, prediction)
    assert result["mae"] == pytest.approx(50 / 3)
    assert result["rmse"] == pytest.approx(np.sqrt((100 + 100 + 900) / 3))


def test_binary_metrics_accept_the_labels_of_a_models_own_decision_rule():
    y = np.array([0, 1, 1, 0])
    probability = np.array([0.2, 0.5, 0.9, 0.5])
    default = evaluation.binary_metrics(y, probability)  # ties count as deaths
    own = evaluation.binary_metrics(y, probability, predicted=np.array([0, 0, 1, 0]))
    assert default["tp"] == 2 and default["fp"] == 1
    assert own["tp"] == 1 and own["fn"] == 1 and own["fp"] == 0
    assert own["roc_auc"] == default["roc_auc"]  # threshold-free metrics are unchanged
