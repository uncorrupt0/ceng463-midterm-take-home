"""Library behaviour that the study code depends on; a version change fails loudly here."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge, lasso_path
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, validation_curve
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def test_logistic_regression_is_fitted_without_the_deprecated_penalty_argument():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 3)), np.r_[np.zeros(30), np.ones(30)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LogisticRegression(l1_ratio=0.5, C=1.0, solver="saga", max_iter=500).fit(X, y)


def test_adaboost_has_no_algorithm_parameter():
    assert "algorithm" not in AdaBoostClassifier().get_params()


def test_kbins_discretizer_accepts_a_quantile_method():
    assert "quantile_method" in KBinsDiscretizer().get_params()


def test_scipy_bootstrap_supports_paired_resampling():
    assert "paired" in inspect.signature(stats.bootstrap).parameters


def test_lasso_path_returns_alphas_and_one_coefficient_vector_per_alpha():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(80, 4)), rng.normal(size=80)
    alphas, coefficients, _ = lasso_path(X, y, alphas=[1.0, 0.1, 0.01])
    assert alphas.shape == (3,)
    assert coefficients.shape == (4, 3)


def test_validation_curve_accepts_none_as_a_parameter_value():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(120, 3)), rng.normal(size=120)
    train, test = validation_curve(
        DecisionTreeRegressor(random_state=0),
        X,
        y,
        param_name="max_depth",
        param_range=[1, 3, None],
        cv=KFold(4),
        scoring="neg_root_mean_squared_error",
    )
    assert train.shape == test.shape == (3, 4)


def test_transformed_target_regressor_back_transforms_to_the_original_units():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    y = np.exp(1 + X[:, 0] + 0.1 * rng.normal(size=100))
    model = TransformedTargetRegressor(Ridge(), func=np.log, inverse_func=np.exp).fit(X, y)
    assert (model.predict(X) > 0).all()


def test_dummy_estimators_accept_text_and_missing_predictors():
    frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": ["x", "y", None, "x"]})
    DummyClassifier(strategy="most_frequent").fit(frame, [0, 0, 1, 0])
    DummyRegressor(strategy="median").fit(frame, [1.0, 2.0, 3.0, 4.0])


def _binary_problem(n: int = 300):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.8, n) > 0).astype(int)
    return X, y


def test_adaboost_rejects_the_removed_algorithm_argument():
    X, y = _binary_problem()
    with pytest.raises(TypeError):
        AdaBoostClassifier(algorithm="SAMME").fit(X, y)  # type: ignore[call-arg]


def test_entropy_and_log_loss_grow_identical_trees():
    X, y = _binary_problem()
    entropy = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=0).fit(X, y)
    log_loss = DecisionTreeClassifier(criterion="log_loss", max_depth=4, random_state=0).fit(X, y)
    np.testing.assert_array_equal(entropy.tree_.feature, log_loss.tree_.feature)
    np.testing.assert_array_equal(entropy.tree_.threshold, log_loss.tree_.threshold)


def test_forest_accepts_a_callable_out_of_bag_score_in_the_selection_metric():
    X, y = _binary_problem()

    def macro_f1(y_true, y_pred):
        return f1_score(y_true, y_pred, average="macro")

    forest = RandomForestClassifier(
        n_estimators=60, oob_score=macro_f1, bootstrap=True, random_state=0
    ).fit(X, y)
    predicted = forest.oob_decision_function_.argmax(axis=1)
    assert forest.oob_score_ == pytest.approx(f1_score(y, predicted, average="macro"))


@pytest.mark.parametrize("booster", [AdaBoostClassifier, GradientBoostingClassifier])
def test_boosting_yields_one_prediction_per_stage_and_ends_at_predict(booster):
    X, y = _binary_problem()
    model = booster(n_estimators=15, random_state=0).fit(X, y)
    stages = list(model.staged_predict(X))
    assert len(stages) == 15
    np.testing.assert_array_equal(stages[-1], model.predict(X))


def test_pruning_path_starts_at_zero_and_increases():
    X, y = _binary_problem()
    path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y)
    assert path.ccp_alphas[0] == 0.0
    assert (np.diff(path.ccp_alphas) >= 0).all()
