"""Search spaces: every grid point is settable, and every family fits and predicts."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

from ceng463 import ames, config, features, models, preprocessing
from ceng463.config import ColumnRoles
from ceng463.splits import make_three_way_split

REGRESSION_ROLES = ColumnRoles(
    numeric=("a", "b"), binary=(), nominal=("group", "grade"), ordinal=()
)


def _spaces() -> dict[str, models.SearchSpace]:
    classification = models.classification_spaces()
    ensembles = {f"classifier_{k}": v for k, v in models.tree_ensemble_spaces().items()}
    regression = {
        f"regressor_{k}": v
        for k, v in models.regression_spaces(REGRESSION_ROLES, np.logspace(-3, 0, 5)).items()
    }
    return {**classification, **ensembles, **regression}


@pytest.mark.parametrize("name", sorted(_spaces()))
def test_every_grid_point_can_be_set_on_the_pipeline(name):
    space = _spaces()[name]
    for params in ParameterGrid(space.grid):
        # ``set_params`` raises ValueError for a misspelled step path; swapped-in steps
        # (naive Bayes representations) make their nested parameters valid only afterwards.
        configured = clone(space.estimator).set_params(**params).get_params()
        assert set(params) <= set(configured)


def test_classification_grid_sizes_match_the_documented_search_spaces():
    sizes = {name: space.size for name, space in models.classification_spaces().items()}
    assert sizes == {"dummy": 1, "logistic": 36, "naive_bayes": 19, "knn": 56}


def test_tree_ensemble_grid_sizes_match_the_documented_search_spaces():
    sizes = {name: space.size for name, space in models.tree_ensemble_spaces().items()}
    assert sizes == {"tree": 1296, "forest": 210, "adaboost": 96, "gradient_boosting": 72}


def test_class_weighting_is_searched_where_the_estimator_supports_it():
    spaces = models.tree_ensemble_spaces()
    assert "model__class_weight" in spaces["tree"].grid
    assert "model__class_weight" in spaces["forest"].grid
    weights = {estimator.class_weight for estimator in spaces["adaboost"].grid["model__estimator"]}
    assert weights == {None, "balanced"}
    assert "model__class_weight" not in spaces["gradient_boosting"].grid


def test_regression_grid_sizes_match_the_documented_search_spaces():
    spaces = models.regression_spaces(REGRESSION_ROLES, np.logspace(-3, 0, 60))
    sizes = {name: space.size for name, space in spaces.items()}
    assert sizes["ridge"] == 60
    assert sizes["lasso"] == 60
    assert sizes["tree"] == 28
    assert sizes["forest"] == 18


def test_logistic_regression_is_not_given_the_deprecated_penalty():
    assert "model__penalty" not in models.logistic_space().grid


def test_factories_return_fresh_objects():
    first, second = models.logistic_space(), models.logistic_space()
    assert first.estimator is not second.estimator
    assert first.estimator["preprocess"] is not second.estimator["preprocess"]


@pytest.mark.parametrize("name", ["dummy", "logistic", "naive_bayes", "knn"])
def test_classifiers_fit_on_real_rows_and_return_probabilities(name, support2):
    X, y = features.support2_features(support2)  # noqa: N806
    parts = make_three_way_split(len(y), y, seed=config.SEED)
    train, validation = parts["train"][:800], parts["val"][:200]
    space = models.classification_spaces()[name]
    grid = space.grid if isinstance(space.grid, dict) else space.grid[0]
    first = {key: values[0] for key, values in grid.items()}
    model = clone(space.estimator).set_params(**first)
    with preprocessing.tolerate_merged_bins(), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        model.fit(X.iloc[train], y.iloc[train])
        probability = model.predict_proba(X.iloc[validation])
    assert probability.shape == (200, 2)
    assert np.isfinite(probability).all()


@pytest.mark.parametrize("name", sorted(models.tree_ensemble_spaces()))
def test_tree_ensembles_fit_on_real_rows_and_return_probabilities(name, support2):
    X, y = features.support2_features(support2)  # noqa: N806
    parts = make_three_way_split(len(y), y, seed=config.SEED)
    train, validation = parts["train"][:600], parts["val"][:150]
    space = models.tree_ensemble_spaces()[name]
    first = {key: values[0] for key, values in space.grid.items()}
    for key in ("model__n_estimators",):
        if key in first:
            first[key] = 20
    model = clone(space.estimator).set_params(**first)
    model.fit(X.iloc[train], y.iloc[train])
    probability = model.predict_proba(X.iloc[validation])
    assert probability.shape == (150, 2)
    assert np.isfinite(probability).all()


@pytest.fixture
def regression_frame() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 300
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.exponential(size=n),
            "group": rng.choice(["x", "y", "z"], n),
            "grade": rng.choice(["p", "q"], n),
        }
    )
    frame.loc[rng.choice(n, 30, replace=False), "a"] = np.nan
    y = 3 * frame["b"] + (frame["group"] == "x") * 2 + rng.normal(size=n)
    return frame, y


@pytest.mark.parametrize("name", sorted(models.regression_spaces(REGRESSION_ROLES, np.ones(2))))
def test_regressors_fit_and_predict_with_missing_values(name, regression_frame):
    frame, y = regression_frame
    space = models.regression_spaces(REGRESSION_ROLES, np.array([0.01, 0.1]))[name]
    grid = space.grid
    first = {key: values[0] for key, values in grid.items()} if isinstance(grid, dict) else {}
    if "model__n_estimators" in first:
        first["model__n_estimators"] = 20
    model = clone(space.estimator).set_params(**first).fit(frame, y)
    prediction = model.predict(frame)
    assert prediction.shape == (len(frame),)
    assert np.isfinite(prediction).all()


def test_polynomial_pipeline_imputes_before_expanding():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        rng.normal(size=(200, len(config.AMES_POLY_FEATURES))), columns=config.AMES_POLY_FEATURES
    )
    frame.iloc[::7, 0] = np.nan
    y = frame.fillna(0).sum(axis=1)
    pipeline = models.polynomial_pipeline(LinearRegression(), degree=3).fit(frame, y)
    n_terms = pipeline["expand"].n_output_features_
    assert n_terms == 55  # five predictors, degree three, no constant
    assert np.isfinite(pipeline.predict(frame)).all()


def test_ames_roles_are_a_schema_rule_not_a_data_statistic():
    frame = pd.DataFrame({"x": [1.0, 2.0], "t": ["u", "v"], config.AMES_TARGET: [1.0, 2.0]})
    roles = ames.ames_roles(frame)
    assert roles.numeric == ("x",)
    assert roles.nominal == ("t",)


def _columns(pipeline) -> set[str]:
    return {c for _, _, cols in pipeline.named_steps["preprocess"].transformers for c in cols}


def test_drop_predictors_removes_columns_from_every_branch_and_keeps_the_rest():
    from sklearn.pipeline import Pipeline

    from tests.conftest import TOY_ROLES

    for builder in (
        preprocessing.build_linear_preprocessor,
        preprocessing.build_naive_bayes_categorical_preprocessor,
        preprocessing.build_tree_preprocessor,
    ):
        pipeline = Pipeline([("preprocess", builder(roles=TOY_ROLES))])
        reduced = models.drop_predictors(pipeline, ["a", "group"])
        assert _columns(reduced) == {"b", "flag", "grade"}
        assert _columns(pipeline) == {"a", "b", "flag", "group", "grade"}


def test_dropped_predictors_are_not_required_at_transform_time(toy_frame):
    from sklearn.pipeline import Pipeline

    from tests.conftest import TOY_ROLES

    pipeline = Pipeline([("preprocess", preprocessing.build_linear_preprocessor(TOY_ROLES))])
    reduced = models.drop_predictors(pipeline, ["a"]).fit(toy_frame)
    transformed = reduced.transform(toy_frame.drop(columns=["a"]))
    assert transformed.shape[0] == len(toy_frame)
