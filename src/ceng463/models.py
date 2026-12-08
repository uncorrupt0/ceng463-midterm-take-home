"""Model families and their hyperparameter search spaces.

Each factory returns fresh estimator objects, because scikit-learn pipelines are
fitted in place and a shared object would carry state from one search to the next.
Every preprocessing step is part of the pipeline, so cross-validation refits it on
the training rows of each fold only.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ceng463 import config
from ceng463.ames import build_ames_linear_preprocessor, build_ames_tree_preprocessor
from ceng463.config import ColumnRoles
from ceng463.preprocessing import (
    build_knn_preprocessor,
    build_linear_preprocessor,
    build_naive_bayes_categorical_preprocessor,
    build_naive_bayes_gaussian_preprocessor,
    build_tree_preprocessor,
)

Grid = Mapping[str, Any] | Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class SearchSpace:
    """A model pipeline together with the hyperparameter grid that is searched."""

    name: str
    estimator: BaseEstimator
    grid: Grid

    @property
    def size(self) -> int:
        """Number of hyperparameter settings in the grid."""
        return len(ParameterGrid(self.grid))


# --- Classification -------------------------------------------------------------------

LOGISTIC_C: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
LOGISTIC_L1_RATIO: tuple[float, ...] = (0.0, 0.5, 1.0)
NAIVE_BAYES_BINS: tuple[int, ...] = (5, 10, 15)
NAIVE_BAYES_ALPHA: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0)
GAUSSIAN_VAR_SMOOTHING: tuple[float, ...] = (1e-9, 1e-6, 1e-3, 1e-1)
KNN_NEIGHBORS: tuple[int, ...] = (3, 5, 9, 15, 25, 41, 65)
LOGISTIC_MAX_ITER: int = 5000


def dummy_classifier_space() -> SearchSpace:
    """Majority-class baseline; the empty grid makes it one candidate on the shared folds."""
    pipeline = Pipeline([("model", DummyClassifier(strategy="most_frequent"))])
    return SearchSpace("dummy", pipeline, {})


def logistic_space() -> SearchSpace:
    """Logistic regression with elastic-net regularisation.

    ``l1_ratio`` of 0, 0.5 and 1 gives an L2, an elastic-net and an L1 penalty. The
    deprecated ``penalty`` argument is therefore not passed.
    """
    pipeline = Pipeline(
        [
            ("preprocess", build_linear_preprocessor()),
            (
                "model",
                LogisticRegression(
                    solver="saga", max_iter=LOGISTIC_MAX_ITER, random_state=config.SEED
                ),
            ),
        ]
    )
    grid = {
        "model__C": list(LOGISTIC_C),
        "model__l1_ratio": list(LOGISTIC_L1_RATIO),
        "model__class_weight": [None, "balanced"],
    }
    return SearchSpace("logistic", pipeline, grid)


def naive_bayes_space() -> SearchSpace:
    """Naive Bayes in two representations, searched jointly.

    The categorical representation (quantile-binned numerics plus coded categories)
    is paired with ``CategoricalNB``; the Gaussian representation (Yeo-Johnson
    transformed numerics only) with ``GaussianNB``.
    """
    min_categories = config.UNKNOWN_CODE + 1
    pipeline = Pipeline(
        [
            ("preprocess", build_naive_bayes_categorical_preprocessor()),
            ("model", CategoricalNB(min_categories=min_categories)),
        ]
    )
    grid = [
        {
            "preprocess": [build_naive_bayes_categorical_preprocessor()],
            "preprocess__numeric__discretize__n_bins": list(NAIVE_BAYES_BINS),
            "model": [CategoricalNB(min_categories=min_categories)],
            "model__alpha": list(NAIVE_BAYES_ALPHA),
        },
        {
            "preprocess": [build_naive_bayes_gaussian_preprocessor()],
            "model": [GaussianNB()],
            "model__var_smoothing": list(GAUSSIAN_VAR_SMOOTHING),
        },
    ]
    return SearchSpace("naive_bayes", pipeline, grid)


def knn_space() -> SearchSpace:
    """k-nearest neighbours; the scaler is a controlled preprocessing hyperparameter."""
    pipeline = Pipeline(
        [
            ("preprocess", build_knn_preprocessor()),
            ("model", KNeighborsClassifier()),
        ]
    )
    grid = {
        "preprocess__numeric__scale": [StandardScaler(), RobustScaler()],
        "model__n_neighbors": list(KNN_NEIGHBORS),
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    }
    return SearchSpace("knn", pipeline, grid)


def classification_spaces() -> dict[str, SearchSpace]:
    """Return the four classification search spaces, keyed by name."""
    spaces = [dummy_classifier_space(), logistic_space(), naive_bayes_space(), knn_space()]
    return {space.name: space for space in spaces}


# --- Trees and ensembles (classification) ---------------------------------------------

CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")
TREE_CRITERIA: tuple[str, ...] = ("gini", "entropy")
TREE_CLF_DEPTHS: tuple[int | None, ...] = (2, 3, 4, 5, 6, 8, 10, 14, None)
TREE_CLF_MIN_LEAF: tuple[int, ...] = (1, 5, 10, 20, 40, 80)
TREE_CCP_ALPHA: tuple[float, ...] = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
FOREST_CLF_MAX_FEATURES: tuple[str | float, ...] = ("sqrt", "log2", 0.3, 0.5, 1.0)
FOREST_CLF_DEPTHS: tuple[int | None, ...] = (4, 6, 8, 12, 16, 24, None)
FOREST_CLF_MIN_LEAF: tuple[int, ...] = (1, 5, 15)
ADABOOST_BASE_DEPTHS: tuple[int, ...] = (1, 2, 3)
ADABOOST_ESTIMATORS: tuple[int, ...] = (50, 100, 200, 400)
ADABOOST_RATES: tuple[float, ...] = (0.05, 0.1, 0.5, 1.0)
GB_ESTIMATORS: tuple[int, ...] = (100, 300, 600)
GB_RATES: tuple[float, ...] = (0.01, 0.05, 0.1, 0.2)
GB_DEPTHS: tuple[int, ...] = (2, 3, 5)
GB_SUBSAMPLE: tuple[float, ...] = (0.8, 1.0)


def tree_classifier_space() -> SearchSpace:
    """Decision tree over the impurity criterion and three complexity controls.

    Depth, minimum leaf size and the cost-complexity penalty are tuned together, and
    class weighting is part of the search so that the tree can move its operating
    point as the balanced logistic regression does.
    """
    pipeline = Pipeline(
        [
            ("preprocess", build_tree_preprocessor()),
            ("model", DecisionTreeClassifier(random_state=config.SEED)),
        ]
    )
    grid = {
        "model__criterion": list(TREE_CRITERIA),
        "model__max_depth": list(TREE_CLF_DEPTHS),
        "model__min_samples_leaf": list(TREE_CLF_MIN_LEAF),
        "model__ccp_alpha": list(TREE_CCP_ALPHA),
        "model__class_weight": list(CLASS_WEIGHTS),
    }
    return SearchSpace("tree", pipeline, grid)


def forest_classifier_space() -> SearchSpace:
    """Random forest over feature subsampling, depth and leaf size, with a fixed forest size.

    The number of trees is studied separately with a validation curve, because more
    trees do not overfit and a grid over it would only add cost.
    """
    pipeline = Pipeline(
        [
            ("preprocess", build_tree_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=config.FOREST_TREES_FIXED, random_state=config.SEED, n_jobs=1
                ),
            ),
        ]
    )
    grid = {
        "model__max_features": list(FOREST_CLF_MAX_FEATURES),
        "model__max_depth": list(FOREST_CLF_DEPTHS),
        "model__min_samples_leaf": list(FOREST_CLF_MIN_LEAF),
        "model__class_weight": list(CLASS_WEIGHTS),
    }
    return SearchSpace("forest", pipeline, grid)


def adaboost_space() -> SearchSpace:
    """AdaBoost (SAMME) over the weak learner, the number of rounds and the learning rate.

    The weak learner is a shallow tree whose class weighting is part of the grid.
    """
    pipeline = Pipeline(
        [
            ("preprocess", build_tree_preprocessor()),
            ("model", AdaBoostClassifier(random_state=config.SEED)),
        ]
    )
    grid = {
        "model__estimator": [
            DecisionTreeClassifier(max_depth=depth, class_weight=weight, random_state=config.SEED)
            for depth in ADABOOST_BASE_DEPTHS
            for weight in CLASS_WEIGHTS
        ],
        "model__n_estimators": list(ADABOOST_ESTIMATORS),
        "model__learning_rate": list(ADABOOST_RATES),
    }
    return SearchSpace("adaboost", pipeline, grid)


def gradient_boosting_space() -> SearchSpace:
    """Gradient boosting over rounds, learning rate, tree depth and row subsampling.

    The estimator has no class-weight argument, so it is searched without one.
    """
    pipeline = Pipeline(
        [
            ("preprocess", build_tree_preprocessor()),
            ("model", GradientBoostingClassifier(random_state=config.SEED)),
        ]
    )
    grid = {
        "model__n_estimators": list(GB_ESTIMATORS),
        "model__learning_rate": list(GB_RATES),
        "model__max_depth": list(GB_DEPTHS),
        "model__subsample": list(GB_SUBSAMPLE),
    }
    return SearchSpace("gradient_boosting", pipeline, grid)


def tree_ensemble_spaces() -> dict[str, SearchSpace]:
    """Return the four tree-based classification search spaces, keyed by name."""
    spaces = [
        tree_classifier_space(),
        forest_classifier_space(),
        adaboost_space(),
        gradient_boosting_space(),
    ]
    return {space.name: space for space in spaces}


# --- Regression -----------------------------------------------------------------------

RIDGE_ALPHAS: np.ndarray = np.logspace(-2, 5, 60)
TREE_DEPTHS: tuple[int | None, ...] = (2, 4, 6, 8, 10, 12, None)
TREE_MIN_LEAF: tuple[int, ...] = (1, 5, 10, 20)
FOREST_TREES: tuple[int, ...] = (200, 500)
FOREST_MAX_FEATURES: tuple[float, ...] = (0.33, 0.5, 1.0)
FOREST_MIN_LEAF: tuple[int, ...] = (1, 3, 5)
LASSO_MAX_ITER: int = 20000
LASSO_TOL: float = 1e-4
CURVE_DEPTHS: tuple[int | None, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, None)
POLYNOMIAL_DEGREES: tuple[int, ...] = (1, 2, 3, 4)


def dummy_regressor_space(strategy: str) -> SearchSpace:
    """Constant predictor: the training mean or median (the target is right-skewed)."""
    pipeline = Pipeline([("model", DummyRegressor(strategy=strategy))])
    return SearchSpace(f"dummy_{strategy}", pipeline, {})


def ols_space(roles: ColumnRoles) -> SearchSpace:
    """Ordinary least squares, the unregularised reference."""
    pipeline = Pipeline(
        [
            ("preprocess", build_ames_linear_preprocessor(roles, drop_first=True)),
            ("model", LinearRegression()),
        ]
    )
    return SearchSpace("ols", pipeline, {})


def ridge_space(roles: ColumnRoles) -> SearchSpace:
    """Ridge regression over a logarithmic grid of penalties."""
    pipeline = Pipeline(
        [
            ("preprocess", build_ames_linear_preprocessor(roles, drop_first=False)),
            ("model", Ridge()),
        ]
    )
    return SearchSpace("ridge", pipeline, {"model__alpha": list(RIDGE_ALPHAS)})


def lasso_space(roles: ColumnRoles, alphas: np.ndarray) -> SearchSpace:
    """Lasso over penalties derived from the training set (see ``lasso_alpha_grid``)."""
    pipeline = Pipeline(
        [
            ("preprocess", build_ames_linear_preprocessor(roles, drop_first=False)),
            ("model", Lasso(max_iter=LASSO_MAX_ITER, tol=LASSO_TOL, random_state=config.SEED)),
        ]
    )
    return SearchSpace("lasso", pipeline, {"model__alpha": list(alphas)})


def tree_space(roles: ColumnRoles) -> SearchSpace:
    """Regression tree over depth and minimum leaf size."""
    pipeline = Pipeline(
        [
            ("preprocess", build_ames_tree_preprocessor(roles)),
            ("model", DecisionTreeRegressor(random_state=config.SEED)),
        ]
    )
    grid = {
        "model__max_depth": list(TREE_DEPTHS),
        "model__min_samples_leaf": list(TREE_MIN_LEAF),
    }
    return SearchSpace("tree", pipeline, grid)


def forest_space(roles: ColumnRoles) -> SearchSpace:
    """Random forest over size, feature subsampling and minimum leaf size."""
    pipeline = Pipeline(
        [
            ("preprocess", build_ames_tree_preprocessor(roles)),
            ("model", RandomForestRegressor(random_state=config.SEED, n_jobs=1)),
        ]
    )
    grid = {
        "model__n_estimators": list(FOREST_TREES),
        "model__max_features": list(FOREST_MAX_FEATURES),
        "model__min_samples_leaf": list(FOREST_MIN_LEAF),
    }
    return SearchSpace("forest", pipeline, grid)


def regression_spaces(roles: ColumnRoles, lasso_alphas: np.ndarray) -> dict[str, SearchSpace]:
    """Return the regression search spaces, keyed by name."""
    spaces = [
        dummy_regressor_space("mean"),
        dummy_regressor_space("median"),
        ols_space(roles),
        ridge_space(roles),
        lasso_space(roles, lasso_alphas),
        tree_space(roles),
        forest_space(roles),
    ]
    return {space.name: space for space in spaces}


def polynomial_pipeline(model: BaseEstimator, degree: int = 1) -> Pipeline:
    """Polynomial regression on a few numeric columns: impute, expand, scale, fit.

    Imputation precedes the expansion so that powers are never taken of missing values.
    """
    select = ColumnTransformer(
        [("numeric", SimpleImputer(strategy="median"), list(config.AMES_POLY_FEATURES))],
        remainder="drop",
    )
    return Pipeline(
        [
            ("select", select),
            ("expand", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


def drop_predictors(pipeline: Pipeline, columns: Sequence[str]) -> Pipeline:
    """Return an unfitted copy of ``pipeline`` whose preprocessing ignores ``columns``.

    The copy keeps every other setting, so a feature-set ablation changes the inputs
    and nothing else.
    """
    removed = set(columns)
    copy = clone(pipeline)
    preprocess = copy.named_steps["preprocess"]
    preprocess.set_params(
        transformers=[
            (name, transformer, [c for c in selected if c not in removed])
            for name, transformer, selected in preprocess.transformers
        ]
    )
    return copy
