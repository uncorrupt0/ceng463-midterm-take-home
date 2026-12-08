"""Preprocessing statistics come from the fitted rows only, and unseen categories are handled."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import CategoricalNB

from ceng463 import config, features, preprocessing
from ceng463.splits import make_three_way_split
from tests.conftest import TOY_ROLES

BUILDERS = {
    "linear": preprocessing.build_linear_preprocessor,
    "knn": preprocessing.build_knn_preprocessor,
    "naive_bayes_categorical": preprocessing.build_naive_bayes_categorical_preprocessor,
    "naive_bayes_gaussian": preprocessing.build_naive_bayes_gaussian_preprocessor,
    "tree": preprocessing.build_tree_preprocessor,
}


def test_preprocessor_fits_on_training_rows_only(toy_frame):
    train, held_out = toy_frame.iloc[:300], toy_frame.iloc[300:]
    transformer = preprocessing.build_linear_preprocessor(TOY_ROLES).fit(train)
    numeric = transformer.named_transformers_["numeric"]
    medians = numeric.named_steps["impute"].statistics_
    assert medians == pytest.approx(train[["a", "b"]].median().to_numpy())
    imputed_means = train[["a", "b"]].fillna(train[["a", "b"]].median()).mean().to_numpy()
    scaler_means = numeric.named_steps["scale"].mean_
    # The third column is the missing-value indicator of "a", appended by the imputer.
    assert scaler_means[:2] == pytest.approx(imputed_means)
    assert scaler_means[2] == pytest.approx(train["a"].isna().mean())
    # The held-out rows must not have influenced the fitted statistics.
    assert medians != pytest.approx(toy_frame[["a", "b"]].median().to_numpy())
    assert transformer.transform(held_out).shape[0] == len(held_out)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_unknown_category_is_handled(name, toy_frame):
    transformer = BUILDERS[name](roles=TOY_ROLES)
    with preprocessing.tolerate_merged_bins():
        transformer.fit(toy_frame.iloc[:300])
    unseen = toy_frame.iloc[300:305].copy()
    unseen["group"] = "never-seen"
    unseen["grade"] = "never-seen"
    transformed = transformer.transform(unseen)
    assert transformed.shape[0] == 5
    assert not np.isnan(transformed).any()


def test_unknown_code_is_smoothed_by_categorical_naive_bayes(toy_frame):
    train = toy_frame.iloc[:300]
    target = (train["b"] > train["b"].median()).astype(int)
    transformer = preprocessing.build_naive_bayes_categorical_preprocessor(roles=TOY_ROLES)
    with preprocessing.tolerate_merged_bins():
        encoded = transformer.fit_transform(train)
    model = CategoricalNB(min_categories=config.UNKNOWN_CODE + 1).fit(encoded, target)
    unseen = toy_frame.iloc[300:305].copy()
    unseen["group"] = "never-seen"
    probabilities = model.predict_proba(transformer.transform(unseen))
    assert np.isfinite(probabilities).all()


def test_support2_has_32_predictors_and_no_overlap_with_dropped(support2):
    X, y = features.support2_features(support2)
    assert X.shape[1] == 32
    assert not set(X.columns) & set(config.SUPPORT2_DROPPED)
    assert set(y.unique()) == {0, 1}


def test_binary_predictors_have_no_missing_values(support2):
    X, _ = features.support2_features(support2)
    assert not X[list(config.SUPPORT2_ROLES.binary)].isna().any().any()


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_real_data_pipelines_fit_on_training_and_transform_validation(name, support2):
    X, y = features.support2_features(support2)
    parts = make_three_way_split(len(y), y, seed=config.SEED)
    train, validation = X.iloc[parts["train"]], X.iloc[parts["val"]]
    transformer = BUILDERS[name]()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with preprocessing.tolerate_merged_bins():
            transformer.fit(train)
        transformed = transformer.transform(validation)
    assert transformed.shape[0] == len(validation)
    assert not pd.DataFrame(transformed).isna().any().any()
