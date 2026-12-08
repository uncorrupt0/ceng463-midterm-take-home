"""Ames cleaning rules, preprocessing and collinearity diagnostics."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso

from ceng463 import ames, config
from ceng463.splits import load_split_indices


def _raw_frame() -> pd.DataFrame:
    n = 12
    frame = pd.DataFrame(
        {
            "Order": np.arange(1, n + 1),
            "PID": np.arange(9000, 9000 + n),
            "MS SubClass": np.arange(n) % 3 * 20,
            "Lot Area": np.arange(n) * 100.0,
            "Neighborhood": ["A", "B", "C"] * 4,
            config.AMES_TARGET: np.arange(n) * 1000.0,
        }
    )
    for column in config.AMES_STRUCTURAL_NA:
        frame[column] = ["NA", "Gd", "Ex"] * 4
    frame.loc[0, "Fence"] = np.nan  # a genuinely empty cell
    return frame


def test_structural_na_is_mapped_only_in_the_documented_columns():
    raw = _raw_frame()
    raw["Neighborhood"] = ["NA", "B", "C"] * 4  # a look-alike outside the list
    cleaned = ames.clean_ames(raw)
    for column in config.AMES_STRUCTURAL_NA:
        assert "NA" not in set(cleaned[column].dropna())
        assert config.AMES_ABSENT_LEVEL in set(cleaned[column])
    assert "NA" in set(cleaned["Neighborhood"])


def test_genuinely_empty_cells_stay_missing():
    cleaned = ames.clean_ames(_raw_frame())
    assert cleaned["Fence"].isna().sum() == 1


def test_identifiers_are_dropped_and_order_becomes_the_row_label():
    cleaned = ames.clean_ames(_raw_frame())
    assert "PID" not in cleaned.columns
    assert "Order" not in cleaned.columns
    assert cleaned.index.name == "Order"
    assert cleaned.index[0] == 1


def test_ms_subclass_is_categorical():
    cleaned = ames.clean_ames(_raw_frame())
    assert not pd.api.types.is_numeric_dtype(cleaned["MS SubClass"])
    assert "MS SubClass" in ames.ames_roles(cleaned).nominal


def test_real_data_has_79_predictors_split_into_35_numeric_and_44_categorical(ames_raw):
    cleaned = ames.clean_ames(ames_raw)
    roles = ames.ames_roles(cleaned)
    assert len(roles.numeric) == 35
    assert len(roles.nominal) == 44
    assert "SalePrice" not in roles.predictors
    assert (cleaned[list(config.AMES_STRUCTURAL_NA)] == "NA").sum().sum() == 0


@pytest.fixture
def ames_raw(ames):
    return ames


@pytest.mark.filterwarnings("ignore:Found unknown categories:UserWarning")  # rare levels, by design
@pytest.mark.parametrize("drop_first", [True, False])
def test_real_data_preprocessors_fit_on_training_rows_and_transform_validation(
    drop_first, ames_raw
):
    cleaned = ames.clean_ames(ames_raw)
    roles = ames.ames_roles(cleaned)
    X, _ = ames.split_target(cleaned)  # noqa: N806
    parts = load_split_indices("ames")
    transformer = ames.build_ames_linear_preprocessor(roles, drop_first=drop_first)
    transformer.fit(X.iloc[parts["train"]])
    transformed = transformer.transform(X.iloc[parts["val"]])
    assert transformed.shape[0] == len(parts["val"])
    assert not np.isnan(transformed).any()


def test_unseen_category_is_encoded_without_error_for_both_encodings():
    train = pd.DataFrame({"n": [1.0, 2.0, 3.0, 4.0] * 30, "c": ["a", "b"] * 60})
    new = pd.DataFrame({"n": [2.0], "c": ["never-seen"]})
    roles = ames.ames_roles(train.assign(**{config.AMES_TARGET: 0.0}))
    for drop_first in (True, False):
        transformer = ames.build_ames_linear_preprocessor(roles, drop_first=drop_first).fit(train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            assert np.isfinite(transformer.transform(new)).all()


def test_lasso_alpha_grid_ends_at_the_penalty_that_zeroes_every_coefficient():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 8))  # noqa: N806
    X = (X - X.mean(0)) / X.std(0)  # noqa: N806
    y = X @ np.array([3, -2, 0, 0, 1, 0, 0, 0.5]) + rng.normal(size=400)
    grid = ames.lasso_alpha_grid(X, y, n=60)
    assert len(grid) == 60
    assert np.all(np.diff(np.log10(grid)) > 0)
    assert grid[-1] / grid[0] == pytest.approx(1e4)
    assert not Lasso(alpha=grid[-1] * 1.0001, tol=1e-10).fit(X, y).coef_.any()
    assert Lasso(alpha=grid[-1] * 0.9, tol=1e-10).fit(X, y).coef_.any()


def test_variance_inflation_is_one_for_independent_columns_and_large_for_collinear_ones():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 4))  # noqa: N806
    independent = ames.variance_inflation(X, list("abcd"))
    assert independent.between(1.0, 1.05).all()
    collinear = np.column_stack([X, X[:, 0] + 0.05 * rng.normal(size=3000)])
    inflated = ames.variance_inflation(collinear, list("abcde"))
    assert inflated["a"] > 100
    assert inflated["e"] > 100
    assert inflated["b"] < 1.05


def test_condition_number_grows_with_collinearity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))  # noqa: N806
    nearly_duplicate = np.column_stack([X, X[:, 0] + 1e-3 * rng.normal(size=500)])
    assert ames.condition_number(nearly_duplicate) > 100 * ames.condition_number(X)


def test_correlated_pairs_lists_each_pair_once_strongest_first():
    rng = np.random.default_rng(0)
    base, other = rng.normal(size=500), rng.normal(size=500)
    frame = pd.DataFrame(
        {
            "a": base,
            "b": base + 0.1 * rng.normal(size=500),
            "c": other,
            "d": other + 0.5 * rng.normal(size=500),
        }
    )
    pairs = ames.correlated_pairs(frame, tuple(frame.columns), threshold=0.75)
    listed = list(zip(pairs["first"], pairs["second"], strict=True))
    assert listed == [("a", "b"), ("c", "d")]
    assert abs(pairs["r"].iloc[0]) > abs(pairs["r"].iloc[1])
