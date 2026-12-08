"""Tree tools: importance aggregation, decision paths, staged curves, agreement, timing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ceng463 import preprocessing, trees
from ceng463.config import ColumnRoles
from tests.conftest import TOY_ROLES

PREDICTORS = (*TOY_ROLES.numeric, *TOY_ROLES.binary, *TOY_ROLES.nominal, *TOY_ROLES.ordinal)


@pytest.fixture
def toy_target(toy_frame: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(1)
    signal = (toy_frame["a"].fillna(10) - 10) / 3 + (toy_frame["group"] == "x") * 1.0
    return pd.Series((signal + rng.normal(0, 0.8, len(toy_frame)) > 0.4).astype(int))


def test_source_predictor_maps_levels_indicators_and_prefers_the_longest_name():
    predictors = ["adls", "adlsc", "dzgroup", "dzclass"]
    assert trees.source_predictor("numeric__adlsc", predictors) == "adlsc"
    assert trees.source_predictor("numeric__missingindicator_adls", predictors) == "adls"
    assert trees.source_predictor("nominal__dzgroup_ARF/MOSF w/Sepsis", predictors) == "dzgroup"
    assert trees.source_predictor("nominal__dzclass_infrequent_sklearn", predictors) == "dzclass"
    with pytest.raises(ValueError, match="does not belong"):
        trees.source_predictor("numeric__unknown", predictors)


def test_aggregation_covers_every_encoded_column_and_keeps_the_total(toy_frame):
    preprocess = preprocessing.build_tree_preprocessor(TOY_ROLES).fit(toy_frame)
    names = preprocess.get_feature_names_out()
    importances = np.random.default_rng(0).random(len(names))
    aggregated = trees.aggregate_importances(names, importances, PREDICTORS)
    assert set(aggregated.index) == set(PREDICTORS)
    assert aggregated.sum() == pytest.approx(importances.sum())
    assert aggregated.is_monotonic_decreasing


def test_split_descriptions_use_the_units_of_the_original_predictor():
    roles = ColumnRoles(
        numeric=("age",),
        binary=("flag",),
        nominal=("group",),
        ordinal=("income",),
        ordinal_levels={"income": ("under $11k", "$11-$25k")},
    )
    describe = trees.describe_split
    assert describe("numeric__age", 61.5, is_left=True, roles=roles) == "age <= 61.5"
    assert describe("numeric__age", 61.5, is_left=False, roles=roles) == "age > 61.5"
    assert describe("nominal__group_Coma", 0.5, is_left=True, roles=roles) == "group is not Coma"
    assert describe("nominal__group_Coma", 0.5, is_left=False, roles=roles) == "group is Coma"
    assert describe("binary__flag", 0.5, is_left=False, roles=roles) == "flag is yes"
    missing = "numeric__missingindicator_age"
    assert describe(missing, 0.5, is_left=False, roles=roles) == "age not recorded"
    assert describe("ordinal__income", 1.5, is_left=True, roles=roles) == "income <= under $11k"
    escaped = describe("ordinal__income", 2.5, is_left=False, roles=roles, latex=True)
    assert escaped == r"income $>$ \$11-\$25k"


def test_leaf_table_agrees_with_the_rows_that_reach_each_leaf(toy_frame, toy_target):
    preprocess = preprocessing.build_tree_preprocessor(TOY_ROLES).fit(toy_frame)
    transformed = preprocess.transform(toy_frame)
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, random_state=0)
    tree.fit(transformed, toy_target)
    table = trees.leaf_table(tree, preprocess.get_feature_names_out(), TOY_ROLES)
    observed = trees.leaf_statistics(tree, transformed, toy_target)
    assert table["n_rows"].sum() == len(toy_frame)
    assert table["leaf"].tolist() == observed.index.tolist()
    np.testing.assert_array_equal(table["n_rows"], observed["n_rows"])
    np.testing.assert_allclose(table["death_share"], observed["death_share"])
    assert (table["conditions"].map(len) == table["depth"]).all()


def test_select_paths_follows_the_rule_and_never_repeats_a_leaf():
    leaves = pd.DataFrame(
        {
            "leaf": [3, 4, 6, 7, 8],
            "n_rows": [200, 30, 120, 80, 60],
            "death_share": [0.10, 0.95, 0.80, 0.52, 0.45],
        }
    )
    chosen = trees.select_paths(leaves, min_rows=50)
    assert chosen["kind"].tolist() == ["high risk", "low risk", "ambiguous"]
    # leaf 4 holds too few rows; the high-risk leaf is therefore 6
    assert chosen["leaf"].tolist() == [6, 3, 7]
    with pytest.raises(ValueError, match="only 2 leaves"):
        trees.select_paths(leaves.iloc[:3], min_rows=50)


def test_staged_macro_f1_equals_scikit_learn_for_every_stage():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 120)
    staged = rng.integers(0, 2, (7, 120))
    expected = [f1_score(y, row, average="macro") for row in staged]
    np.testing.assert_allclose(trees.macro_f1_per_stage(y, staged), expected)


def test_staged_curve_matches_cross_validation_at_the_last_stage(toy_frame, toy_target):
    pipeline = Pipeline(
        [
            ("preprocess", preprocessing.build_tree_preprocessor(TOY_ROLES)),
            ("model", GradientBoostingClassifier(n_estimators=12, random_state=0)),
        ]
    )
    cv = StratifiedKFold(4, shuffle=True, random_state=0)
    curve = trees.staged_cv_curve(pipeline, toy_frame, toy_target, cv, n_jobs=1)
    assert curve["stage"].tolist() == list(range(1, 13))
    assert set(curve.columns) == {"stage", "train_mean", "train_sd", "test_mean", "test_sd"}
    reference = cross_val_score(pipeline, toy_frame, toy_target, cv=cv, scoring="f1_macro")
    assert curve["test_mean"].iloc[-1] == pytest.approx(reference.mean())
    assert curve["test_sd"].iloc[-1] == pytest.approx(reference.std(ddof=1))
    assert curve["train_mean"].iloc[-1] >= curve["test_mean"].iloc[-1]


def test_averaging_gain_equals_the_disagreement_among_trees():
    rng = np.random.default_rng(2)
    probabilities = rng.random((25, 300))
    y = rng.integers(0, 2, 300)
    result = trees.tree_agreement(probabilities, y)
    assert result["tree_brier"] == pytest.approx(result["forest_brier"] + result["ambiguity"])


def test_variance_formula_is_exact_when_trees_have_equal_variance():
    rng = np.random.default_rng(3)
    common = rng.normal(size=400)
    raw = 0.6 * common + 0.8 * rng.normal(size=(30, 400))
    standardised = (raw - raw.mean(axis=1, keepdims=True)) / raw.std(axis=1, ddof=1, keepdims=True)
    result = trees.tree_agreement(standardised, rng.integers(0, 2, 400))
    assert result["sigma2"] == pytest.approx(1.0)
    assert result["formula_variance"] == pytest.approx(result["observed_variance"])


def test_identical_trees_agree_completely_and_independent_trees_do_not():
    rng = np.random.default_rng(4)
    one = rng.random(500)
    same = trees.tree_agreement(np.vstack([one, 2 * one, one + 1]), rng.integers(0, 2, 500))
    assert same["rho"] == pytest.approx(1.0)
    assert same["ambiguity"] > 0  # the trees differ in level but not in ranking
    independent = trees.tree_agreement(rng.random((40, 5000)), rng.integers(0, 2, 5000))
    assert abs(independent["rho"]) < 0.05


def test_timing_reports_every_quantity_with_positive_values(toy_frame, toy_target):
    pipeline = Pipeline(
        [
            ("preprocess", preprocessing.build_tree_preprocessor(TOY_ROLES)),
            ("model", DecisionTreeClassifier(max_depth=4, random_state=0)),
        ]
    )
    result = trees.time_pipeline(
        pipeline, toy_frame, toy_target, toy_frame, fit_repeats=3, predict_repeats=4, warmup=1
    )
    assert set(result) == {
        "fit_s",
        "fit_iqr_s",
        "predict_ms_per_1000",
        "predict_iqr_ms_per_1000",
        "single_row_ms",
    }
    assert result["fit_s"] > 0
    assert result["predict_ms_per_1000"] > 0
    assert result["single_row_ms"] > 0
