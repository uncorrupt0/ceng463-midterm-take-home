"""Utilities are clipped and anchored, the rule breaks near-ties, and sweeps rescale weights."""

import numpy as np
import pandas as pd
import pytest

from ceng463 import config, mcda

CRITERIA = list(config.CRITERIA)


def _utilities() -> pd.DataFrame:
    """Three candidates: A is accurate, B is interpretable, C is cheap but weak."""
    return pd.DataFrame(
        {
            "performance": [0.90, 0.70, 0.40],
            "robustness": [0.60, 0.70, 0.50],
            "interpretability": [0.20, 1.00, 0.80],
            "cost": [0.30, 0.90, 1.00],
            "complexity": [0.50, 0.90, 0.95],
        },
        index=["A", "B", "C"],
    )


def test_configured_weights_sum_to_one_and_cover_every_criterion():
    assert set(config.CRITERIA_WEIGHTS) == set(config.CRITERIA)
    assert sum(config.CRITERIA_WEIGHTS.values()) == pytest.approx(1.0)


def test_performance_utility_is_anchored_at_the_baseline_and_at_a_perfect_score():
    assert mcda.performance_utility(0.425, 0.425) == 0.0
    assert mcda.performance_utility(1.0, 0.425) == 1.0
    assert mcda.performance_utility(0.2, 0.425) == 0.0  # worse than the baseline is clipped
    assert mcda.performance_utility(0.7125, 0.425) == pytest.approx(0.5)


def test_retention_utility_is_clipped_at_the_floor_and_at_one():
    assert mcda.retention_utility(0.5) == 0.0
    assert mcda.retention_utility(0.3) == 0.0
    assert mcda.retention_utility(1.0) == 1.0
    assert mcda.retention_utility(1.2) == 1.0
    assert mcda.retention_utility(0.75) == pytest.approx(0.5)


def test_cost_utility_is_logarithmic_between_its_anchors():
    anchors = (0.01, 100.0)
    assert mcda.log_cost_utility(0.01, anchors) == 1.0
    assert mcda.log_cost_utility(100.0, anchors) == 0.0
    assert mcda.log_cost_utility(1.0, anchors) == pytest.approx(0.5)
    assert mcda.log_cost_utility(1e6, anchors) == 0.0  # beyond the upper anchor is clipped
    assert mcda.log_cost_utility(1e-6, anchors) == 1.0
    fast = mcda.cost_utility(0.01, 0.1)
    assert fast == 1.0
    assert mcda.cost_utility(1.0, 10.0) == pytest.approx(0.5)


def test_weighted_utility_renormalises_the_weights():
    utilities = _utilities()
    weights = pd.Series(config.CRITERIA_WEIGHTS)
    np.testing.assert_allclose(
        mcda.weighted_utility(utilities, weights), mcda.weighted_utility(utilities, 10 * weights)
    )
    expected = (utilities["performance"] * 0.4 + utilities["robustness"] * 0.25) + (
        utilities["interpretability"] * 0.15
        + utilities["cost"] * 0.1
        + utilities["complexity"] * 0.1
    )
    np.testing.assert_allclose(mcda.weighted_utility(utilities, weights), expected)


def test_the_top_score_wins_unless_the_lead_is_within_the_margin():
    interpretability = pd.Series({"A": 0.2, "B": 1.0, "C": 0.8})
    clear = pd.Series({"A": 0.80, "B": 0.70, "C": 0.40})
    assert mcda.select_winner(clear, interpretability) == "A"
    near = pd.Series({"A": 0.705, "B": 0.700, "C": 0.40})
    assert mcda.select_winner(near, interpretability) == "B"  # lead of 0.005, B is more readable
    boundary = pd.Series({"A": 0.710, "B": 0.700, "C": 0.40})
    assert mcda.select_winner(boundary, interpretability) == "B"  # a lead of exactly the margin
    beyond = pd.Series({"A": 0.7101, "B": 0.700, "C": 0.40})
    assert mcda.select_winner(beyond, interpretability) == "A"


def test_a_near_tie_keeps_the_leader_if_it_is_at_least_as_interpretable():
    interpretability = pd.Series({"A": 1.0, "B": 1.0})
    assert mcda.select_winner(pd.Series({"A": 0.700, "B": 0.705}), interpretability) == "B"
    interpretability = pd.Series({"A": 1.0, "B": 0.5})
    assert mcda.select_winner(pd.Series({"A": 0.700, "B": 0.705}), interpretability) == "A"


def test_each_one_at_a_time_weight_vector_sums_to_one_and_keeps_the_ratios():
    utilities = _utilities()
    base = pd.Series(config.CRITERIA_WEIGHTS)
    grid = np.array([0.05, 0.4, 0.7])
    sweep = mcda.one_at_a_time(utilities, base, grid)
    assert len(sweep) == len(base) * len(grid)
    # recompute the score of the first criterion at its third grid value by hand
    row = sweep[(sweep["criterion"] == "performance") & (sweep["weight"] == 0.7)].iloc[0]
    others = base.drop("performance")
    scaled = others * 0.3 / others.sum()
    assert scaled.sum() + 0.7 == pytest.approx(1.0)
    expected = (
        0.7 * utilities.loc["A", "performance"] + (scaled * utilities.loc["A", scaled.index]).sum()
    )
    assert row["A"] == pytest.approx(expected)


def test_a_crossover_is_found_where_the_winner_changes():
    utilities = _utilities()
    base = pd.Series(config.CRITERIA_WEIGHTS)
    sweep = mcda.one_at_a_time(utilities, base, mcda.sensitivity_grid())
    crossovers = mcda.crossover_weights(sweep)
    assert not crossovers.empty
    # A (accurate) wins when performance dominates, B (interpretable) when it matters little
    performance = crossovers[crossovers["criterion"] == "performance"]
    assert performance["winner_before"].tolist()[0] == "B"
    assert performance["winner_after"].tolist()[-1] == "A"
    before, after = performance.iloc[0][["weight_before", "weight_after"]]
    assert after - before == pytest.approx(0.01)


def test_the_sensitivity_grid_covers_the_configured_range_inclusively():
    grid = mcda.sensitivity_grid()
    assert grid[0] == pytest.approx(0.05)
    assert grid[-1] == pytest.approx(0.70)
    assert len(grid) == 66


def test_dirichlet_shares_sum_to_one_and_follow_the_weights():
    utilities = _utilities()
    base = pd.Series(config.CRITERIA_WEIGHTS)
    local = mcda.dirichlet_win_shares(utilities, base * 20, draws=4000, seed=1)
    assert local.sum() == pytest.approx(1.0)
    tilted = mcda.dirichlet_win_shares(
        utilities, pd.Series({c: 20.0 if c == "performance" else 1.0 for c in CRITERIA}), 4000, 1
    )
    assert tilted["A"] > local["A"]
    again = mcda.dirichlet_win_shares(utilities, base * 20, draws=4000, seed=1)
    pd.testing.assert_series_equal(local, again)


def test_min_max_utilities_depend_on_the_candidates_present():
    measures = pd.DataFrame({"f1": [0.5, 0.7, 0.9], "constant": [3.0, 3.0, 3.0]}, index=list("ABC"))
    full = mcda.min_max_utilities(measures)
    assert full["f1"].tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert full["constant"].tolist() == [1.0, 1.0, 1.0]
    without_c = mcda.min_max_utilities(measures.drop(index="C"))
    assert without_c.loc["B", "f1"] == 1.0  # B's utility changed although B did not
