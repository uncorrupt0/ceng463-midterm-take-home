"""Corruption is reproducible, keeps missing cells missing and respects the training range."""

import numpy as np
import pandas as pd
import pytest

from ceng463.robustness import (
    corrupt_numeric_features,
    degradation_area,
    mask_completely_at_random,
    retention,
    training_bounds,
)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"u": rng.normal(0, 1, 200), "v": rng.uniform(0, 5, 200), "w": 1.0})
    frame.loc[::7, "u"] = np.nan
    return frame


def test_corruption_is_reproducible():
    frame = _frame()
    columns = ["u", "v"]
    scale, bounds = frame[columns].std(), training_bounds(frame, columns)
    first = corrupt_numeric_features(frame, columns, scale, bounds, 1.0, seed=7)
    second = corrupt_numeric_features(frame, columns, scale, bounds, 1.0, seed=7)
    other = corrupt_numeric_features(frame, columns, scale, bounds, 1.0, seed=8)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(other)


def test_missing_cells_stay_missing_and_other_columns_are_unchanged():
    frame = _frame()
    columns = ["u", "v"]
    corrupted = corrupt_numeric_features(
        frame, columns, frame[columns].std(), training_bounds(frame, columns), 1.5, seed=1
    )
    assert corrupted["u"].isna().equals(frame["u"].isna())
    pd.testing.assert_series_equal(corrupted["w"], frame["w"])


def test_values_stay_within_the_training_range_and_zero_severity_is_identity():
    frame = _frame()
    columns = ["u", "v"]
    scale, bounds = frame[columns].std(), training_bounds(frame, columns)
    corrupted = corrupt_numeric_features(frame, columns, scale, bounds, 1.5, seed=2)
    assert corrupted[columns].min().ge(bounds.loc["min"]).all()
    assert corrupted[columns].max().le(bounds.loc["max"]).all()
    unchanged = corrupt_numeric_features(frame, columns, scale, bounds, 0.0, seed=2)
    pd.testing.assert_frame_equal(unchanged, frame)


def test_masking_removes_the_requested_share_of_observed_cells_only():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(4000, 3)), columns=["u", "v", "w"])
    frame.loc[::5, "u"] = np.nan
    masked = mask_completely_at_random(frame, ["u", "v"], rate=0.25, seed=4)
    observed = frame[["u", "v"]].notna()
    removed = observed & masked[["u", "v"]].isna()
    assert removed.to_numpy().sum() / observed.to_numpy().sum() == pytest.approx(0.25, abs=0.02)
    assert masked["u"].isna()[frame["u"].isna()].all()  # already missing stays missing
    pd.testing.assert_series_equal(masked["w"], frame["w"])
    kept = masked[["u", "v"]].notna()
    pd.testing.assert_frame_equal(masked[["u", "v"]][kept], frame[["u", "v"]][kept])


def test_masking_is_reproducible_and_zero_rate_is_identity():
    frame = _frame()
    pd.testing.assert_frame_equal(
        mask_completely_at_random(frame, ["u", "v"], 0.3, seed=1),
        mask_completely_at_random(frame, ["u", "v"], 0.3, seed=1),
    )
    pd.testing.assert_frame_equal(mask_completely_at_random(frame, ["u", "v"], 0.0, seed=1), frame)


def test_a_flat_curve_has_area_equal_to_its_level_and_retention_one():
    severities = np.array([0.0, 0.25, 0.5, 1.0, 1.5])
    flat = np.full(5, 0.7)
    assert degradation_area(severities, flat) == pytest.approx(0.7)
    assert retention(severities, flat) == pytest.approx(1.0)


def test_area_uses_the_trapezoid_rule_on_unequal_steps():
    severities = np.array([0.0, 1.0, 3.0])
    scores = np.array([1.0, 0.5, 0.0])
    # (1 + 0.5) / 2 * 1 + (0.5 + 0) / 2 * 2 = 1.25, over a range of 3
    assert degradation_area(severities, scores) == pytest.approx(1.25 / 3)
    assert retention(severities, scores) == pytest.approx(1.25 / 3)


def test_retention_requires_the_clean_condition_first():
    with pytest.raises(ValueError, match="clean condition"):
        retention(np.array([0.25, 0.5]), np.array([0.7, 0.6]))
