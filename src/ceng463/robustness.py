"""Controlled corruption of numeric features for the robustness study."""

import numpy as np
import pandas as pd


def training_bounds(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return the training-set minimum and maximum of ``columns`` (rows ``min``, ``max``)."""
    return frame[columns].agg(["min", "max"])


def corrupt_numeric_features(
    X: pd.DataFrame,
    columns: list[str],
    scale: pd.Series,
    bounds: pd.DataFrame,
    severity: float,
    seed: int,
) -> pd.DataFrame:
    """Add Gaussian noise of standard deviation ``severity * scale`` to numeric columns.

    Missing values stay missing and corrupted values are clipped to the
    training-set range, so every model sees exactly the same perturbed rows for
    a given ``(severity, seed)``.

    Parameters
    ----------
    X : pandas.DataFrame
        Features to corrupt; the input is not modified.
    columns : list[str]
        Numeric columns that receive noise.
    scale : pandas.Series
        Training-set standard deviation of each column.
    bounds : pandas.DataFrame
        Training-set ``min`` and ``max`` rows, see :func:`training_bounds`.
    severity : float
        Noise level in units of the training-set standard deviation.
    seed : int
        Seed of the noise draw.

    """
    rng = np.random.default_rng(seed)
    corrupted = X.copy()
    noise = rng.normal(0.0, 1.0, size=(len(X), len(columns))) * (
        severity * scale[columns].to_numpy()
    )
    values = corrupted[columns].to_numpy(dtype=float) + noise
    values = np.clip(
        values, bounds.loc["min", columns].to_numpy(), bounds.loc["max", columns].to_numpy()
    )
    observed = corrupted[columns].notna().to_numpy()
    corrupted[columns] = np.where(observed, values, np.nan)
    return corrupted


def mask_completely_at_random(
    X: pd.DataFrame,
    columns: list[str],
    rate: float,
    seed: int,
) -> pd.DataFrame:
    """Set a further share ``rate`` of the observed cells of ``columns`` to missing.

    Each observed cell is removed independently with probability ``rate``, so the
    removal is completely at random and cannot depend on any value. Cells that are
    already missing are left as they are, and the input is not modified.
    """
    rng = np.random.default_rng(seed)
    masked = X.copy()
    values = masked[columns].to_numpy(dtype=float, copy=True)
    removed = ~np.isnan(values) & (rng.random(values.shape) < rate)
    values[removed] = np.nan
    masked[columns] = values
    return masked


def degradation_area(severities: np.ndarray, scores: np.ndarray) -> float:
    """Mean score over the severity range, by the trapezoid rule.

    This is the area under the degradation curve divided by the severity range,
    so a model that does not degrade scores its clean value.
    """
    severities = np.asarray(severities, dtype=float)
    scores = np.asarray(scores, dtype=float)
    return float(np.trapezoid(scores, severities) / (severities[-1] - severities[0]))


def retention(severities: np.ndarray, scores: np.ndarray) -> float:
    """Degradation area as a share of the clean score (the first severity must be zero).

    The clean score is divided out so that retention measures only how much of the
    performance survives the noise and does not count the clean performance twice.
    """
    if float(np.asarray(severities)[0]) != 0.0:
        msg = "the first severity must be the clean condition (0)"
        raise ValueError(msg)
    return degradation_area(severities, scores) / float(np.asarray(scores)[0])
