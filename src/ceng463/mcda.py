"""Multi-criteria model selection: utilities, weighted sum, selection rule and sensitivity.

Every utility is a fixed function of a candidate's own measure and of anchors that are
chosen in advance, so a candidate's utility never depends on which other candidates are
present. The min-max alternative, which does, is provided only as a robustness check.
"""

import numpy as np
import pandas as pd

from ceng463 import config


def _unit(value: float | np.ndarray) -> float | np.ndarray:
    return np.clip(value, 0.0, 1.0)


def performance_utility(macro_f1: float, dummy_macro_f1: float) -> float:
    """Scale Macro-F1 between the majority-class baseline (0) and a perfect score (1)."""
    return float(_unit((macro_f1 - dummy_macro_f1) / (1.0 - dummy_macro_f1)))


def retention_utility(retention: float, floor: float = config.RETENTION_FLOOR) -> float:
    """Scale retention between ``floor`` (0) and no loss at all (1)."""
    return float(_unit((retention - floor) / (1.0 - floor)))


def log_cost_utility(value: float, anchors: tuple[float, float]) -> float:
    """Score a cost on a logarithmic scale: 1 at the lower anchor, 0 at the upper."""
    best, worst = anchors
    return float(_unit((np.log10(worst) - np.log10(value)) / (np.log10(worst) - np.log10(best))))


def cost_utility(
    fit_seconds: float,
    predict_ms_per_1000: float,
    fit_anchors: tuple[float, float] = config.FIT_SECONDS_ANCHORS,
    predict_anchors: tuple[float, float] = config.PREDICT_MS_ANCHORS,
) -> float:
    """Average of the fitting and the prediction cost utilities."""
    return 0.5 * log_cost_utility(fit_seconds, fit_anchors) + 0.5 * log_cost_utility(
        predict_ms_per_1000, predict_anchors
    )


def weighted_utility(utilities: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Weighted-sum score of each candidate (rows) over criteria (columns).

    The weights are rescaled to sum to one, so only their ratios matter.
    """
    weights = weights / weights.sum()
    return utilities[list(weights.index)].mul(weights, axis=1).sum(axis=1)


def winner_indices(
    scores: np.ndarray, interpretability: np.ndarray, margin: float = config.TIE_MARGIN
) -> np.ndarray:
    """Apply the selection rule to each row of ``scores`` (rows by candidates).

    The candidate with the highest score wins. If the two highest scores differ by at
    most ``margin``, the one with the higher interpretability utility wins instead;
    equal interpretability keeps the higher score. Remaining ties go to the candidate
    listed first.
    """
    scores = np.atleast_2d(scores)
    order = np.argsort(-scores, axis=1, kind="stable")
    rows = np.arange(len(scores))
    first, second = order[:, 0], order[:, 1]
    close = scores[rows, first] - scores[rows, second] <= margin + 1e-12
    prefer_second = close & (interpretability[second] > interpretability[first])
    return np.where(prefer_second, second, first)


def select_winner(
    scores: pd.Series, interpretability: pd.Series, margin: float = config.TIE_MARGIN
) -> str:
    """Name of the selected candidate under the pre-registered rule."""
    index = winner_indices(
        scores.to_numpy(), interpretability.loc[scores.index].to_numpy(), margin
    )[0]
    return str(scores.index[index])


def sensitivity_grid() -> np.ndarray:
    """Weights swept in the one-at-a-time analysis (inclusive of both ends)."""
    start, stop, step = config.SENSITIVITY_WEIGHT_RANGE
    return np.round(np.arange(start, stop + step / 2, step), 10)


def one_at_a_time(
    utilities: pd.DataFrame,
    base: pd.Series,
    grid: np.ndarray,
    margin: float = config.TIE_MARGIN,
) -> pd.DataFrame:
    """Winner and scores when one weight varies and the others are rescaled proportionally.

    For criterion ``k`` set to ``w``, every other weight ``w_j`` becomes
    ``w_j * (1 - w) / (1 - w_k)``, so the weights keep summing to one and keep their
    ratios. The selection rule, including its tie margin, is applied at every step.
    """
    rows = []
    interpretability = utilities["interpretability"]
    for criterion in base.index:
        others = base.drop(criterion)
        for value in grid:
            weights = pd.concat(
                [pd.Series({criterion: value}), others * (1.0 - value) / others.sum()]
            )
            scores = weighted_utility(utilities, weights)
            rows.append(
                {
                    "criterion": criterion,
                    "weight": float(value),
                    "winner": select_winner(scores, interpretability, margin),
                    **scores.to_dict(),
                }
            )
    return pd.DataFrame(rows)


def crossover_weights(sweep: pd.DataFrame) -> pd.DataFrame:
    """Weights at which the winner of a one-at-a-time sweep changes.

    Each row gives the criterion, the last swept weight before the change and the
    first one after it, and the winners on either side. A criterion whose winner
    never changes within the swept range has no row.
    """
    rows = []
    for criterion, group in sweep.groupby("criterion", sort=False):
        ordered = group.sort_values("weight")
        winners = ordered["winner"].to_numpy()
        weights = ordered["weight"].to_numpy()
        for i in np.flatnonzero(winners[1:] != winners[:-1]):
            rows.append(
                {
                    "criterion": criterion,
                    "weight_before": float(weights[i]),
                    "weight_after": float(weights[i + 1]),
                    "winner_before": str(winners[i]),
                    "winner_after": str(winners[i + 1]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["criterion", "weight_before", "weight_after", "winner_before", "winner_after"],
    )


def dirichlet_win_shares(
    utilities: pd.DataFrame,
    concentration: pd.Series,
    draws: int = config.DIRICHLET_DRAWS,
    seed: int = config.SEED,
    margin: float = config.TIE_MARGIN,
) -> pd.Series:
    """Share of random weight vectors under which each candidate is selected.

    Weights are drawn from a Dirichlet distribution with the given concentration
    parameters: a multiple of the chosen weights describes local uncertainty around
    them, and all ones describes no preference at all.
    """
    criteria = list(concentration.index)
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(concentration.to_numpy(dtype=float), size=draws)
    scores = weights @ utilities[criteria].to_numpy().T
    winners = winner_indices(scores, utilities["interpretability"].to_numpy(), margin)
    counts = np.bincount(winners, minlength=len(utilities))
    return pd.Series(counts / draws, index=utilities.index, name="win_share")


def min_max_utilities(measures: pd.DataFrame) -> pd.DataFrame:
    """Rescale every column to [0, 1] across the candidates present (higher is better).

    A column on which all candidates are equal carries no information and is set to 1.
    """
    low, high = measures.min(), measures.max()
    span = (high - low).replace(0.0, np.nan)
    return ((measures - low) / span).fillna(1.0)
