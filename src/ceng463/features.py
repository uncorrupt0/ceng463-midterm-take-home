"""Stateless selection of predictors and targets."""

import pandas as pd

from ceng463 import config


def support2_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the 32 SUPPORT2 predictors and the in-hospital-death target.

    The selection uses fixed lists of column names only; it computes no
    statistic and may therefore be applied before the data are split.

    Raises
    ------
    ValueError
        If the predictor set is not the documented 32 columns or overlaps with
        the excluded columns.

    """
    predictors = list(config.SUPPORT2_ROLES.predictors)
    if len(predictors) != 32:
        msg = f"expected 32 predictors, found {len(predictors)}"
        raise ValueError(msg)
    overlap = set(predictors) & set(config.SUPPORT2_DROPPED)
    if overlap:
        msg = f"predictors overlap with excluded columns: {sorted(overlap)}"
        raise ValueError(msg)
    return frame[predictors].copy(), frame[config.SUPPORT2_TARGET].astype(int)
