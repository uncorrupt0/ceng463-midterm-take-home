"""Cleaning, preprocessing and collinearity diagnostics for the Ames Housing data.

Cleaning applies documented, statistics-free rules and is therefore safe to run
before the split. All fitted preprocessing lives in pipeline steps.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ceng463 import config
from ceng463.config import ColumnRoles
from ceng463.preprocessing import MIN_CATEGORY_FREQUENCY


def clean_ames(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented, statistics-free cleaning rules to the raw data.

    - ``Order`` becomes the row label (kept to identify sales) and ``PID`` is dropped.
    - The label ``NA`` in the fourteen columns where it means "feature absent" becomes
      an explicit ``None`` level; genuinely empty cells stay missing.
    - ``MS SubClass`` is a dwelling-type code stored as an integer, so it is categorical.
    """
    cleaned = frame.drop(columns=[config.AMES_ID_COLUMNS[1]]).set_index(config.AMES_ID_COLUMNS[0])
    for column in config.AMES_STRUCTURAL_NA:
        cleaned[column] = cleaned[column].replace("NA", config.AMES_ABSENT_LEVEL)
    for column in config.AMES_CODED_CATEGORICAL:
        cleaned[column] = cleaned[column].astype(str)
    return cleaned


def ames_roles(cleaned: pd.DataFrame) -> ColumnRoles:
    """Assign predictors to numeric or nominal by column type of the cleaned file.

    The rule reads only the schema (text versus number), not the values, so the
    assignment does not depend on any partition. ``Overall Qual`` and ``Overall Cond``
    remain numeric ordinal scores.
    """
    predictors = cleaned.drop(columns=[config.AMES_TARGET])
    is_numeric = predictors.dtypes.map(pd.api.types.is_numeric_dtype)
    return ColumnRoles(
        numeric=tuple(predictors.columns[is_numeric]),
        binary=(),
        nominal=tuple(predictors.columns[~is_numeric]),
        ordinal=(),
    )


def split_target(cleaned: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the predictor frame and the sale price in dollars."""
    return cleaned.drop(columns=[config.AMES_TARGET]), cleaned[config.AMES_TARGET]


def _categorical(*, drop_first: bool) -> Pipeline:
    return Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="constant", fill_value=config.MISSING_LEVEL),
            ),
            (
                "encode",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_CATEGORY_FREQUENCY,
                    sparse_output=False,
                ),
            ),
        ]
    )


def build_ames_linear_preprocessor(roles: ColumnRoles, *, drop_first: bool) -> ColumnTransformer:
    """Median imputation with missing indicators, standardisation, and one-hot encoding.

    Ordinary least squares needs ``drop_first=True`` to avoid exactly collinear dummy
    columns. Penalised models keep every level (``drop_first=False``), because the
    penalty treats all levels symmetrically. A category unseen during fitting, or one
    seen in fewer than one percent of training rows, shares a single level (for
    ``drop_first=True`` an unseen level is encoded as the dropped reference level).
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(roles.numeric)),
            ("categorical", _categorical(drop_first=drop_first), list(roles.nominal)),
        ]
    )


def build_ames_tree_preprocessor(roles: ColumnRoles) -> ColumnTransformer:
    """Preprocessing for tree models: median imputation with indicators, no scaling."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])
    return ColumnTransformer(
        [
            ("numeric", numeric, list(roles.numeric)),
            ("categorical", _categorical(drop_first=False), list(roles.nominal)),
        ]
    )


def lasso_alpha_grid(x_standardised: np.ndarray, y: np.ndarray, n: int = 60) -> np.ndarray:
    """Return log-spaced Lasso penalties from ``1e-4 * alpha_max`` up to ``alpha_max``.

    ``alpha_max`` is the smallest penalty at which every coefficient is zero for
    scikit-learn's objective ``(1 / 2n) ||y - Xw||^2 + alpha ||w||_1``. The grid
    depends only on the matrix and response passed in, which must be training rows.
    """
    alpha_max = float(np.max(np.abs(x_standardised.T @ (y - y.mean()))) / len(y))
    return np.logspace(np.log10(alpha_max * 1e-4), np.log10(alpha_max), n)


def correlated_pairs(
    frame: pd.DataFrame, columns: tuple[str, ...], threshold: float = config.CORRELATION_THRESHOLD
) -> pd.DataFrame:
    """Return numeric column pairs whose absolute Pearson correlation exceeds ``threshold``.

    Correlations use pairwise-complete observations. Pairs are listed once, strongest first.
    """
    correlation = frame[list(columns)].corr()
    rows = []
    for i, first in enumerate(columns):
        for second in columns[i + 1 :]:
            value = correlation.loc[first, second]
            if abs(value) > threshold:
                rows.append({"first": first, "second": second, "r": float(value)})
    pairs = pd.DataFrame(rows, columns=["first", "second", "r"])
    return pairs.reindex(pairs["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def variance_inflation(x_standardised: np.ndarray, names: list[str]) -> pd.Series:
    """Return ``1 / (1 - R_j^2)`` for every column, from least-squares fits of each on the rest.

    ``R_j^2`` is the share of the variance of column ``j`` explained by the other
    columns and an intercept. A column that is an exact combination of the others
    gets an infinite value.
    """
    n_columns = x_standardised.shape[1]
    values = np.empty(n_columns)
    for j in range(n_columns):
        others = np.delete(x_standardised, j, axis=1)
        design = np.column_stack([np.ones(len(others)), others])
        target = x_standardised[:, j]
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ coefficients
        total = float(np.sum((target - target.mean()) ** 2))
        r_squared = 1.0 - float(residual @ residual) / total
        values[j] = np.inf if r_squared >= 1.0 - 1e-12 else 1.0 / (1.0 - r_squared)
    return pd.Series(values, index=names, name="vif")


def condition_number(x_standardised: np.ndarray) -> float:
    """Return the ratio of the largest to the smallest singular value of the matrix."""
    return float(np.linalg.cond(x_standardised))
