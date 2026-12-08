"""Leakage-safe preprocessing builders, one per model family.

Every transformation is a step of a scikit-learn ``Pipeline`` or
``ColumnTransformer``. Statistics such as medians, means, category sets and bin
edges are therefore learned in ``fit`` and only from the rows the enclosing
pipeline is fitted on; cross-validation refits them on each training fold.
"""

import warnings
from collections.abc import Iterator
from contextlib import contextmanager

from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from ceng463 import config
from ceng463.config import ColumnRoles

# Categories seen in fewer than one percent of the training rows share one level.
MIN_CATEGORY_FREQUENCY = 0.01


def _impute_categorical() -> SimpleImputer:
    """Replace unrecorded categorical values by an explicit level."""
    return SimpleImputer(strategy="constant", fill_value=config.MISSING_LEVEL)


def _one_hot() -> OneHotEncoder:
    """One-hot encoder that maps unseen and rare categories to a shared level."""
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=MIN_CATEGORY_FREQUENCY,
        sparse_output=False,
    )


def _categorical_one_hot() -> Pipeline:
    return Pipeline([("impute", _impute_categorical()), ("encode", _one_hot())])


def _numeric_median(scaler: object | None) -> Pipeline:
    steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scaler is not None:
        steps.append(("scale", scaler))
    return Pipeline(steps)


def build_linear_preprocessor(roles: ColumnRoles = config.SUPPORT2_ROLES) -> ColumnTransformer:
    """Preprocessing for logistic regression: impute, flag, scale and one-hot encode.

    Penalised linear models assume comparable feature scales, so numeric
    columns are standardised. Missing-value indicators keep the information
    that a measurement was not recorded.
    """
    return ColumnTransformer(
        [
            ("numeric", _numeric_median(StandardScaler()), list(roles.numeric)),
            ("binary", "passthrough", list(roles.binary)),
            ("categorical", _categorical_one_hot(), list(roles.categorical)),
        ]
    )


def build_knn_preprocessor(
    scaler: str = "standard", roles: ColumnRoles = config.SUPPORT2_ROLES
) -> ColumnTransformer:
    """Preprocessing for k-nearest neighbours.

    Distances depend on feature scale, so the scaler is a hyperparameter:
    ``"standard"`` or ``"robust"`` (median and interquartile range, which
    limits the influence of heavy-tailed laboratory values).
    """
    scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
    return ColumnTransformer(
        [
            ("numeric", _numeric_median(scalers[scaler]), list(roles.numeric)),
            ("binary", "passthrough", list(roles.binary)),
            ("categorical", _categorical_one_hot(), list(roles.categorical)),
        ]
    )


def build_naive_bayes_categorical_preprocessor(
    n_bins: int = 5, roles: ColumnRoles = config.SUPPORT2_ROLES
) -> ColumnTransformer:
    """Integer-coded representation for ``CategoricalNB``.

    Numeric columns are median-imputed and discretised into training-set
    quantile bins, which lets the model represent skewed densities. Indicators
    of missing values are added as binary codes. Categories
    unseen during fitting receive ``config.UNKNOWN_CODE``; the classifier must be
    created with ``min_categories=config.UNKNOWN_CODE + 1`` so that this code
    receives a smoothed probability instead of an index error.
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "discretize",
                KBinsDiscretizer(
                    n_bins=n_bins,
                    encode="ordinal",
                    strategy="quantile",
                    quantile_method="averaged_inverted_cdf",
                ),
            ),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", _impute_categorical()),
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=config.UNKNOWN_CODE
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(roles.numeric)),
            # Median imputation alone would hide how often a laboratory value is
            # missing, so the indicators are kept as additional binary codes.
            (
                "missing_flags",
                MissingIndicator(features="missing-only", error_on_new=False),
                list(roles.numeric),
            ),
            ("binary", "passthrough", list(roles.binary)),
            ("categorical", categorical, list(roles.categorical)),
        ]
    )


def build_naive_bayes_gaussian_preprocessor(
    roles: ColumnRoles = config.SUPPORT2_ROLES,
) -> ColumnTransformer:
    """Numeric-only representation for ``GaussianNB``.

    The model assumes a normal density per class and feature. Skewed numeric
    columns are made more symmetric with a Yeo-Johnson power transform fitted
    on the training rows. One-hot and binary columns violate the normality
    assumption and are therefore not passed to this model.
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("power", PowerTransformer(method="yeo-johnson")),
        ]
    )
    return ColumnTransformer([("numeric", numeric, list(roles.numeric))])


def build_tree_preprocessor(roles: ColumnRoles = config.SUPPORT2_ROLES) -> ColumnTransformer:
    """Preprocessing for trees and ensembles: no scaling, ordered integer codes.

    Splits are invariant to monotone rescaling, so numeric columns are only
    imputed. Ordinal columns keep their natural order, with unrecorded values
    coded below the lowest level; nominal columns are one-hot encoded.
    """
    ordinal_categories = [
        [config.MISSING_LEVEL, *roles.ordinal_levels[name]] for name in roles.ordinal
    ]
    ordinal = Pipeline(
        [
            ("impute", _impute_categorical()),
            (
                "encode",
                OrdinalEncoder(
                    categories=ordinal_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", _numeric_median(None), list(roles.numeric)),
            ("binary", "passthrough", list(roles.binary)),
            ("nominal", _categorical_one_hot(), list(roles.nominal)),
            ("ordinal", ordinal, list(roles.ordinal)),
        ]
    )


@contextmanager
def tolerate_merged_bins() -> Iterator[None]:
    """Silence the notice that quantile bins collapse for heavily imputed columns.

    Median imputation of columns with more than half of their values missing
    creates many identical values, so several quantile edges coincide and
    ``KBinsDiscretizer`` merges the affected bins. The merge is the intended
    behaviour; the effective bin counts are reported by
    :func:`effective_bin_counts`. Only this specific message is suppressed.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Bins whose width are too small", category=UserWarning
        )
        yield


def effective_bin_counts(fitted: ColumnTransformer) -> dict[str, int]:
    """Return the number of bins kept per numeric column after fitting."""
    numeric_pipeline = fitted.named_transformers_["numeric"]
    columns = fitted.transformers_[0][2]
    return dict(zip(columns, numeric_pipeline.named_steps["discretize"].n_bins_, strict=True))
