"""Controlled demonstrations of how invalid evaluation protocols inflate estimates.

The functions named ``*_leaky_*`` implement an invalid procedure on purpose.
They exist only to quantify the damage and are never used to select a model.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import BaseCrossValidator, cross_val_score
from sklearn.pipeline import Pipeline

from ceng463 import config
from ceng463.config import ColumnRoles
from ceng463.evaluation import CLASSIFICATION_SCORING
from ceng463.preprocessing import build_linear_preprocessor

NOISE_PREFIX = "noise_"


def _classifier() -> LogisticRegression:
    """Logistic regression with a fixed penalty, so that only the protocol varies."""
    return LogisticRegression(C=1.0, max_iter=2000, random_state=config.SEED)


def extend_roles(
    roles: ColumnRoles, numeric: tuple[str, ...] = (), nominal: tuple[str, ...] = ()
) -> ColumnRoles:
    """Return ``roles`` with additional numeric or nominal predictors."""
    return replace(roles, numeric=roles.numeric + numeric, nominal=roles.nominal + nominal)


def add_noise_columns(
    train: pd.DataFrame, validation: pd.DataFrame, n_columns: int
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    """Append independent standard-normal columns that carry no information.

    One noise matrix is drawn for the training and validation rows together,
    so the two sets stay consistent. The columns are unrelated to the target by
    construction, which makes any apparent signal in them selection bias.
    """
    names = tuple(f"{NOISE_PREFIX}{i:03d}" for i in range(n_columns))
    if n_columns == 0:
        return train, validation, names
    rng = np.random.default_rng([config.SEED, n_columns])
    noise = pd.DataFrame(
        rng.standard_normal((len(train) + len(validation), n_columns)), columns=list(names)
    )
    train_noise = noise.iloc[: len(train)].set_axis(train.index)
    validation_noise = noise.iloc[len(train) :].set_axis(validation.index)
    return (
        pd.concat([train, train_noise], axis=1),
        pd.concat([validation, validation_noise], axis=1),
        names,
    )


def valid_pipeline(roles: ColumnRoles, k: int = config.LEAKAGE_K_FEATURES) -> Pipeline:
    """Preprocessing, univariate selection and logistic regression in one pipeline.

    Because every step is part of the pipeline, cross-validation refits the
    imputer, scaler, encoder and feature selector on each training fold.
    """
    return Pipeline(
        [
            ("preprocess", build_linear_preprocessor(roles)),
            ("select", SelectKBest(f_classif, k=k)),
            ("classifier", _classifier()),
        ]
    )


def _count_selected_noise(pipeline: Pipeline) -> int:
    """Count the selected features that are pure noise columns."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    chosen = names[pipeline.named_steps["select"].get_support()]
    return int(sum(f"__{NOISE_PREFIX}" in name for name in chosen))


def run_valid_protocol(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: BaseCrossValidator,
) -> dict[str, float]:
    """Cross-validate a leakage-safe pipeline and score it on the validation set."""
    scores = cross_val_score(
        pipeline, X_train, y_train, cv=cv, scoring=CLASSIFICATION_SCORING, n_jobs=-1
    )
    fitted = clone(pipeline).fit(X_train, y_train)
    return {
        "cv_mean": float(scores.mean()),
        "cv_sd": float(scores.std(ddof=1)),
        "val_f1": float(f1_score(y_val, fitted.predict(X_val), average="macro")),
        "selected_noise": _count_selected_noise(fitted),
    }


def run_leaky_protocol_demo(
    roles: ColumnRoles,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: BaseCrossValidator,
    k: int = config.LEAKAGE_K_FEATURES,
) -> dict[str, float]:
    """Leaky (invalid) protocol, shown for demonstration only.

    The imputer, scaler, encoder and feature selector are fitted once on all
    training rows, including the rows that each cross-validation fold later
    holds out. The classifier is then cross-validated on the transformed
    data. Held-out rows have therefore influenced which features were selected
    and how they were scaled, so the cross-validation estimate is optimistic.

    The validation set is untouched by either protocol and serves as the
    honest reference. The final model is the same as under the valid
    protocol, so the validation score is identical by construction; only the
    cross-validation estimate differs.
    """
    preprocess = build_linear_preprocessor(roles)
    select = SelectKBest(f_classif, k=k)
    transformed = select.fit_transform(preprocess.fit_transform(X_train), y_train)
    leaky_cv_scores = cross_val_score(
        _classifier(), transformed, y_train, cv=cv, scoring=CLASSIFICATION_SCORING, n_jobs=-1
    )
    final = _classifier().fit(transformed, y_train)
    validation_f1 = f1_score(
        y_val, final.predict(select.transform(preprocess.transform(X_val))), average="macro"
    )
    chosen = preprocess.get_feature_names_out()[select.get_support()]
    return {
        "cv_mean": float(leaky_cv_scores.mean()),
        "cv_sd": float(leaky_cv_scores.std(ddof=1)),
        "val_f1": float(validation_f1),
        "selected_noise": int(sum(f"__{NOISE_PREFIX}" in name for name in chosen)),
    }


def noise_amplification(
    roles: ColumnRoles,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: BaseCrossValidator,
    noise_columns: tuple[int, ...] = config.LEAKAGE_NOISE_COLUMNS,
    k_values: tuple[int, ...] = config.LEAKAGE_K_GRID,
) -> pd.DataFrame:
    """Compare valid and leaky protocols over a grid of noise and selection sizes.

    Selection bias grows with the number of candidate features that carry no
    signal and with the number of features the selector may keep, which turns
    a single comparison into a mechanism. Every cell of the grid is reported.
    """
    rows = []
    for q in noise_columns:
        train_q, validation_q, names = add_noise_columns(X_train, X_val, q)
        roles_q = extend_roles(roles, numeric=names)
        n_available = build_linear_preprocessor(roles_q).fit(train_q).get_feature_names_out().size
        for k in k_values:
            if k >= n_available:
                continue  # the selector cannot keep more features than exist
            valid = run_valid_protocol(
                valid_pipeline(roles_q, k), train_q, y_train, validation_q, y_val, cv
            )
            leaky = run_leaky_protocol_demo(roles_q, train_q, y_train, validation_q, y_val, cv, k)
            rows.append({"noise_columns": q, "k": k, "protocol": "valid", **valid})
            rows.append({"noise_columns": q, "k": k, "protocol": "leaky", **leaky})
    return pd.DataFrame(rows)
