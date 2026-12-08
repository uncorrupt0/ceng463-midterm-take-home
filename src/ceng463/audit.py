"""Descriptive audit of the raw datasets.

The audit is computed on the full dataset to describe it. It changes nothing:
every rule that alters data is either stateless or fitted on training folds.
"""

import numpy as np
import pandas as pd

from ceng463 import config

HIGH_MISSINGNESS = 30.0  # percent; above this a predictor is flagged
HEAVY_TAIL_SKEWNESS = 2.0  # absolute sample skewness above which a variable is flagged


def _levels(series: pd.Series) -> str:
    counts = series.value_counts(dropna=True)
    return "; ".join(f"{level} ({count})" for level, count in counts.items())


def audit_support2(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one audit row per SUPPORT2 predictor and for the target."""
    roles = config.SUPPORT2_ROLES
    kinds = {name: "numeric" for name in roles.numeric}
    kinds |= {name: "binary" for name in roles.binary}
    kinds |= {name: "nominal" for name in roles.nominal}
    kinds |= {name: "ordinal" for name in roles.ordinal}
    kinds[config.SUPPORT2_TARGET] = "binary target"

    rows = []
    for name in (*roles.predictors, config.SUPPORT2_TARGET):
        series = frame[name]
        kind = kinds[name]
        missing_pct = float(100 * series.isna().mean())
        row: dict[str, object] = {
            "variable": name,
            "type": kind,
            "missing_pct": missing_pct,
            "distinct": int(series.nunique()),
        }
        flags = []
        if kind == "numeric":
            observed = series.dropna()
            q = observed.quantile([0.01, 0.5, 0.99])
            row |= {
                "min": observed.min(),
                "p01": q.loc[0.01],
                "median": q.loc[0.5],
                "p99": q.loc[0.99],
                "max": observed.max(),
                "levels": "",
            }
            if abs(observed.skew()) > HEAVY_TAIL_SKEWNESS:
                flags.append("heavy-tailed")
        else:
            row |= {key: np.nan for key in ("min", "p01", "median", "p99", "max")}
            row["levels"] = _levels(series)
        if name in config.SUPPORT2_FLAGS:
            flags.append(config.SUPPORT2_FLAGS[name])
        if missing_pct > HIGH_MISSINGNESS:
            flags.append("high missingness")
        row["flags"] = "; ".join(flags)
        rows.append(row)
    return pd.DataFrame(rows)


def dataset_checks(
    frame: pd.DataFrame, predictors: list[str], id_column: str | None = None
) -> dict[str, int]:
    """Count duplicated rows, duplicated identifiers and missing predictor values.

    Duplicated rows and identifiers are counted on the whole file; missing
    values are counted over the ``predictors`` only.
    """
    observed = frame[predictors]
    checks = {
        "rows": len(frame),
        "duplicate_rows": int(frame.duplicated().sum()),
        "predictor_rows_with_any_missing": int(observed.isna().any(axis=1).sum()),
        "predictor_cells_missing": int(observed.isna().sum().sum()),
    }
    if id_column:
        checks["duplicate_ids"] = int(frame[id_column].duplicated().sum())
    return checks


def plausibility_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Count recorded values outside broad physiological limits (nothing is altered)."""
    rows = []
    for name, (low, high) in config.SUPPORT2_PLAUSIBLE_RANGE.items():
        observed = frame[name].dropna()
        rows.append(
            {
                "variable": name,
                "lower": low,
                "upper": high,
                "below": int((observed < low).sum()),
                "above": int((observed > high).sum()),
            }
        )
    return pd.DataFrame(rows)
