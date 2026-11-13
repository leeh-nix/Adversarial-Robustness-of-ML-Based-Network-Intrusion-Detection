"""Feature cleaning: coerce to numeric and drop non-finite rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from idsbase.data.report import StepLog


def clean(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[StepLog]]:
    """Coerce ``features`` to numeric, turn +-inf into NaN, drop rows with any NaN.

    Only the listed feature columns are touched; identifier, label and metadata
    columns pass through unchanged.
    """
    out = df.copy()
    numeric = out[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    keep = ~numeric.isna().any(axis=1)
    out[features] = numeric
    rows_in = len(out)
    out = out.loc[keep]
    log = StepLog(
        "non_finite",
        rows_in,
        len(out),
        "dropped rows with NaN, +-inf or non-numeric values in any feature",
    )
    return out, [log]
