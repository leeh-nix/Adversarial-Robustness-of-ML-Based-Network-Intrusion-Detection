"""Duplicate handling: conflicting feature vectors are removed, exact duplicates collapsed."""

from __future__ import annotations

import pandas as pd

from idsbase.data.report import StepLog


def deduplicate(
    df: pd.DataFrame, features: list[str], label_col: str = "y_multi"
) -> tuple[pd.DataFrame, list[StepLog], int]:
    """Remove conflicting and exact duplicates.

    1. Drop every row whose feature vector occurs with more than one label
       (step ``conflicting_duplicates``); no label can be trusted for it.
    2. Keep one row per (features, label) (step ``exact_duplicates``).

    Identifier columns are never compared. Returns the number of distinct
    conflicting feature vectors. Vectorised: rows are hashed over the features
    (64-bit, collisions negligible at this scale) and grouped by hash.
    """
    rows_in = len(df)
    key = pd.util.hash_pandas_object(df[features], index=False).to_numpy()
    n_labels = df[label_col].groupby(key).transform("nunique").to_numpy()
    conflict = n_labels > 1
    n_conflicting = int(pd.Series(key[conflict]).nunique())
    out = df.loc[~conflict]
    log1 = StepLog(
        "conflicting_duplicates",
        rows_in,
        len(out),
        "dropped all rows whose feature vector appears with more than one label",
    )
    rows_mid = len(out)
    out = out.loc[~out.duplicated(subset=[*features, label_col], keep="first")]
    log2 = StepLog(
        "exact_duplicates",
        rows_mid,
        len(out),
        "collapsed rows identical in all features and label",
    )
    return out, [log1, log2], n_conflicting
