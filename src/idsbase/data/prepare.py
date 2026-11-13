"""End-to-end data preparation: raw CSVs -> one cleaned, labelled Parquet per dataset variant."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from idsbase.config import Paths
from idsbase.data.clean import clean
from idsbase.data.dedup import deduplicate
from idsbase.data.labels import add_label_columns
from idsbase.data.manifest import manifest_hash, verify_manifest
from idsbase.data.report import PrepareSummary, StepLog
from idsbase.data.schema import dedup_features, feature_columns, load_raw, normalise_columns

# variant name -> (source release, how Attempted rows are handled)
DATASET_VARIANTS: dict[str, tuple[str, Literal["drop", "benign"]]] = {
    "original": ("original", "drop"),
    "corrected": ("corrected", "drop"),
    "corrected_attempted_benign": ("corrected", "benign"),
}


def prepare(variant: str, paths: Paths) -> PrepareSummary:
    """Run the pipeline for ``variant`` and write its Parquet and summary JSON."""
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {list(DATASET_VARIANTS)}")
    source, attempted_mode = DATASET_VARIANTS[variant]
    raw_dir = paths.raw(source)
    bad = verify_manifest(raw_dir)
    if bad:
        raise RuntimeError(f"raw data does not match manifest: {bad}")

    df = normalise_columns(load_raw(raw_dir, source), source)
    rows_raw = len(df)
    features = feature_columns(df)

    steps: list[StepLog] = []
    df, logs = clean(df, features)
    steps += logs
    df, logs, n_attempted = add_label_columns(df, attempted=attempted_mode)
    steps += logs
    df, logs, n_conflicting = deduplicate(df, dedup_features(df))
    steps += logs

    out = df[[*features, "y_multi", "y_binary", "family"]].reset_index(drop=True)
    out["y_binary"] = out["y_binary"].astype("int8")
    out.insert(len(features), "row_id", pd.RangeIndex(len(out)).astype("int64"))

    pq = paths.processed(variant)
    pq.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(pq, index=False)

    summary = PrepareSummary(
        version=variant,
        rows_raw=rows_raw,
        steps=steps,
        attempted_dropped=n_attempted,
        conflicting_vectors=n_conflicting,
        class_counts={str(k): int(v) for k, v in out["y_multi"].value_counts().items()},
        features=features,
        manifest_hash=manifest_hash(raw_dir),
        attempted_mode=attempted_mode,
    )
    summary.to_json(pq.parent / f"{variant}_summary.json")
    return summary
