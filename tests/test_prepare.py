import pandas as pd
import pytest

from idsbase.data.prepare import prepare
from idsbase.data.report import PrepareSummary
from idsbase.data.schema import (
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN,
    METADATA_COLUMNS,
    load_raw,
)


def _summary_path(tmp_paths, variant):
    return tmp_paths.processed(variant).parent / f"{variant}_summary.json"


def test_prepare_end_to_end(original_raw_dir_with_manifest, tmp_paths):
    n_raw = len(load_raw(original_raw_dir_with_manifest, "original"))
    s = prepare("original", tmp_paths)
    df = pd.read_parquet(tmp_paths.processed("original"))
    assert not set(IDENTIFIER_COLUMNS) & set(df.columns)
    assert not {LABEL_COLUMN, *METADATA_COLUMNS} & set(df.columns)
    assert df["row_id"].tolist() == list(range(len(df)))
    assert s.rows_raw == n_raw and s.version == "original"
    assert sum(s.class_counts.values()) == len(df)
    assert s.steps[-1].rows_out == len(df)
    assert s.conflicting_vectors == 1
    assert set(s.features) <= set(df.columns)
    assert all(str(df[f].dtype) == "float64" for f in s.features)
    assert str(df["row_id"].dtype) == "int64"
    # 2 non-finite, 1 exact dup collapsed, 2 conflicting dropped
    assert len(df) == n_raw - 2 - 1 - 2
    assert PrepareSummary.from_json(_summary_path(tmp_paths, "original")) == s


def test_prepare_aborts_on_changed_raw_file(original_raw_dir_with_manifest, tmp_paths):
    csv = next(original_raw_dir_with_manifest.rglob("*.csv"))
    csv.write_text("tampered", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest"):
        prepare("original", tmp_paths)


def test_prepare_corrected_drops_attempted(corrected_raw_dir_with_manifest, tmp_paths):
    n_raw = len(load_raw(corrected_raw_dir_with_manifest, "corrected"))
    s = prepare("corrected", tmp_paths)
    assert s.attempted_dropped == 2 and s.attempted_mode == "drop"
    # 2 attempted dropped; rows 16/17 are identical in features+label -> one collapsed
    assert s.steps[-1].rows_out == n_raw - 2 - 1


def test_prepare_attempted_benign_variant(corrected_raw_dir_with_manifest, tmp_paths):
    n_raw = len(load_raw(corrected_raw_dir_with_manifest, "corrected"))
    s = prepare("corrected_attempted_benign", tmp_paths)
    df = pd.read_parquet(tmp_paths.processed("corrected_attempted_benign"))
    assert s.version == "corrected_attempted_benign"
    assert s.attempted_dropped == 2 and s.attempted_mode == "benign"
    assert len(df) == n_raw - 1  # attempted rows kept; only the exact dup collapses
    assert _summary_path(tmp_paths, "corrected_attempted_benign").exists()


def test_prepare_unknown_variant(tmp_paths):
    with pytest.raises(ValueError, match="variant"):
        prepare("nope", tmp_paths)
