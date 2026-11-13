"""Tests for idsbase.data.schema.

Fixture row inventory (0-based data-row index, excluding the header)
====================================================================
original_mini.csv (20 rows, 79 real columns, UTF-8, padded header names,
'Fwd Header Length' present twice with identical values):
  0-9    ordinary BENIGN flows
  10     BENIGN, Flow Bytes/s = Infinity
  11     BENIGN, Flow Bytes/s = empty (NaN)
  12     BENIGN, Init_Win_bytes_forward = -1
  13     'Web Attack � Brute Force' (literal U+FFFD separator)
  14,15  exact duplicate pair (all features and label BENIGN)
  16,17  conflicting duplicate: identical features, BENIGN (16) vs PortScan (17)
  18     PortScan
  19     DoS Hulk
corrected_mini.csv (20 rows, 91 real columns, UTF-8, Attempted Category = -1 unless noted):
  0-9    ordinary BENIGN flows
  10     'Botnet - Attempted' (Attempted Category 3)
  11     'Web Attack - Brute Force - Attempted' (Attempted Category 5)
  12     'Infiltration - Portscan'
  13     'Botnet'
  14     'Portscan'
  15     'Web Attack - SQL Injection'
  16,17  exact duplicate pair (identical in every column, including id), BENIGN
  18     'DoS Hulk'
  19     'DDoS'
"""

import io

import pandas as pd
import pytest
from real_headers import CORRECTED_HEADER, ORIGINAL_HEADER

from idsbase.data.schema import (
    ALIASES,
    CORRECTED_ONLY_COLUMNS,
    EXCLUDED_FEATURES,
    IDENTIFIER_COLUMNS,
    METADATA_COLUMNS,
    canonical,
    dedup_features,
    feature_columns,
    load_raw,
    normalise_columns,
    shared_features,
)


def _header_only_frame(header: list[str]) -> pd.DataFrame:
    # read_csv mangles the duplicated original name to '... .1', as for the real files
    return pd.read_csv(io.StringIO(",".join(header) + "\n"))


def test_canonical():
    assert canonical(" Flow Bytes/s") == "flow_bytes_s"
    assert canonical("Fwd Header Length.1") == "fwd_header_length_1"
    assert canonical(" Fwd Header Length.1") == "fwd_header_length_1"
    assert canonical("Flow Bytes/s") == "flow_bytes_s"


def test_aliases_shape():
    assert len(ALIASES["original"]) == 21
    assert ALIASES["corrected"] == {}
    assert ALIASES["original"]["fwd_header_length_1"] == "fwd_header_length"


def test_load_raw_recurses_and_keeps_rows(original_raw_dir, corrected_raw_dir):
    assert len(load_raw(original_raw_dir, "original")) == 20
    assert len(load_raw(corrected_raw_dir, "corrected")) == 20


def test_normalise_drops_identical_duplicate(original_raw_dir):
    df = normalise_columns(load_raw(original_raw_dir, "original"), "original")
    assert list(df.columns).count("fwd_header_length") == 1 and "label" in df.columns
    assert "fwd_header_length_1" not in df.columns
    assert df.shape[1] == 78


def test_conflicting_duplicate_columns_raise():
    df = pd.DataFrame({"A": [1], " A": [2]})
    with pytest.raises(ValueError, match="a"):
        normalise_columns(df, "original")


def test_shared_features_excludes_dst_port():
    assert shared_features(["dst_port", "x", "y"], ["x", "dst_port", "z"]) == ["x"]


def test_feature_columns_excludes_non_features():
    df = pd.DataFrame(
        columns=[
            "id", "flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "timestamp",
            "attempted_category", "label", "y_binary", "y_multi", "family", "row_id",
            "flow_duration", "protocol",
        ]
    )  # fmt: skip
    assert feature_columns(df) == ["flow_duration", "protocol"]


def test_versions_share_core_features(original_raw_dir, corrected_raw_dir):
    o = feature_columns(normalise_columns(load_raw(original_raw_dir, "original"), "original"))
    c = feature_columns(normalise_columns(load_raw(corrected_raw_dir, "corrected"), "corrected"))
    assert {"flow_duration", "flow_bytes_s", "total_fwd_packet"} <= set(shared_features(o, c))
    assert "attempted_category" not in c and "id" not in c


def test_real_headers_share_exactly_76_features():
    o_df = normalise_columns(_header_only_frame(ORIGINAL_HEADER), "original")
    c_df = normalise_columns(_header_only_frame(CORRECTED_HEADER), "corrected")
    shared = shared_features(feature_columns(o_df), feature_columns(c_df))
    assert len(shared) == 76
    banned = set(IDENTIFIER_COLUMNS) | set(METADATA_COLUMNS) | set(EXCLUDED_FEATURES)
    banned |= {
        "protocol", "fwd_rst_flags", "bwd_rst_flags", "icmp_code", "icmp_type",
        "total_tcp_flow_time",
    }  # fmt: skip
    assert not banned & set(shared)


def test_dedup_features_is_the_76_shared_model_space():
    o_df = normalise_columns(_header_only_frame(ORIGINAL_HEADER), "original")
    c_df = normalise_columns(_header_only_frame(CORRECTED_HEADER), "corrected")
    shared = shared_features(feature_columns(o_df), feature_columns(c_df))
    assert dedup_features(c_df) == [f for f in feature_columns(c_df) if f in set(shared)]
    assert sorted(dedup_features(c_df)) == shared
    assert sorted(dedup_features(o_df)) == shared
    assert not set(CORRECTED_ONLY_COLUMNS) & set(dedup_features(c_df))
    assert "dst_port" not in dedup_features(c_df)
