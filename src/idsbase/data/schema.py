"""Column-name normalisation and schema helpers for the two CICIDS2017 releases."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

IDENTIFIER_COLUMNS = ("id", "flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "timestamp")
# Label metadata: ``attempted_category`` leaks the label and must never be a feature.
METADATA_COLUMNS = ("attempted_category",)
EXCLUDED_FEATURES = ("dst_port",)
# Columns only the corrected release has; they are dropped at training (not in the 76 shared features).
CORRECTED_ONLY_COLUMNS = (
    "protocol",
    "fwd_rst_flags",
    "bwd_rst_flags",
    "icmp_code",
    "icmp_type",
    "total_tcp_flow_time",
)
LABEL_COLUMN = "label"

# Per-version {canonical raw name: shared canonical name}. The corrected release's
# canonical names are the shared names, so it needs no aliases.
ALIASES: dict[str, dict[str, str]] = {
    "original": {
        "destination_port": "dst_port",
        "total_fwd_packets": "total_fwd_packet",
        "total_backward_packets": "total_bwd_packets",
        "total_length_of_fwd_packets": "total_length_of_fwd_packet",
        "total_length_of_bwd_packets": "total_length_of_bwd_packet",
        "min_packet_length": "packet_length_min",
        "max_packet_length": "packet_length_max",
        "cwe_flag_count": "cwr_flag_count",
        "avg_fwd_segment_size": "fwd_segment_size_avg",
        "avg_bwd_segment_size": "bwd_segment_size_avg",
        "fwd_header_length_1": "fwd_header_length",
        "fwd_avg_bytes_bulk": "fwd_bytes_bulk_avg",
        "fwd_avg_packets_bulk": "fwd_packet_bulk_avg",
        "fwd_avg_bulk_rate": "fwd_bulk_rate_avg",
        "bwd_avg_bytes_bulk": "bwd_bytes_bulk_avg",
        "bwd_avg_packets_bulk": "bwd_packet_bulk_avg",
        "bwd_avg_bulk_rate": "bwd_bulk_rate_avg",
        "init_win_bytes_forward": "fwd_init_win_bytes",
        "init_win_bytes_backward": "bwd_init_win_bytes",
        "act_data_pkt_fwd": "fwd_act_data_pkts",
        "min_seg_size_forward": "fwd_seg_size_min",
    },
    "corrected": {},
}

_NON_FEATURE_EXACT = {LABEL_COLUMN, "family", "row_id", *IDENTIFIER_COLUMNS, *METADATA_COLUMNS}


def canonical(name: str) -> str:
    """Strip, lowercase, non-alphanumerics to ``_``, collapse repeats, trim ``_``."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def load_raw(raw_dir: Path, version: str) -> pd.DataFrame:
    """Concatenate every CSV under ``raw_dir`` (recursively, sorted). Both releases are UTF-8."""
    if version not in ALIASES:
        raise ValueError(f"unknown version {version!r}")
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files under {raw_dir}")
    frames = [pd.read_csv(f, encoding="utf-8", low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True)


def normalise_columns(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """Rename columns to shared canonical names.

    Columns that collapse to the same name are kept once if their values are
    identical (first one wins); otherwise a ValueError is raised.
    """
    aliases = ALIASES[version]
    names = [aliases.get(canonical(c), canonical(c)) for c in df.columns]
    keep: list[int] = []
    first_pos: dict[str, int] = {}
    for pos, name in enumerate(names):
        if name not in first_pos:
            first_pos[name] = pos
            keep.append(pos)
            continue
        a = df.iloc[:, first_pos[name]]
        b = df.iloc[:, pos]
        if not a.equals(b):
            raise ValueError(f"columns mapping to {name!r} have differing values")
    out = df.iloc[:, keep].copy()
    out.columns = [names[p] for p in keep]
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All columns except identifiers, metadata, label, ``y_*``, ``family`` and ``row_id``."""
    return [c for c in df.columns if c not in _NON_FEATURE_EXACT and not c.startswith("y_")]


def shared_features(a: list[str], b: list[str]) -> list[str]:
    """Sorted intersection of two feature lists minus ``EXCLUDED_FEATURES``."""
    return sorted((set(a) & set(b)) - set(EXCLUDED_FEATURES))


def dedup_features(df: pd.DataFrame) -> list[str]:
    """Feature columns defining a duplicate: the shared model space (no corrected-only, no dst_port)."""
    drop = {*CORRECTED_ONLY_COLUMNS, *EXCLUDED_FEATURES}
    return [c for c in feature_columns(df) if c not in drop]
