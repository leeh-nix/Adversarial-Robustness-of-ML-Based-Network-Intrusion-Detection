import pandas as pd

from idsbase.data.dedup import deduplicate
from idsbase.data.schema import dedup_features


def test_conflicting_vectors_removed_entirely():
    df = pd.DataFrame(
        {"f": [1, 1, 2, 2, 3], "y_multi": ["benign", "portscan", "benign", "benign", "bot"]}
    )
    out, logs, n_conf = deduplicate(df, ["f"])
    assert n_conf == 1 and sorted(out["f"]) == [2, 3]
    assert [log.step for log in logs] == ["conflicting_duplicates", "exact_duplicates"]
    assert (logs[0].rows_in, logs[0].rows_out) == (5, 3)
    assert (logs[1].rows_in, logs[1].rows_out) == (3, 2)


def test_ids_are_ignored_for_duplicates():
    df = pd.DataFrame({"id": [1, 2], "f": [5, 5], "y_multi": ["bot", "bot"]})
    out, _, n_conf = deduplicate(df, ["f"])
    assert len(out) == 1 and n_conf == 0


def test_multi_feature_vectors():
    df = pd.DataFrame({"a": [1, 1, 1], "b": [2, 3, 2], "y_multi": ["bot", "bot", "benign"]})
    out, _, n_conf = deduplicate(df, ["a", "b"])
    assert n_conf == 1 and out["b"].tolist() == [3]


def _corrected_shaped(labels):
    return pd.DataFrame(
        {
            "flow_duration": [5.0, 5.0],
            "protocol": [6.0, 17.0],  # corrected-only column, not a model input
            "icmp_type": [-1.0, -1.0],
            "y_multi": labels,
        }
    )


def test_rows_differing_only_in_corrected_only_column_are_duplicates():
    df = _corrected_shaped(["benign", "benign"])
    assert dedup_features(df) == ["flow_duration"]
    out, _, n_conf = deduplicate(df, dedup_features(df))
    assert len(out) == 1 and n_conf == 0


def test_rows_differing_only_in_corrected_only_column_with_different_labels_conflict():
    df = _corrected_shaped(["benign", "portscan"])
    out, _, n_conf = deduplicate(df, dedup_features(df))
    assert len(out) == 0 and n_conf == 1
