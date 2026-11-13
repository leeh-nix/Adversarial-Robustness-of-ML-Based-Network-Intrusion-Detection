import numpy as np
import pandas as pd

from idsbase.data.labels import CLASSES
from idsbase.eval.insights import (
    MAP_GROUPS,
    feature_direction,
    map_group,
    stratified_sample,
    waterfall_frame,
)


def test_feature_direction():
    assert feature_direction("fwd_packet_length_max") == "forward"
    assert feature_direction("subflow_fwd_bytes") == "forward"
    assert feature_direction("total_fwd_packets") == "forward"
    assert feature_direction("bwd_init_win_bytes") == "backward"
    assert feature_direction("subflow_bwd_packets") == "backward"
    assert feature_direction("flow_duration") == "whole flow"
    assert feature_direction("down_up_ratio") == "whole flow"


def test_every_class_has_a_map_group():
    assert {map_group(c) for c in CLASSES} == set(MAP_GROUPS)
    assert map_group("heartbleed") == "rare" and map_group("dos_hulk") == "dos"


def test_waterfall_frame_tracks_removed_rows():
    summary = pd.DataFrame(
        [
            ("v", "non_finite", 100, 90),
            ("v", "exact_duplicates", 90, 60),
            ("v", "(summary)", 100, 60),
        ],
        columns=["variant", "step", "rows_in", "rows_out"],
    )
    w = waterfall_frame(summary)
    assert w["stage"].tolist() == ["loaded", "non_finite", "exact_duplicates"]
    assert w["rows"].tolist() == [100, 90, 60]
    assert w["removed"].tolist() == [0, 10, 30]


def test_stratified_sample_caps_large_classes_and_keeps_small_ones():
    labels = np.array([0] * 50 + [1] * 3)
    pos = stratified_sample(labels, cap=10, seed=0)
    assert (labels[pos] == 0).sum() == 10 and (labels[pos] == 1).sum() == 3
    assert np.array_equal(pos, np.sort(pos))
    assert np.array_equal(pos, stratified_sample(labels, cap=10, seed=0))
