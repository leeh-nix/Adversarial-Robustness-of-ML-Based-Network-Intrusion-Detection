import numpy as np
import pandas as pd
import pytest

from idsbase.data.splits import load_split
from idsbase.evasion.data import (
    ATTACK_CLASSES,
    eligible_sample,
    load_target,
    subsample,
    train_box,
)

MODELS = ("mlp", "xgb", "rf")


def _targets(paths):
    return [load_target(paths, m, 0) for m in MODELS]


def _classes(paths):
    df = pd.read_parquet(paths.processed("corrected"), columns=["row_id", "y_multi"])
    return df.set_index("row_id")["y_multi"]


@pytest.mark.parametrize("model", MODELS)
def test_load_target_scores_match_stored_predictions(evasion_tmp, model):
    t = load_target(evasion_tmp, model, 0)
    stored = pd.read_parquet(t.run_dir / "test_predictions.parquet")
    df = pd.read_parquet(evasion_tmp.processed("corrected"))
    X = df.set_index("row_id").loc[stored["row_id"], t.features].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(t.score(X), stored["score"].to_numpy(), atol=1e-6)
    assert set(t.thresholds) == {"maxf1", "fpr001"}
    assert not np.isnan(t.thresholds["fpr001"])
    assert (t.name, t.seed) == (model, 0)


def test_load_target_missing_run_names_it(tmp_paths):
    with pytest.raises(FileNotFoundError, match="corrected_binary_main_mlp__seed2"):
        load_target(tmp_paths, "mlp", 2)


def test_eligible_sample_only_detected_attack_classes(evasion_tmp):
    targets = _targets(evasion_tmp)
    s = eligible_sample(evasion_tmp, "test", 1000, 0, targets)
    assert len(s.row_id) > 0
    assert set(s.cls) <= set(ATTACK_CLASSES)
    assert len(set(s.cls)) >= 3
    assert s.X.dtype == np.float64 and s.X.shape == (len(s.row_id), len(targets[0].features))
    assert np.all(np.diff(s.row_id) > 0)
    # Every row is in the test split, has that class, and every target flags it.
    assert set(s.row_id) <= set(load_split(evasion_tmp.splits("corrected", "main"))["test"])
    assert (_classes(evasion_tmp).loc[s.row_id].to_numpy() == s.cls).all()
    for t in targets:
        assert (t.score(s.X) >= t.thresholds["fpr001"]).all()


def test_eligible_sample_is_deterministic_and_capped(evasion_tmp):
    targets = _targets(evasion_tmp)
    a = eligible_sample(evasion_tmp, "test", 5, 7, targets)
    b = eligible_sample(evasion_tmp, "test", 5, 7, targets)
    c = eligible_sample(evasion_tmp, "test", 5, 8, targets)
    np.testing.assert_array_equal(a.row_id, b.row_id)
    np.testing.assert_array_equal(a.X, b.X)
    assert all(n <= 5 for n in pd.Series(a.cls).value_counts())
    assert not np.array_equal(a.row_id, c.row_id)
    everything = eligible_sample(evasion_tmp, "test", 10_000, 0, targets)
    assert len(everything.row_id) > len(a.row_id)


def test_subsample_is_subset(evasion_tmp):
    full = eligible_sample(evasion_tmp, "test", 1000, 0, _targets(evasion_tmp))
    sub = subsample(full, 4, 1)
    assert set(sub.row_id) <= set(full.row_id)
    assert all(n <= 4 for n in pd.Series(sub.cls).value_counts())
    assert np.all(np.diff(sub.row_id) > 0)
    # X rows stay aligned with their row_id.
    pos = np.searchsorted(full.row_id, sub.row_id)
    np.testing.assert_array_equal(sub.X, full.X[pos])
    again = subsample(full, 4, 1)
    np.testing.assert_array_equal(sub.row_id, again.row_id)


def test_train_box_uses_training_rows_only(evasion_tmp):
    feats = load_target(evasion_tmp, "mlp", 0).features
    lo, hi = train_box(evasion_tmp, feats)
    df = pd.read_parquet(evasion_tmp.processed("corrected")).set_index("row_id")
    split = load_split(evasion_tmp.splits("corrected", "main"))
    train = df.loc[split["train"], feats].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(lo, train.min(axis=0))
    np.testing.assert_array_equal(hi, train.max(axis=0))
    everyone = df[feats].to_numpy(dtype=np.float64)
    # Guard against the test being vacuous: the whole table must reach beyond the train box.
    assert (everyone.max(axis=0) > hi).any() or (everyone.min(axis=0) < lo).any()
