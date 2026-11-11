import numpy as np
import pytest

from idsbase.data.splits import (
    assert_disjoint,
    load_split,
    make_holdout_split,
    make_main_split,
    save_split,
)


def test_main_split_fractions_and_disjoint(synth):
    s = make_main_split(synth)
    assert_disjoint(s)
    assert sum(len(v) for v in s.values()) == len(synth)
    assert abs(len(s["train"]) / len(synth) - 0.70) < 0.01


def test_main_split_stratified(synth):
    s = make_main_split(synth)
    test = synth.set_index("row_id").loc[s["test"]]
    assert test["y_multi"].value_counts(normalize=True)["benign"] == pytest.approx(
        synth["y_multi"].value_counts(normalize=True)["benign"], abs=0.02
    )


def test_main_split_deterministic(synth):
    a, b = make_main_split(synth), make_main_split(synth)
    assert all((a[k] == b[k]).all() for k in ("train", "val", "test"))


def test_tiny_class_goes_to_train(synth):
    with pytest.warns(UserWarning, match="heartbleed"):
        s = make_main_split(synth)
    hb = synth.loc[synth.y_multi == "heartbleed", "row_id"]
    assert set(hb) <= set(s["train"])


def test_arrays_sorted_int64(synth):
    s = make_main_split(synth)
    for v in s.values():
        assert v.dtype == np.int64
        assert (np.diff(v) > 0).all()


def test_holdout_excludes_dos_from_train_val(synth):
    h = make_holdout_split(synth, make_main_split(synth))
    fam = synth.set_index("row_id")["family"]
    assert (fam.loc[np.concatenate([h["train"], h["val"]])] != "dos").all()
    assert (fam.loc[h["test"]].isin(["benign", "dos"])).all()
    assert (fam == "dos").sum() == (fam.loc[h["test"]] == "dos").sum()
    assert (fam.loc[h["train"]] == "ddos").any()
    assert_disjoint(h)


def test_holdout_unknown_family_raises(synth):
    with pytest.raises(ValueError):
        make_holdout_split(synth, make_main_split(synth), family="nope")


def test_assert_disjoint_detects_overlap():
    s = {"train": np.array([1, 2, 3]), "val": np.array([4]), "test": np.array([3, 5])}
    with pytest.raises(AssertionError, match="train/test overlap: 1 rows"):
        assert_disjoint(s)


def test_save_load_roundtrip(synth, tmp_path):
    s = make_main_split(synth)
    save_split(s, tmp_path / "d")
    assert (tmp_path / "d" / "train.ids").exists()
    r = load_split(tmp_path / "d")
    assert set(r) == {"train", "val", "test"}
    assert all((r[k] == s[k]).all() and r[k].dtype == np.int64 for k in s)
