import time

import numpy as np
import pytest

from idsbase.data.labels import CLASSES
from idsbase.eval.metrics import (
    binary_metrics,
    multiclass_metrics,
    ranking_metrics,
    threshold_at_fpr,
    threshold_max_f1,
)

y = np.array([0, 0, 0, 0, 1, 1, 1, 0])
s = np.array([0.1, 0.2, 0.3, 0.8, 0.7, 0.9, 0.4, 0.2])


def test_binary_metrics_hand_computed():
    m = binary_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 4, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 5)
    assert all(isinstance(m[k], int) for k in ("tp", "fp", "tn", "fn"))
    assert all(isinstance(m[k], float) for k in ("precision", "recall", "f1", "fpr"))


def test_binary_metrics_degenerate_cases():
    m = binary_metrics(y, s, 2.0)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0
    m = binary_metrics(np.zeros(3, dtype=int), np.array([0.1, 0.5, 0.9]), 0.5)
    assert m["fpr"] == pytest.approx(2 / 3) and m["recall"] == 0.0
    m = binary_metrics(np.ones(3, dtype=int), np.array([0.1, 0.5, 0.9]), 0.5)
    assert m["fpr"] == 0.0


def test_threshold_at_fpr_zero_on_example():
    t = threshold_at_fpr(y, s, max_fpr=0.0)
    assert t > 0.8 and binary_metrics(y, s, t)["fpr"] == 0.0


def test_threshold_at_fpr_with_ties():
    yt = np.array([0] * 1000 + [1] * 10)
    st = np.concatenate([np.r_[np.zeros(990), np.full(10, 0.5)], np.full(10, 0.5)])
    t = threshold_at_fpr(yt, st, max_fpr=0.001)
    assert binary_metrics(yt, st, t)["fpr"] <= 0.001


def test_threshold_at_fpr_no_benign_raises():
    with pytest.raises(ValueError):
        threshold_at_fpr(np.ones(3, dtype=int), np.array([0.1, 0.2, 0.3]))


def test_threshold_at_fpr_is_fast():
    rng = np.random.default_rng(0)
    yy = (rng.random(200_000) < 0.2).astype(int)
    ss = rng.random(200_000)
    t0 = time.perf_counter()
    t = threshold_at_fpr(yy, ss, 0.001)
    assert time.perf_counter() - t0 < 1.0
    assert binary_metrics(yy, ss, t)["fpr"] <= 0.001


def test_threshold_max_f1_perfect_separation():
    yy, ss = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    t = threshold_max_f1(yy, ss)
    assert binary_metrics(yy, ss, t)["f1"] == 1.0


def test_threshold_max_f1_matches_brute_force():
    rng = np.random.default_rng(1)
    yy = (rng.random(300) < 0.3).astype(int)
    ss = np.round(rng.random(300) + 0.5 * yy, 1)
    t = threshold_max_f1(yy, ss)
    best = max(binary_metrics(yy, ss, c)["f1"] for c in np.unique(ss))
    assert binary_metrics(yy, ss, t)["f1"] == pytest.approx(best)


def test_ranking_metrics_and_single_class():
    r = ranking_metrics(y, s)
    assert 0.0 <= r["pr_auc"] <= 1.0 and 0.0 <= r["roc_auc"] <= 1.0
    r = ranking_metrics(np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.isnan(r["pr_auc"]) and np.isnan(r["roc_auc"])


def test_multiclass_zero_support_and_unreliable():
    m = multiclass_metrics(["benign"] * 40 + ["bot"] * 5, ["benign"] * 40 + ["bot"] * 5)
    pc = m["per_class"]
    assert list(pc.index) == list(CLASSES)
    assert pc.loc["heartbleed", "support"] == 0 and pc.loc["bot", "unreliable"]
    assert pc.loc["heartbleed", "unreliable"]
    assert not pc.loc["benign", "unreliable"] and m["macro_f1"] == 1.0


def test_multiclass_weighted_and_unknown_label():
    yt = ["benign"] * 3 + ["bot"]
    yp = ["benign", "benign", "bot", "bot"]
    m = multiclass_metrics(yt, yp)
    f_b, f_bot = m["per_class"].loc["benign", "f1"], m["per_class"].loc["bot", "f1"]
    assert m["macro_f1"] == pytest.approx((f_b + f_bot) / 2)
    assert m["weighted_f1"] == pytest.approx((3 * f_b + f_bot) / 4)
    with pytest.raises(ValueError):
        multiclass_metrics(["benign"], ["nonsense"])
