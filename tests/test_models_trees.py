import numpy as np
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from idsbase.models import build_model
from idsbase.models.weights import balanced_class_weights, sample_weights

SMALL = {
    "xgb": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.3, "early_stopping_rounds": 10},
    "rf": {"n_estimators": 30, "min_samples_leaf": 1, "max_features": "sqrt"},
}


@pytest.mark.parametrize("name", ["xgb", "rf"])
def test_binary_learns(name, binary_data):
    m = build_model(name)
    m.fit(*binary_data.train_val, params=SMALL[name], n_classes=2, seed=0)
    s = m.predict_scores(binary_data.X_test)
    assert s.shape == (len(binary_data.X_test),) and s.dtype == np.float64
    assert roc_auc_score(binary_data.y_test, s) > 0.9


@pytest.mark.parametrize("name", ["xgb", "rf"])
def test_multiclass_full_width_when_class_absent(name, multi_data):
    assert 3 not in multi_data.y_train and 3 in multi_data.y_val
    m = build_model(name)
    m.fit(*multi_data.train_val, params=SMALL[name], n_classes=5, seed=0)
    p = m.predict_scores(multi_data.X_test)
    assert p.shape == (len(multi_data.X_test), 5) and np.allclose(p.sum(1), 1)
    assert np.all(p[:, 3] == 0)


@pytest.mark.parametrize("name", ["xgb", "rf"])
def test_save_load_same_scores(name, binary_data, multi_data, tmp_path):
    for data, k, sub in ((binary_data, 2, "b"), (multi_data, 5, "m")):
        m = build_model(name)
        m.fit(*data.train_val, params=SMALL[name], n_classes=k, seed=0)
        d = tmp_path / sub
        m.save(d)
        m2 = type(m).load(d)
        assert np.allclose(m.predict_scores(data.X_test), m2.predict_scores(data.X_test))
        assert m2.fitted_params == m.fitted_params


def test_xgb_fitted_params_best_iteration(binary_data):
    m = build_model("xgb")
    m.fit(*binary_data.train_val, params=SMALL["xgb"], n_classes=2, seed=0)
    assert isinstance(m.fitted_params["best_iteration"], int)


def test_balanced_weights():
    w = balanced_class_weights(np.array([0, 0, 0, 1]), 3)
    assert w[0] == pytest.approx(4 / (2 * 3)) and w[1] == pytest.approx(2.0) and w[2] == 0
    sw = sample_weights(np.array([0, 0, 0, 1]), 3)
    assert sw == pytest.approx([2 / 3] * 3 + [2.0])


def test_build_model_unknown():
    with pytest.raises(ValueError):
        build_model("nope")


XGB_SUB = {**SMALL["xgb"], "subsample": 0.8, "colsample_bytree": 0.8}


def _xgb_scores(data, seed):
    m = build_model("xgb")
    m.fit(*data.train_val, params=XGB_SUB, n_classes=2, seed=seed)
    return m.predict_scores(data.X_test)


def test_xgb_seed_changes_predictions_and_same_seed_repeats(binary_data):
    a0, a0b, a1 = (_xgb_scores(binary_data, s) for s in (0, 0, 1))
    assert np.array_equal(a0, a0b)
    assert not np.array_equal(a0, a1)


def test_xgb_grid_subsamples_every_entry():
    from pathlib import Path

    grid = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "models" / "xgb.yaml").read_text(encoding="utf-8")
    )["grid"]
    assert grid and all(g["subsample"] == 0.8 and g["colsample_bytree"] == 0.8 for g in grid)


def test_xgb_multiclass_early_stopping_eval_is_weighted(multi_data, monkeypatch):
    from xgboost import XGBClassifier

    seen = {}
    orig = XGBClassifier.fit

    def spy(self, *a, **k):
        seen.update(k)
        return orig(self, *a, **k)

    monkeypatch.setattr(XGBClassifier, "fit", spy)
    m = build_model("xgb")
    m.fit(*multi_data.train_val, params=SMALL["xgb"], n_classes=5, seed=0)
    sw = seen["sample_weight_eval_set"]
    assert len(sw) == 1 and sw[0].dtype == np.float64 and (sw[0] > 0).all()
