import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from idsbase.models import build_model

SMALL_MLP = {
    "hidden": [32, 16],
    "dropout": 0.1,
    "lr": 1e-3,
    "batch_size": 256,
    "max_epochs": 10,
    "patience": 2,
}


def fit_mlp(data, seed, n_classes=2):
    m = build_model("mlp")
    m.fit(*data.train_val, params=SMALL_MLP, n_classes=n_classes, seed=seed)
    return m


def test_mlp_binary_learns(binary_data):
    m = fit_mlp(binary_data, seed=0)
    s = m.predict_scores(binary_data.X_test)
    assert s.shape == (len(binary_data.X_test),) and s.dtype == np.float64
    assert roc_auc_score(binary_data.y_test, s) > 0.9
    assert m.transformer.n_fit_rows == len(binary_data.X_train)  # leakage guard
    assert 1 <= m.fitted_params["epochs_trained"] <= SMALL_MLP["max_epochs"]
    assert np.isfinite(m.fitted_params["best_val_loss"])


def test_mlp_multiclass_full_width(multi_data):
    assert 3 not in multi_data.y_train
    m = fit_mlp(multi_data, seed=0, n_classes=5)
    p = m.predict_scores(multi_data.X_test)
    assert p.shape == (len(multi_data.X_test), 5) and np.allclose(p.sum(1), 1)
    assert p[:, 3].max() < 0.2


def test_mlp_deterministic(binary_data):
    a, b = (fit_mlp(binary_data, seed=0) for _ in range(2))
    assert np.allclose(a.predict_scores(binary_data.X_test), b.predict_scores(binary_data.X_test))


def test_deterministic_setting_does_not_leak(binary_data):
    before = torch.are_deterministic_algorithms_enabled()
    fit_mlp(binary_data, seed=0)
    assert torch.are_deterministic_algorithms_enabled() == before


def test_mlp_scores_differentiable(binary_data):  # Project 2 relies on this
    m = fit_mlp(binary_data, seed=0)
    x = torch.tensor(m.transform(binary_data.X_test[:4]), requires_grad=True)
    m.network(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_mlp_save_load_same_scores(binary_data, multi_data, tmp_path):
    for data, k, sub in ((binary_data, 2, "b"), (multi_data, 5, "m")):
        m = fit_mlp(data, seed=0, n_classes=k)
        m.save(tmp_path / sub)
        m2 = type(m).load(tmp_path / sub)
        assert np.allclose(m.predict_scores(data.X_test), m2.predict_scores(data.X_test))
        assert m2.fitted_params == m.fitted_params
