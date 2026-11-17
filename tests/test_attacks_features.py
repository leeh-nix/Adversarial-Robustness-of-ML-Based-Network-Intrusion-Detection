import numpy as np
import pytest
from test_mlp import fit_mlp

from idsbase.evasion.actions import RECOMPUTED, UP_ONLY
from idsbase.evasion.attacks import (
    PGDConfig,
    _to_z,
    feature_rung,
    pgd_features,
    random_search_features,
)

CFG = PGDConfig(steps=20, restarts=2)


def make_features(d):
    """Mix of up-only, free-recomputed and fixed names so the R1 masks are non-trivial."""
    free_only = [f for f in RECOMPUTED if f not in UP_ONLY]
    names = list(UP_ONLY[:3]) + free_only[:4]
    return names + [f"fixed{i}" for i in range(d - len(names))]


@pytest.fixture
def setup(binary_data):
    mlp = fit_mlp(binary_data, seed=0)
    allx = np.vstack([binary_data.X_train, binary_data.X_test])
    box = (allx.min(0), allx.max(0))
    X = binary_data.X_test[binary_data.y_test == 1][:30]
    return mlp, X, box, make_features(X.shape[1])


def run(mlp, X, box, features, rung, rho, seed=0, init=None):
    free, up = feature_rung(features, rung)
    return pgd_features(mlp, X, rho, free, up, box, CFG, seed, init)


def search(mlp, X, box, features, rung, rho, queries=30, seed=1, init=None):
    free, up = feature_rung(features, rung)
    return random_search_features(
        mlp.predict_scores, mlp.transformer, X, rho, free, up, box, queries, seed, init
    )


def test_r0_lowers_scores_and_stays_in_ball(setup):
    mlp, X, box, feats = setup
    adv = run(mlp, X, box, feats, "r0", 0.5)
    assert mlp.predict_scores(adv).mean() < mlp.predict_scores(X).mean()
    dz = np.abs(_to_z(mlp.transformer, adv) - _to_z(mlp.transformer, X))
    assert dz.max() <= 0.5 + 1e-9
    assert np.isfinite(adv).all()


def test_r1_changes_only_recomputed_features(setup):
    mlp, X, box, feats = setup
    adv = run(mlp, X, box, feats, "r1", 2.0)
    free, _ = feature_rung(feats, "r1")
    assert free.any() and not free.all()
    assert np.array_equal(adv[:, ~free], X[:, ~free])
    assert (adv[:, free] != X[:, free]).any()


def test_r1_up_only_never_decreases(setup):
    mlp, X, box, feats = setup
    _, up = feature_rung(feats, "r1")
    assert up.any()
    adv = run(mlp, X, box, feats, "r1", 2.0)
    assert (adv[:, up] >= X[:, up]).all()
    found = search(mlp, X, box, feats, "r1", 2.0)
    assert (found[:, up] >= X[:, up]).all()


def test_result_is_clipped_to_box(setup):
    mlp, X, _, feats = setup
    box = (X.min(0), X.max(0))  # tight box so clipping really bites
    adv = run(mlp, X, box, feats, "r0", 2.0)
    assert (adv >= box[0]).all() and (adv <= box[1]).all()
    found = search(mlp, X, box, feats, "r0", 2.0)
    assert (found >= box[0]).all() and (found <= box[1]).all()


def test_larger_rho_never_scores_worse(setup):
    mlp, X, box, feats = setup
    small = run(mlp, X, box, feats, "r0", 0.1)
    large = run(mlp, X, box, feats, "r0", 2.0, init=small)
    assert (mlp.predict_scores(large) <= mlp.predict_scores(small)).all()
    assert (mlp.predict_scores(small) <= mlp.predict_scores(X)).all()


def test_pgd_is_deterministic_for_a_seed(setup):
    mlp, X, box, feats = setup
    a = run(mlp, X, box, feats, "r0", 0.5, seed=3)
    b = run(mlp, X, box, feats, "r0", 0.5, seed=3)
    assert np.array_equal(a, b)


def test_pgd_at_least_as_strong_as_random_search(setup):
    """White-box PGD must not lose to the score-only search on the same rows and radius."""
    mlp, X, box, feats = setup
    for rung in ("r0", "r1"):
        s_pgd = mlp.predict_scores(run(mlp, X, box, feats, rung, 0.5))
        s_search = mlp.predict_scores(search(mlp, X, box, feats, rung, 0.5, queries=200))
        assert s_pgd.mean() <= s_search.mean() + 0.01, (rung, s_pgd.mean(), s_search.mean())
    small = mlp.predict_scores(run(mlp, X, box, feats, "r0", 0.1))
    large = mlp.predict_scores(run(mlp, X, box, feats, "r0", 2.0))
    assert (large < small).any()  # a larger radius really buys something


def test_pgd_restores_model_state(binary_data, setup):
    _, X, box, feats = setup
    mlp = fit_mlp(binary_data, seed=0)  # own copy, so other tests see an untouched model
    mlp.network.train()
    params = list(mlp.network.parameters())
    params[0].requires_grad_(False)
    flags = [p.requires_grad for p in params]
    run(mlp, X, box, feats, "r0", 0.5)
    assert mlp.network.training
    assert [p.requires_grad for p in params] == flags


def test_random_search_never_worse_than_init(setup):
    mlp, X, box, feats = setup
    init = run(mlp, X, box, feats, "r0", 0.5)
    out = search(mlp, X, box, feats, "r0", 0.5, init=init)
    assert (mlp.predict_scores(out) <= mlp.predict_scores(init)).all()
    plain = search(mlp, X, box, feats, "r0", 0.5)
    assert (mlp.predict_scores(plain) <= mlp.predict_scores(X)).all()
    assert np.array_equal(plain, search(mlp, X, box, feats, "r0", 0.5))
