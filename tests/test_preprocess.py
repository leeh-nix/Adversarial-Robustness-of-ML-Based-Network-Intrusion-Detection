import numpy as np
import pytest

from idsbase.models.preprocess import LogStandardiser


def _slog(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def test_fit_uses_train_only():
    tr, te = np.array([[0.0], [2.0]]), np.array([[1000.0]])
    t = LogStandardiser().fit(tr)
    assert t.n_fit_rows == 2 and t.mean_[0] == pytest.approx(np.mean(_slog([0, 2])))
    t.transform(te)
    assert t.mean_[0] == pytest.approx(np.mean(_slog([0, 2])))


def test_zero_variance_column_is_zero_not_nan():
    out = LogStandardiser().fit(np.zeros((5, 1))).transform(np.zeros((3, 1)))
    assert np.isfinite(out).all() and (out == 0).all()


def test_negative_values_are_finite_and_signed():
    t = LogStandardiser().fit(np.array([[-1.0], [5.0], [10.0]]))
    out = t.transform(np.array([[-1.0], [3.0], [-1000.0]]))
    assert np.isfinite(out).all() and out.dtype == np.float32
    assert out[0, 0] < out[1, 0] and out[2, 0] < out[0, 0]  # order preserved, nothing clipped


def test_same_rule_for_every_column_regardless_of_sign():
    X = np.array([[0.0, -1.0], [4.0, 3.0], [9.0, 5.0], [100.0, -50.0]])
    t = LogStandardiser().fit(X)
    expected = (_slog(X) - _slog(X).mean(axis=0)) / _slog(X).std(axis=0)
    assert np.allclose(t.transform(X), expected, atol=1e-5)
    assert not hasattr(t, "log_cols") and not hasattr(t, "clipped_last")


def test_nonnegative_column_unchanged_by_other_columns_signs():
    a = np.array([[0.0], [4.0], [9.0]])
    b = np.hstack([a, np.array([[-1.0], [2.0], [3.0]])])
    assert np.allclose(
        LogStandardiser().fit(a).transform(a)[:, 0], LogStandardiser().fit(b).transform(b)[:, 0]
    )


def test_dict_round_trip():
    X = np.array([[0.0, -1.0], [4.0, 3.0], [9.0, 5.0]])
    t = LogStandardiser().fit(X)
    t2 = LogStandardiser.from_dict(t.to_dict())
    assert np.array_equal(t.transform(X), t2.transform(X))
    assert t2.n_fit_rows == 3


def test_inverse_transform_round_trips():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1e4, (200, 5)), np.zeros((200, 1))], axis=1)
    t = LogStandardiser().fit(X)
    # transform() returns float32 (what the MLP eats), which alone loses ~1e-7 in log space and
    # ~1e-6 after expm1. Build the standardised values in float64 to test the maths exactly.
    Z = (_slog(X) - t.mean_) / t.std_
    np.testing.assert_allclose(t.inverse_transform(Z), X, rtol=1e-9, atol=1e-6)


def test_inverse_transform_of_float32_transform_is_close():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1e4, (200, 4))
    t = LogStandardiser().fit(X)
    np.testing.assert_allclose(t.inverse_transform(t.transform(X)), X, rtol=1e-4, atol=1e-2)
